import warnings
from functools import partial
from typing import Dict, List, Literal, Optional, Tuple, Type, Union

from lhotse import fastcopy
from lhotse.array import Array, TemporalArray
from lhotse.audio import Recording
from lhotse.audio.backend import _validate_audio_bitrate
from lhotse.cut import Cut
from lhotse.shar.utils import to_shar_placeholder
from lhotse.shar.writers.array import ArrayTarWriter
from lhotse.shar.writers.audio import AudioTarWriter
from lhotse.shar.writers.cut import JsonlShardWriter
from lhotse.utils import Pathlike, ifnone

WriterName = Literal["wav", "flac", "mp3", "lilcom", "numpy", "jsonl"]
FieldWriterInstance = Union[AudioTarWriter, ArrayTarWriter]
FieldWriter = Type[FieldWriterInstance]


class SharWriter:
    """
    SharWriter writes cuts and their corresponding data into multiple shards,
    also recognized as the Lhotse Shar format.
    Each shard is numbered and represented as a collection of one text manifest and
    one or more binary tarfiles.
    Each tarfile contains a single type of data, e.g., recordings, features, or custom fields.

    The main idea behind Lhotse Shar format is to optimize dataloading with sequential reads,
    while keeping the data composition more flexible than e.g. WebDataset tar archives do.
    To achieve this, Lhotse Shar keeps each data type in a separate archive, along a single
    CutSet JSONL manifest.
    This way, the metadata can be investigated without iterating through the binary data.
    The format also allows iteration over a subset of fields, or extension of existing data
    with new fields.

    The user has to specify which fields should be saved, and what compression to use for each of them.
    Currently we support ``wav``, ``flac``, ``opus``, and ``mp3`` compression for ``recording`` and custom audio fields,
    and ``lilcom`` or ``numpy`` for ``features`` and custom array fields.

    ``audio_bitrate`` maps audio field names to requested bitrates in bits per
    second, e.g. ``{"recording": 24000}``. Each named field must be exported as
    ``opus`` or ``mp3``. Omitted fields use encoder defaults. Explicit bitrates
    require TorchcodecBackend or TorchaudioFFMPEGBackend; unsupported backends
    raise an error instead of using their defaults.

    Example::

        >>> cuts = CutSet(...)  # cuts have 'recording' and 'features'
        >>> with SharWriter("some_dir", shard_size=100, fields={"recording": "opus", "features": "lilcom"}) as w:
        ...     for cut in cuts:
        ...         w.write(cut)

    .. note:: Different audio backends in Lhotse may use different encoders for the same audio formats.
        It is advisable to use the same audio backend for saving and loading audio data in Shar and other formats.
        See: :class:`lhotse.audio.recording.Recording`.

    By default it creates a directory ``some_dir`` with files such as
    ``some_dir/cuts.000000.jsonl.gz``, ``some_dir/recording.000000.tar``,
    ``some_dir/features.000000.tar``, and then the same names but numbered with
    ``000001``, etc. With ``create_index=True``, completed JSONL and tar shards
    are indexed automatically. Gzip JSONL requires ``lhotse[gzip]``; without
    that dependency, only tar shards are indexed and a warning is emitted.
    The starting shard offset can be set using ``shard_offset`` parameter. The writer starts from 0 by default.

    When ``shard_size`` is set to ``None``, we will disable automatic sharding and the
    shard number suffix will be omitted from the file names.

    The option ``warn_unused_fields`` will emit a warning when cuts have some data attached to them
    (e.g., recording, features, or custom arrays) but saving it was not specified via ``fields``.

    The option ``include_cuts`` controls whether we store the cuts alongside ``fields`` (true by default).
    Turning it off is useful when extending existing dataset with new fields/feature types,
    but the original cuts do not require any modification.

    See also: :class:`~lhotse.shar.writers.tar.TarWriter`, :class:`~lhotse.shar.writers.audio.AudioTarWriter`,
        :class:`~lhotse.shar.writers.array.ArrayTarWriter`.
    """

    def __init__(
        self,
        output_dir: Pathlike,
        fields: Dict[str, str],
        shard_size: Optional[int] = 1000,
        warn_unused_fields: bool = True,
        include_cuts: bool = True,
        shard_suffix: Optional[str] = None,
        shard_offset: int = 0,
        compress_jsonl: bool = True,
        create_index: bool = True,
        audio_bitrate: Optional[Dict[str, int]] = None,
    ) -> None:
        audio_bitrate = ifnone(audio_bitrate, {})
        _validate_audio_bitrates(fields, audio_bitrate)
        self.output_dir = str(output_dir)
        self.shard_size = shard_size
        self.fields = fields
        self.warn_unused_fields = warn_unused_fields
        self.include_cuts = include_cuts
        self.compress_jsonl = compress_jsonl
        self.create_index = create_index
        if self.create_index and _is_non_local_output(self.output_dir):
            raise ValueError(
                "create_index=True is only supported for local output paths. "
                f"Got output_dir='{self.output_dir}'. "
                "Set create_index=False for pipe/URL/cloud outputs."
            )
        if self.sharding_enabled:
            assert (
                shard_suffix is None
            ), f"shard_suffix must be None when shard_size is specified (got: '{shard_suffix}')."
            self.shard_suffix = ".%06d"
        else:
            self.shard_suffix = ifnone(shard_suffix, "")
        self.initial_shard_offset = shard_offset

        callback = self._index_shard if self.create_index else None

        self.writers = {}
        if include_cuts:
            self.writers["cuts"] = JsonlShardWriter(
                pattern=_create_cuts_output_url(
                    self.output_dir, self.shard_suffix, compress=self.compress_jsonl
                ),
                shard_size=self.shard_size,
                shard_offset=self.initial_shard_offset,
                on_shard_complete=callback,
            )
        for field, writer_type in self.fields.items():
            make_writer_fn, ext = resolve_writer(
                writer_type, compress_jsonl=self.compress_jsonl
            )
            self.writers[field] = make_writer_fn(
                pattern=f"{self.output_dir}/{field}{self.shard_suffix}{ext}",
                shard_size=self.shard_size,
                shard_offset=self.initial_shard_offset,
                on_shard_complete=callback,
                **({"bitrate": audio_bitrate[field]} if field in audio_bitrate else {}),
            )

    @property
    def sharding_enabled(self) -> bool:
        return self.shard_size is not None and self.shard_size > 0

    @property
    def output_paths(self) -> Dict[str, List[str]]:
        return {k: w.output_paths for k, w in self.writers.items()}

    def __enter__(self):
        for w in self.writers.values():
            w.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        for w in self.writers.values():
            w.close()

    def _index_shard(self, path_str: str) -> None:
        """Index a single completed shard file.

        Called as an ``on_shard_complete`` callback by sub-writers so that
        indexes are created per-shard as soon as each shard is finalized.
        Gzip JSONL is indexed when the optional dependency is installed.
        """
        from lhotse.indexing import create_jsonl_index, create_tar_index

        path_str = str(path_str)
        if path_str.startswith("pipe:"):
            return  # pipes are not seekable — indexing is impossible
        if path_str.startswith(("http://", "https://", "s3://", "gs://")):
            raise ValueError(
                "create_index=True is only supported for local output paths. "
                f"Got remote shard path '{path_str}'. "
                "Set create_index=False for pipe/URL/cloud outputs."
            )
        if path_str.endswith((".jsonl", ".jsonl.gz")):
            create_index = create_jsonl_index
        elif path_str.endswith(".tar"):
            create_index = create_tar_index
        else:
            return
        try:
            create_index(path_str)
        except ImportError:
            warnings.warn(
                "Gzip JSONL shards were written without indexes; install lhotse[gzip] "
                "and run 'lhotse index shar' to index them.",
                stacklevel=2,
            )
        except (RuntimeError, OSError) as ex:
            warnings.warn(
                f"Failed to create index for {path_str}: {ex}. "
                "Run 'lhotse index shar' after resolving the error to index the shard.",
                stacklevel=2,
            )

    def write(self, cut: Cut) -> None:

        # Handle audio.
        if "recording" in self.fields:
            if cut.has_recording:
                data = cut.load_audio()
                recording = to_shar_placeholder(cut.recording, cut)
                cut_channels = _aslist(cut.channel)
                if recording.channel_ids != cut_channels:
                    # If recording is multi-channel but the cut refers to a subset of them,
                    # we have to update the recording manifest accordingly
                    recording.sources[0].channels = cut_channels
                    recording.channel_ids = cut_channels
                recording = self.writers["recording"].write(
                    cut.id,
                    data,
                    cut.sampling_rate,
                    manifest=recording,
                    original_format=cut.recording.source_format,
                )
                cut = fastcopy(cut, recording=recording)
            else:
                self.writers["recording"].write_placeholder(cut.id)
        elif cut.has_recording and self.warn_unused_fields:
            warnings.warn(
                "Found cut with 'recording' field that is not specified for Shar writing."
            )

        # Handle features.
        if "features" in self.fields:
            if cut.has_features:
                data = cut.load_features()
                features = to_shar_placeholder(cut.features, cut)
                self.writers["features"].write(cut.id, data, manifest=features)
                cut = fastcopy(cut, features=features)
            else:
                self.writers["features"].write_placeholder(cut.id)
        elif cut.has_features and self.warn_unused_fields:
            warnings.warn(
                "Found cut with 'features' field that is not specified for Shar writing."
            )

        # Handle custom data and non-data attributes.
        for key in self.fields:

            # Skip fields already taken care of.
            if key in ["recording", "features"]:
                continue

            # Check if the custom attribute is available: if yes
            if cut.has_custom(key):
                val = getattr(cut, key)
                if not isinstance(val, (Array, TemporalArray, Recording)):
                    assert isinstance(
                        self.writers[key], JsonlShardWriter
                    ), f"Expected writer type 'jsonl' (got '{self.fields[key]}') for non-data field '{key}'."
                    self.writers[key].write({"cut_id": cut.id, key: val})
                else:
                    data = cut.load_custom(key)
                    placeholder_obj = to_shar_placeholder(val, cut)
                    channel_selector_key = f"{key}_channel_selector"
                    kwargs = {}
                    if isinstance(val, Recording):
                        kwargs["sampling_rate"] = val.sampling_rate
                        kwargs["original_format"] = val.source_format
                        if cut.has_custom(channel_selector_key):
                            # override custom recording channels since the audio was loaded via cut
                            # and used the channel selector
                            placeholder_obj.sources[0].channels = cut.custom[
                                channel_selector_key
                            ]
                            placeholder_obj.channel_ids = cut.custom[
                                channel_selector_key
                            ]
                    written_manifest = self.writers[key].write(
                        cut.id, data, manifest=placeholder_obj, **kwargs
                    )
                    if isinstance(val, Recording):
                        placeholder_obj = written_manifest
                    cut = fastcopy(cut, custom=cut.custom.copy())
                    cut.custom.pop(channel_selector_key, None)  # no longer needed
                    setattr(cut, key, placeholder_obj)
            else:
                self.writers[key].write_placeholder(cut.id)

        # Warn in case there is some data that wasn't requested to be saved.
        for key, val in ifnone(cut.custom, {}).items():
            if not isinstance(val, (Array, TemporalArray, Recording)):
                continue
            if key not in self.fields:
                if self.warn_unused_fields:
                    warnings.warn(
                        f"Found cut with '{key}' field that is not specified for Shar writing."
                    )
                continue

        # We will write only the relevant subset of the binary data alongside cut,
        # so we need to update the offset (start).
        cut = fastcopy(cut, start=0)

        if "cuts" in self.writers:
            self.writers["cuts"].write(cut)


def _validate_audio_bitrates(
    fields: Dict[str, str], audio_bitrate: Optional[Dict[str, int]]
) -> None:
    for field, bitrate in ifnone(audio_bitrate, {}).items():
        if field not in fields or fields[field] not in ("opus", "mp3"):
            raise ValueError(
                f"audio_bitrate field '{field}' must be exported as opus or mp3."
            )
        if bitrate is None:
            raise ValueError("audio_bitrate values must be positive integers.")
        _validate_audio_bitrate(bitrate, fields[field])


def resolve_writer(name: str, compress_jsonl: bool = True) -> Tuple[FieldWriter, str]:
    jsonl_ext = ".jsonl.gz" if compress_jsonl else ".jsonl"
    opts = {
        "wav": (partial(AudioTarWriter, format="wav"), ".tar"),
        "flac": (partial(AudioTarWriter, format="flac"), ".tar"),
        "mp3": (partial(AudioTarWriter, format="mp3"), ".tar"),
        "opus": (partial(AudioTarWriter, format="opus"), ".tar"),
        "original": (partial(AudioTarWriter, format="original"), ".tar"),
        "lilcom": (partial(ArrayTarWriter, compression="lilcom"), ".tar"),
        "numpy": (partial(ArrayTarWriter, compression="numpy"), ".tar"),
        "jsonl": (JsonlShardWriter, jsonl_ext),
    }
    assert (
        name in opts
    ), f"Unknown field type (got: '{name}', we support only: {', '.join(opts)}"
    return opts[name]


def _create_cuts_output_url(
    base_output_url: str, shard_suffix: str, compress: bool = True
) -> str:

    ext = ".jsonl.gz" if compress else ".jsonl"

    # special case where we want to ensure the CutSet actually gets gzipped
    if base_output_url.startswith("pipe:") and compress:
        base_output_url = base_output_url.replace("pipe:", "pipe:gzip -c | ")

    return f"{base_output_url}/cuts{shard_suffix}{ext}"


def _is_non_local_output(path: str) -> bool:
    return path.startswith("pipe:") or "://" in path


def _aslist(x):
    if isinstance(x, list):
        return x
    return [x]
