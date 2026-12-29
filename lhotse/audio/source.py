import io
import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO, FileIO
from pathlib import Path, PurePosixPath
from subprocess import PIPE, run
from typing import Iterator, List, Optional, Tuple, Union
from urllib.parse import unquote, urlsplit

import numpy as np
import soundfile as sf
import torch

from lhotse.audio.backend import (
    read_audio,
    torchaudio_ffmpeg_backend_available,
    torchcodec_load_video,
)
from lhotse.audio.range_reader import (
    CachedRangeReader,
    open_audio_range,
)
from lhotse.audio.utils import (
    AudioLoadingError,
    DurationMismatchError,
    VideoInfo,
    VideoLoadingError,
    audio_url_for_display,
    get_audio_duration_mismatch_tolerance,
)
from lhotse.caching import AudioCache
from lhotse.serialization import get_current_io_backend, open_best
from lhotse.utils import (
    Pathlike,
    Seconds,
    asdict_nonull,
    compute_num_samples,
    fastcopy,
    is_torchcodec_available,
    is_valid_url,
)

PathOrFilelike = Union[str, BytesIO, FileIO, CachedRangeReader]


_S3_LOCAL_MIRROR_ROOTS_ENV = "LHOTSE_S3_LOCAL_MIRROR_ROOTS"
_TAR_ARCHIVE_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar.xz", ".tar")


def resolve_s3_to_local_mirror(source: str) -> str:
    """Resolve an S3 URI through an optional path-preserving local mirror.

    Mirror roots are read from ``LHOTSE_S3_LOCAL_MIRROR_ROOTS`` and searched
    in order. Each root must use the layout ``<root>/<bucket>/<key>``. For an
    archive-member URI such as ``s3://bucket/a.tar/member.wav``, only the
    archive itself must exist.

    The input is returned unchanged when mirroring is not configured, the input
    is not an S3 URI, or no mirror contains the referenced file.
    """
    roots = os.environ.get(_S3_LOCAL_MIRROR_ROOTS_ENV)
    if not roots or not source.startswith("s3://"):
        return source

    parsed = urlsplit(source)
    bucket = unquote(parsed.netloc)
    key = unquote(parsed.path.lstrip("/"))
    if not bucket or "/" in bucket or "\\" in bucket or key.startswith(("/", "\\")):
        return source

    relative = PurePosixPath(bucket, key)
    if any(part == ".." or "\\" in part for part in relative.parts):
        return source

    relative_posix = relative.as_posix()
    probe = relative
    for suffix in _TAR_ARCHIVE_SUFFIXES:
        marker = f"{suffix}/"
        if marker in relative_posix:
            probe = PurePosixPath(relative_posix.split(marker, 1)[0] + suffix)
            break

    for root in filter(None, roots.split(os.pathsep)):
        mirror_root = Path(root)
        if mirror_root.joinpath(*probe.parts).is_file():
            return str(mirror_root.joinpath(*relative.parts))
    return source


def supports_audio_range_reads(url: str) -> bool:
    """Only standalone objects expose the encoded audio at its own byte offsets."""
    if not is_valid_url(url) or url.endswith((".gz", ".bz2", ".xz", ".zst")):
        return False
    if any(f"{suffix}/" in url for suffix in (*_TAR_ARCHIVE_SUFFIXES, ".tgz")):
        return False
    return get_current_io_backend().supports_range_reads(url)


def _warn_full_download(
    url: str,
    offset: Seconds,
    duration: Optional[Seconds],
    size: int,
    num_pages: Optional[int] = None,
) -> None:
    if num_pages is None:
        reason = "Byte ranges are unavailable for this URL."
        if not AudioCache.enabled():
            reason += " Use lhotse.set_caching_enabled(True) to cache repeated reads."
    elif num_pages == 1:
        reason = "The file fits in a single byte range."
    else:
        reason = (
            f"The decoder needed all {num_pages} pages. "
            "For large recordings, check the file's seek index."
        )
    length = "to end" if duration is None else f"{duration}s"
    # A fresh registry reports repeated downloads without retaining every URL
    # and timestamp in the module's warning registry for the life of the worker.
    warnings.warn_explicit(
        f"Partial audio read of {audio_url_for_display(url)} "
        f"(offset={offset}s, duration={length}) fetched the entire file "
        f"(100%, {size} bytes). {reason}",
        category=UserWarning,
        filename=__file__,
        lineno=_warn_full_download.__code__.co_firstlineno,
        module=__name__,
    )


@contextmanager
def _open_url(
    url: str, *, offset: Seconds, duration: Optional[Seconds]
) -> Iterator[PathOrFilelike]:
    """Use a local mirror, cached file or byte ranges before downloading a URL."""
    path = resolve_s3_to_local_mirror(url)
    if not is_valid_url(path) and Path(path).is_file():
        yield path
        return

    data = AudioCache.try_cache(url)
    if data is not None:
        yield BytesIO(data)
        return

    partial = offset != 0.0 or duration is not None
    if partial and supports_audio_range_reads(path):
        with open_audio_range(path) as reader:
            try:
                yield reader
            finally:
                if reader.fetched_entire_file:
                    _warn_full_download(
                        url,
                        offset=offset,
                        duration=duration,
                        size=reader.size,
                        num_pages=reader.num_fetched_pages,
                    )
        return

    try:
        with open_best(path, "rb") as stream:
            data = stream.read()
    except (OSError, ValueError) as exc:
        raise AudioLoadingError(
            f"Failed to read audio from {audio_url_for_display(path)}: {exc}"
        ) from exc
    AudioCache.add_to_cache(url, data)
    if partial:
        _warn_full_download(url, offset=offset, duration=duration, size=len(data))
    yield BytesIO(data)


@dataclass
class AudioSource:
    """
    AudioSource represents audio data that can be retrieved from somewhere.
    """

    type: str
    """
    The following source types are supported.

    - 'file' (supports most standard audio encodings, possibly multi-channel)
    - 'command' [unix pipe] (supports most standard audio encodings, possibly multi-channel)
    - 'url' (a URI handled by the selected I/O backend, with automatic
      byte-range reads for partial audio when supported)
    - 'memory' (any format, read from a binary string attached to 'source' member of AudioSource)
    - 'shar' (indicates a placeholder that will be filled later when using Lhotse Shar data format)
    - 'shar_ptr' (a lazy pointer into a Shar tar shard; resolved by seek+read at load time;
                  ``source`` is a string of the form ``<tar_path>?o=<offset>&e=<end_offset>``)
    """

    channels: List[int]
    """
    A list of integer channel IDs available in this AudioSource.
    """

    source: Union[str, bytes]
    """
    The actual source to read from. The contents depend on the ``type`` field,
    but in general it can be a path, a URL, or the encoded binary data itself.
    """

    video: Optional[VideoInfo] = None
    """
    Optional information about the video contained in this source, if any.
    """

    @property
    def has_video(self) -> bool:
        return self.video is not None

    @property
    def format(self) -> str:
        return self._get_format()

    def load_audio(
        self,
        offset: Seconds = 0.0,
        duration: Optional[Seconds] = None,
        force_opus_sampling_rate: Optional[int] = None,
    ) -> np.ndarray:
        """
        Load the AudioSource (from files, commands, or URLs) with soundfile,
        accounting for many audio formats and multi-channel inputs.
        Returns numpy array with shapes: (n_samples,) for single-channel,
        (n_channels, n_samples) for multi-channel.

        Note: The elements in the returned array are in the range [-1.0, 1.0]
        and are of dtype `np.float32`.

        :param force_opus_sampling_rate: This parameter is only used when we detect an OPUS file.
            It will tell ffmpeg to resample OPUS to this sampling rate.
        """
        with self._open_for_reading(offset=offset, duration=duration) as source:
            samples, sampling_rate = read_audio(
                source,
                offset=offset,
                duration=duration,
                force_opus_sampling_rate=force_opus_sampling_rate,
            )

        # explicit sanity check for duration as soundfile does not complain here
        if duration is not None:
            num_samples = (
                samples.shape[0] if len(samples.shape) == 1 else samples.shape[1]
            )
            available_duration = num_samples / sampling_rate
            if (
                available_duration < duration - get_audio_duration_mismatch_tolerance()
            ):  # set the allowance as 1ms to avoid float error
                raise DurationMismatchError(
                    f"Requested more audio ({duration}s) than available ({available_duration}s)"
                )

        return samples.astype(np.float32)

    def load_video(
        self,
        offset: Seconds = 0.0,
        duration: Optional[Seconds] = None,
        with_audio: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        try:
            if is_torchcodec_available():
                return torchcodec_load_video(
                    self.source,
                    offset=offset,
                    duration=duration,
                    with_audio=with_audio,
                    width=self.video.width,
                    height=self.video.height,
                )

            if not torchaudio_ffmpeg_backend_available():
                raise ImportError(
                    "Reading video requires torchcodec>=0.10 (pip install -U torchcodec) "
                    "or torchaudio<2.9 with FFmpeg."
                )
            import torchaudio

            # Open the video file for reading.
            stream = torchaudio.io.StreamReader(self.source)

            # Collect the information about available video and audio streams.
            num_streams = stream.num_src_streams
            audio_streams = {}
            video_streams = {}
            for stream_idx in range(num_streams):
                info = stream.get_src_stream_info(stream_idx)
                if info.media_type == "video":
                    video_streams[stream_idx] = info
                elif info.media_type == "audio":
                    audio_streams[stream_idx] = info
                else:
                    raise RuntimeError(f"Unexpected media_type: {info}")
            assert (
                len(video_streams) != 0
            ), "The file does not seem to have any video streams."
            assert (
                len(video_streams) < 2
            ), f"Lhotse currently does not support more than one video stream in a file (found {len(video_streams)})."
            assert len(audio_streams) < 2, (
                f"Lhotse currently does not support more than one audio stream in a file (found {len(video_streams)})."
                f" Note: it's different than multi-channel which is generally supported."
            )

            # Add an ffmpeg output video stream to perform reading in chunks.
            ((video_stream_idx, video_stream),) = list(video_streams.items())
            frames_per_chunk = round(video_stream.frame_rate)
            video_chunk_duration = frames_per_chunk * self.video.frame_length
            stream.add_basic_video_stream(
                frames_per_chunk,
                stream_index=video_stream_idx,
                height=self.video.height,  # re-scale if requested via overriding self.video.height
                width=self.video.width,  # re-scale if requested via overriding self.video.width
            )

            if with_audio and len(audio_streams) > 0:
                ((audio_stream_idx, audio_stream),) = list(audio_streams.items())
                samples_per_chunk = round(
                    audio_stream.sample_rate * video_chunk_duration
                )
                stream.add_basic_audio_stream(
                    samples_per_chunk,
                    stream_index=audio_stream_idx,
                )

            stream.seek(offset)
            video_chunks = []
            audio_chunks = []
            decoded_duration = 0.0
            for chunk in stream.stream():

                if duration is not None and decoded_duration >= duration:
                    break

                video_chunk = chunk[0]
                chunk_size = video_chunk.size(0)
                current_chunk_duration = chunk_size / video_stream.frame_rate

                if (
                    duration is not None
                    and decoded_duration + current_chunk_duration > duration
                ):
                    keep_frames = compute_num_samples(
                        video_chunk_duration - current_chunk_duration,
                        video_stream.frame_rate,
                    )
                    video_chunk = video_chunk[:keep_frames]

                video_chunks.append(video_chunk)

                if with_audio:
                    audio_chunk = chunk[1]
                    if (
                        duration is not None
                        and decoded_duration + current_chunk_duration > duration
                    ):
                        keep_samples = compute_num_samples(
                            video_chunk_duration - current_chunk_duration,
                            audio_stream.sample_rate,
                        )
                        audio_chunk = audio_chunk[:keep_samples]
                    audio_chunks.append(audio_chunk.T)

                decoded_duration += current_chunk_duration

            if not video_chunks:
                return (
                    torch.zeros(
                        0, 3, video_stream.height, video_stream.width, dtype=torch.uint8
                    ),
                    None,
                )

            output_video = torch.cat(video_chunks, dim=0)  # T x C x H x W
            output_audio = None
            if with_audio:
                output_audio = torch.cat(audio_chunks, dim=1)  # C x T

            return output_video, output_audio

        except Exception as e:
            raise VideoLoadingError(
                f"Reading video from '{self.source if not isinstance(self.source, bytes) else 'memory'}' failed. "
                f"Details: {type(e)}: {str(e)}"
            )

    def with_video_resolution(self, width: int, height: int) -> "AudioSource":
        return fastcopy(self, video=self.video.copy_with(width=width, height=height))

    def with_path_prefix(self, path: Pathlike) -> "AudioSource":
        if self.type != "file":
            return self
        return fastcopy(self, source=str(Path(path) / self.source))

    def to_dict(self) -> dict:
        return asdict_nonull(self)

    @staticmethod
    def from_dict(data) -> "AudioSource":
        if "video" in data:
            data["video"] = VideoInfo.from_dict(data["video"])
        return AudioSource(**data)

    def __repr__(self):
        return (
            f"AudioSource(type='{self.type}', channels={self.channels}, "
            f"source='{self.source if isinstance(self.source, str) else '<binary-data>'}')"
        )

    @contextmanager
    def _open_for_reading(
        self, offset: Seconds, duration: Optional[Seconds]
    ) -> Iterator[PathOrFilelike]:
        """
        Validates `self.type` and prepares the actual source for audio reading.
        Yields either a path or a file-like object opened in binary mode,
        that can be handled by :func:`lhotse.audio.backend.read_audio`.
        """
        assert self.type in (
            "file",
            "command",
            "url",
            "memory",
            "shar",
            "shar_ptr",
        ), f"Unexpected AudioSource type: '{self.type}'"

        source = self.source

        if self.type == "command":

            if (offset != 0.0 or duration is not None) and not AudioCache.enabled():
                warnings.warn(
                    "You requested a subset of a recording that is read from disk via a bash command. "
                    "Expect large I/O overhead if you are going to read many chunks like these, "
                    "since every time we will read the whole file rather than its subset."
                    "You can use `lhotse.set_caching_enabled(True)` to mitigate the overhead."
                )

            # Let's assume 'self.source' is a pipe-command with unchangeable file,
            # never a microphone-stream or a live-stream.
            audio_bytes = AudioCache.try_cache(self.source)
            if not audio_bytes:
                audio_bytes = run(self.source, shell=True, stdout=PIPE).stdout
                AudioCache.add_to_cache(self.source, audio_bytes)
            source = BytesIO(audio_bytes)

        elif self.type == "url":
            with _open_url(str(source), offset=offset, duration=duration) as stream:
                yield stream
            return

        elif self.type == "memory":

            assert isinstance(self.source, bytes), (
                "Corrupted manifest: specified AudioSource type is 'memory', "
                f"but 'self.source' attribute is not of type 'bytes' (found: '{type(self.source).__name__}')."
            )
            source = BytesIO(self.source)

        elif self.type == "shar":

            raise RuntimeError(
                "Inconsistent state: found an AudioSource with Lhotse Shar placeholder "
                "that was not filled during deserialization."
            )

        elif self.type == "shar_ptr":

            audio_bytes = AudioCache.try_cache(self.source)
            if not audio_bytes:
                from lhotse.shar.lazy_pointer import read_payload

                audio_bytes = read_payload(self.source)
                AudioCache.add_to_cache(self.source, audio_bytes)
            source = BytesIO(audio_bytes)

        yield source

    def _read_bytes(self) -> bytes:
        """Return the encoded audio without applying recording transforms."""
        with self._open_for_reading(offset=0, duration=None) as source:
            if isinstance(source, (str, Path)):
                return Path(source).read_bytes()
            return source.read()

    def _get_format(self) -> str:
        """Get format for the audio source.
        If using 'file' or 'url' types, the format is inferred from the file extension, as in soundfile.
        If using 'memory' or 'shar_ptr' types, the format is inferred from the binary data.
        """
        if self.type in ("file", "url"):
            # Resolve audio format based on the filename
            format = os.path.splitext(self.source)[-1][1:]
            return format.lower()
        elif self.type in ("memory", "shar_ptr"):
            if self.type == "shar_ptr":
                # Route through AudioCache to avoid a second tar read when
                # load_audio() runs after _get_format() (common: format is
                # queried during recording-level introspection).
                payload = AudioCache.try_cache(self.source)
                if not payload:
                    from lhotse.shar.lazy_pointer import read_payload

                    payload = read_payload(self.source)
                    AudioCache.add_to_cache(self.source, payload)
            else:
                payload = self.source
            sf_info = sf.info(io.BytesIO(payload))
            if sf_info.format == "OGG" and sf_info.subtype == "OPUS":
                # soundfile describes opus as ogg container with opus coding
                return "opus"
            else:
                return sf_info.format.lower()
        else:
            raise NotImplementedError(
                f"Getting format not implemented for source type {self.type}"
            )
