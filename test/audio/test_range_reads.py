"""Random access through a real decoder and instrumented remote objects."""

import warnings
from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from lhotse import (
    AudioSource,
    CutSet,
    Recording,
    audio_backend,
    get_current_audio_backend,
)
from lhotse.audio import AudioLoadingError
from lhotse.audio.backend import TorchcodecBackend
from lhotse.audio.range_reader import audio_read_cache
from lhotse.caching import AudioCache
from lhotse.dataset import AudioSamples
from lhotse.indexing import _open_for_indexed_read
from lhotse.serialization import (
    AIStoreIOBackend,
    CompositeIOBackend,
    IOBackend,
    SmartOpenIOBackend,
    io_backend,
    open_seekable,
)
from lhotse.testing.dummies import dummy_recording
from lhotse.utils import is_torchcodec_available


class Storage(IOBackend):
    def __init__(self, data):
        self.data = data
        self.reads = []
        self.files = []

    def supports_range_reads(self, identifier):
        return True

    def open(self, identifier, mode):
        reads = self.reads

        class File(BytesIO):
            def read(self, n=-1):
                assert n >= 0
                data = super().read(n)
                reads.append((self.tell() - len(data), len(data)))
                return data

        self.files.append(File(self.data))
        return self.files[-1]


def test_indexed_reader_obeys_backend():
    storage = Storage(b"123456")
    with io_backend(storage), _open_for_indexed_read("s3://bucket/item") as src:
        src.seek(3)
        assert src.read(2) == b"45"


@pytest.mark.parametrize("fmt", ["WAV", "FLAC"])
@pytest.mark.parametrize("ais", [True, False])
def test_url_crop(monkeypatch, fmt, ais):
    rate = 48000
    raw = np.random.default_rng(91).integers(
        -32000, 32000, (rate * 24, 2), dtype=np.int16
    )
    encoded = BytesIO()
    sf.write(encoded, raw, rate, format=fmt, subtype="PCM_16")
    storage = Storage(encoded.getvalue())
    url = "s3://bucket/recording." + fmt.lower()
    rec = Recording(
        id="test",
        sources=[AudioSource(type="url", channels=[0, 1], source=url)],
        sampling_rate=rate,
        num_samples=len(raw),
        duration=len(raw) / rate,
    )
    assert rec == Recording.from_dict(rec.to_dict())
    if ais:
        monkeypatch.setattr(
            "lhotse.ais.batch_loader.get_aistore_client",
            lambda: pytest.fail("unexpected whole-object prefetch"),
        )
        monkeypatch.setattr(
            "lhotse.ais.AISRangeReader", lambda uri: storage.open(uri, "rb")
        )
    with io_backend(CompositeIOBackend([AIStoreIOBackend() if ais else storage])):
        cut = rec.to_cut().truncate(offset=11, duration=1)
        overlapping = rec.to_cut().truncate(offset=11.5, duration=1)
        audio, lengths = AudioSamples(use_batch_loader=ais, mono_downmix=False)(
            CutSet.from_cuts([cut, overlapping, cut.with_id("repeat")])
        )
        assert audio.numpy().dtype == np.float32
        np.testing.assert_array_equal(audio[0], raw[11 * rate : 12 * rate].T / 32768)
        np.testing.assert_array_equal(
            audio[1], raw[int(11.5 * rate) : int(12.5 * rate)].T / 32768
        )
        np.testing.assert_array_equal(audio[2], audio[0])
        assert lengths.tolist() == [rate, rate, rate]
        assert len(storage.files) == 1
        assert storage.files[0].closed
        assert storage.reads
        assert sum(n for _, n in storage.reads) < len(storage.data) // 2
        assert len(storage.reads) == len(set(storage.reads))


@pytest.mark.skipif(not is_torchcodec_available(), reason="Requires torchcodec")
def test_default_backend_falls_back_to_torchcodec_for_m4a(tmp_path):
    path = tmp_path / "audio.m4a"
    samples = np.zeros((1, 16000), dtype=np.float32)
    samples[0, 4725] = 0.9
    TorchcodecBackend().save_audio(path, samples, sampling_rate=16000)
    storage = Storage(path.read_bytes())
    source = AudioSource("url", [0], "s3://bucket/audio.m4a")
    with io_backend(storage), audio_backend("default"):
        with pytest.warns(UserWarning, match="entire file"):
            crop = source.load_audio(offset=0.25, duration=0.25)
        memory = Recording.from_bytes(storage.data, recording_id="aac")
        assert memory.sampling_rate == 16000
        np.testing.assert_array_equal(
            crop, memory.load_audio(offset=0.25, duration=0.25)
        )
    assert crop.shape == (1, 4000)
    assert crop.dtype == np.float32
    assert np.argmax(np.abs(crop[0])) == 725


def test_padded_custom_recording_reads_only_the_crop():
    memory = dummy_recording(0, duration=24, with_data=True)
    storage = Storage(memory.sources[0].source)
    cut = memory.to_cut().truncate(offset=11, duration=1)
    cut.target = memory.copy_with(
        sources=[AudioSource("url", [0], "s3://bucket/target.wav")]
    )
    padded = cut.pad(duration=2, direction="both")
    with io_backend(storage):
        audio, lengths = AudioSamples(use_batch_loader=True)(
            CutSet.from_cuts([padded]), recording_field="target"
        )
    assert lengths.tolist() == [32000]
    np.testing.assert_array_equal(audio, padded.load_audio())
    assert sum(n for _, n in storage.reads) < len(storage.data) // 2


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_fault_tolerant_url_read(missing, partial, monkeypatch):
    good = dummy_recording(0, with_data=True).to_cut()
    source = AudioSource(type="url", channels=[0], source="s3://bucket/bad.wav")
    bad = (
        dummy_recording(1, duration=3 if partial else 1)
        .copy_with(sources=[source])
        .to_cut()
    )
    if partial:
        bad = bad.truncate(offset=1, duration=1)

    stream = BytesIO(b"invalid audio")

    def open_object(path, mode):
        if missing:
            raise FileNotFoundError("missing object")
        return stream

    backend = Storage(b"")
    monkeypatch.setattr(backend, "open", open_object)
    with io_backend(backend):
        audio, lengths, kept = AudioSamples(fault_tolerant=True)(
            CutSet.from_cuts([good, bad])
        )
    assert list(kept.ids) == [good.id]
    assert lengths.tolist() == [good.num_samples]
    np.testing.assert_array_equal(audio, good.load_audio())
    if not missing:
        assert stream.closed


def test_truncated_range_reply():
    class Broken(Storage):
        def open(self, identifier, mode):
            class Truncated(BytesIO):
                def read(self, n=-1):
                    return super().read(n - 1)

            return Truncated(self.data)

    with (
        io_backend(Broken(b"x" * 40000)),
        pytest.raises(AudioLoadingError, match="Range read failed"),
    ):
        AudioSource("url", [0], "s3://bucket/a.wav").load_audio(duration=1)


@pytest.mark.parametrize("partial", [False, True])
def test_mirror_bypasses_remote_client(tmp_path, monkeypatch, partial):
    data = np.arange(48000, dtype=np.int16)
    (tmp_path / "bucket").mkdir()
    sf.write(tmp_path / "bucket" / "a.wav", data, 16000)
    monkeypatch.setenv("LHOTSE_S3_LOCAL_MIRROR_ROOTS", str(tmp_path))
    src = AudioSource("url", [0], "s3://bucket/a.wav")
    with io_backend(Storage(b"")):
        out = src.load_audio(offset=1, duration=1) if partial else src.load_audio()
    expected = data[16000:32000] if partial else data
    np.testing.assert_array_equal(out[0], expected / 32768)


def test_pyav_opus_remote():
    pytest.importorskip("av")
    if not sf.check_format("OGG", "OPUS"):
        pytest.skip("libsndfile built without Opus")
    rate = 48000
    raw = np.random.default_rng(91).integers(
        -32000, 32000, (rate * 75, 2), dtype=np.int16
    )
    encoded = BytesIO()
    sf.write(encoded, raw, rate, format="OGG", subtype="OPUS")
    storage = Storage(encoded.getvalue())
    source = AudioSource("url", [0, 1], "s3://bucket/recording.opus")
    with io_backend(storage), audio_backend("PyAVBackend"):
        reference = source.load_audio(duration=39)
        storage.reads.clear()
        span = source.load_audio(offset=37.5, duration=1)
    np.testing.assert_allclose(span, reference[:, 1800000:1848000], atol=1e-5)
    assert sum(size for _, size in storage.reads) < len(storage.data)


def test_backend_restored_when_decoder_fails():
    from lhotse.serialization import get_current_io_backend

    previous = get_current_io_backend()
    decoder = get_current_audio_backend()
    with pytest.raises(RuntimeError):
        with io_backend(Storage(b"")), audio_backend("PyAVBackend"):
            raise RuntimeError("failed")
    assert get_current_io_backend() is previous
    assert get_current_audio_backend() is decoder


def test_url_without_range_support(monkeypatch):
    # Even a seekable stream might need to download the entire object to seek.
    memory = dummy_recording(0, with_data=True)
    backend = IOBackend()
    stream = BytesIO(memory.sources[0].source)
    monkeypatch.setattr(stream, "seek", lambda *args: pytest.fail("unexpected seek"))
    monkeypatch.setattr(backend, "open", lambda path, mode: stream)
    source = AudioSource(type="url", channels=[0], source="s3://bucket/full.wav")
    with io_backend(backend), pytest.warns(UserWarning, match="entire file") as caught:
        audio = source.load_audio(offset=0.25, duration=0.25)
    message = str(caught[0].message)
    assert source.source in message
    assert "offset=0.25s" in message and "duration=0.25s" in message
    assert f"{len(memory.sources[0].source)} bytes" in message
    assert "Byte ranges are unavailable" in message
    assert stream.closed
    np.testing.assert_array_equal(audio, memory.load_audio()[:, 4000:8000])


@pytest.mark.parametrize("cache", [True, False])
def test_full_range_transfer_warns_only_on_cache_miss(cache):
    memory = dummy_recording(0, with_data=True)
    storage = Storage(memory.sources[0].source)
    url = "s3://user:secret@bucket/audio.wav?signature=secret#secret"
    source = AudioSource("url", [0], url)
    with (
        io_backend(storage),
        audio_read_cache(enabled=cache),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("default", UserWarning)
        for _ in range(2):
            audio = source.load_audio(offset=0.25)
            np.testing.assert_array_equal(audio, memory.load_audio()[:, 4000:])
    transfers = 1 if cache else 2
    assert storage.reads == [(0, len(storage.data))] * transfers
    assert len(caught) == transfers
    message = str(caught[0].message)
    assert "s3://bucket/audio.wav" in message and "secret" not in message
    assert "offset=0.25s" in message and "duration=to end" in message
    assert "100%" in message and f"{len(storage.data)} bytes" in message
    assert "single byte range" in message


@pytest.mark.parametrize("last_page, expected_warnings", [(0, 0), (4, 1)])
def test_full_range_transfer_counts_distinct_pages(
    monkeypatch, last_page, expected_warnings
):
    # Re-fetching an evicted page transfers bytes but leaves a gap in the file.
    monkeypatch.setattr("lhotse.audio.range_reader._PAGE_SIZE", 4)
    monkeypatch.setattr("lhotse.audio.range_reader._MAX_PAGES", 1)
    storage = Storage(b"0123456789")
    source = AudioSource("url", [0], "ais://bucket/audio.mp3")
    with io_backend(storage), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with source._open_for_reading(offset=3.5, duration=0.5) as stream:
            for start in (0, 8, last_page):
                stream.seek(start)
                assert stream.read(1) == storage.data[start : start + 1]
    assert len(caught) == expected_warnings
    if expected_warnings:
        assert "all 3 pages" in str(caught[0].message)


def test_undecodable_audio_reports_the_object():
    source = AudioSource("url", [0], "ais://bucket/audio.raw?signature=secret")
    with (
        io_backend(Storage(bytes(32000))),
        pytest.warns(UserWarning, match="entire file"),
        pytest.raises(AudioLoadingError, match="ais://bucket/audio.raw") as error,
    ):
        source.load_audio(offset=0.25, duration=0.5)
    assert "secret" not in str(error.value)
    assert "AttributeError" not in str(error.value)


@pytest.mark.parametrize("ranges", [False, True])
def test_cached_url_crop(monkeypatch, ranges):
    memory = dummy_recording(0, with_data=True)
    stream = BytesIO(memory.sources[0].source)
    backend = Storage(b"") if ranges else IOBackend()
    monkeypatch.setattr(backend, "open", lambda path, mode: stream)
    monkeypatch.setattr(
        backend, "open_seekable", lambda path: pytest.fail("unexpected range")
    )
    source = AudioSource("url", [0], "s3://bucket/cached.wav")
    previous = AudioCache.enabled()
    AudioCache.enable()
    try:
        with io_backend(backend), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            if ranges:
                np.testing.assert_array_equal(source.load_audio(), memory.load_audio())
            for offset in (0, 0.5):
                audio = source.load_audio(offset=offset, duration=0.5)
                start = int(offset * memory.sampling_rate)
                np.testing.assert_array_equal(
                    audio, memory.load_audio()[:, start : start + 8000]
                )
        assert len(caught) == (0 if ranges else 1)
        assert stream.closed
    finally:
        AudioCache.enable(previous)


@pytest.mark.parametrize("bounded", [False, True])
def test_smart_open_only_uses_bounded_s3_reads(monkeypatch, bounded):
    s3 = pytest.importorskip("smart_open.s3")
    monkeypatch.setattr(s3, "MISSING_DEPS", False, raising=False)
    monkeypatch.setattr(
        s3, "open", (lambda range_chunk_size=None: None) if bounded else (lambda: None)
    )
    backend = SmartOpenIOBackend()
    backend._supports_s3_ranges.cache_clear()
    try:
        assert backend.supports_range_reads("s3://bucket/a.wav") is bounded
        assert not backend.supports_range_reads("https://example.org/a.wav")
    finally:
        backend._supports_s3_ranges.cache_clear()


def test_smart_open_range_parameters(monkeypatch):
    from lhotse.utils import SmartOpen

    params = {"client": object(), "buffer_size": 4096}
    monkeypatch.setattr(SmartOpen, "transport_params", params.copy())

    def fake_open(uri, mode, transport_params, compression):
        assert mode == "rb"
        assert compression == "disable"
        assert transport_params == dict(
            params, defer_seek=True, range_chunk_size=128 * 1024
        )
        return BytesIO(b"test")

    monkeypatch.setattr(SmartOpen, "smart_open", fake_open)
    with io_backend(SmartOpenIOBackend()), open_seekable("s3://bucket/file") as src:
        assert src.read() == b"test"
    assert SmartOpen.transport_params == params
