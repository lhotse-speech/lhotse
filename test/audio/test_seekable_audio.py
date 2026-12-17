"""Random access through a real decoder and instrumented remote objects."""

from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from lhotse import AudioSource, CutSet, Recording
from lhotse.dataset import AudioSamples
from lhotse.indexing import _open_for_indexed_read
from lhotse.serialization import AIStoreIOBackend, IOBackend, io_backend


class Storage(IOBackend):
    def __init__(self, data):
        self.data = data
        self.reads = []

    def open(self, identifier, mode):
        reads = self.reads

        class File(BytesIO):
            def read(self, n=-1):
                assert n >= 0
                data = super().read(n)
                reads.append((self.tell() - len(data), len(data)))
                return data

            def readinto(self, buffer):
                data = self.read(len(buffer))
                buffer[: len(data)] = data
                return len(data)

        return File(self.data)


def test_indexed_reader_obeys_backend():
    storage = Storage(b"123456")
    with io_backend(storage), _open_for_indexed_read("s3://bucket/item") as src:
        src.seek(3)
        assert src.read(2) == b"45"


@pytest.mark.parametrize("fmt", ["WAV", "FLAC"])
@pytest.mark.parametrize("ais", [True, False])
def test_seekable_crop(monkeypatch, fmt, ais):
    rate = 48000
    raw = np.random.default_rng(91).integers(
        -32000, 32000, (rate * 24, 2), dtype=np.int16
    )
    encoded = BytesIO()
    sf.write(encoded, raw, rate, format=fmt, subtype="PCM_16")
    storage = Storage(encoded.getvalue())
    url = "s3://bucket/recording." + fmt.lower()
    source = AudioSource("seekable", [0, 1], url)
    rec = Recording("test", [source], rate, len(raw), len(raw) / rate)
    rec = Recording.from_dict(rec.to_dict())
    assert rec.sources[0].format == fmt.lower()
    if ais:
        monkeypatch.setattr(
            "lhotse.ais.AISRangeReader", lambda uri: storage.open(uri, "rb")
        )
    with io_backend(AIStoreIOBackend() if ais else storage):
        cut = rec.to_cut().truncate(offset=11, duration=1)
        audio, lengths = AudioSamples(use_batch_loader=ais, mono_downmix=False)(
            CutSet.from_cuts([cut, cut.with_id("repeat")])
        )
        np.testing.assert_array_equal(audio[0], raw[11 * rate : 12 * rate].T / 32768)
        np.testing.assert_array_equal(audio[0], audio[1])
        assert lengths.tolist() == [rate, rate]
        assert storage.reads
        assert sum(n for _, n in storage.reads) < len(storage.data) // 2
        assert len(storage.reads) == len(set(storage.reads))


@pytest.mark.parametrize("rate", [44100, 48000])
def test_partial_resampling_on_recording_clock(tmp_path, rate):
    raw = np.random.default_rng(91).integers(
        -30000, 30000, (3 * rate, 2), dtype=np.int16
    )
    file = tmp_path / "test.wav"
    sf.write(file, raw, rate)
    rec = Recording.from_file(file)
    reference = rec.resample(16000).load_audio()
    rec.sources[0].type = "seekable"
    crop = rec.to_cut().truncate(offset=1 + 1 / rate, duration=1)
    np.testing.assert_array_equal(
        crop.resample(16000).load_audio(), reference[:, 16000:32000]
    )
    np.testing.assert_array_equal(
        crop.with_channels(1).load_audio(), raw[rate + 1 : 2 * rate + 1, 1:2].T / 32768
    )


def test_seekable_truncated_reply():
    class Broken(Storage):
        def open(self, identifier, mode):
            class Truncated(BytesIO):
                def read(self, n=-1):
                    return super().read(n - 1)

            return Truncated(self.data)

    from lhotse.audio.utils import AudioLoadingError

    with (
        io_backend(Broken(b"x" * 40000)),
        pytest.raises(AudioLoadingError, match="Range read failed"),
    ):
        AudioSource("seekable", [0], "s3://bucket/a.wav").load_audio(duration=1)


def test_mirror_bypasses_remote_client(tmp_path, monkeypatch):
    data = np.arange(48000, dtype=np.int16)
    (tmp_path / "bucket").mkdir()
    sf.write(tmp_path / "bucket" / "a.wav", data, 16000)
    monkeypatch.setenv("LHOTSE_S3_LOCAL_MIRROR_ROOTS", str(tmp_path))
    src = AudioSource("seekable", [0], "s3://bucket/a.wav")
    with io_backend(Storage(b"")):
        out = src.load_audio(offset=1, duration=1)
    np.testing.assert_array_equal(out[0], data[16000:32000] / 32768)


def test_seekable_opus_remote():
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
    source = AudioSource("seekable", [0, 1], "s3://bucket/recording.opus")
    with io_backend(storage):
        reference = source.load_audio(duration=39)
        storage.reads.clear()
        span = source.load_audio(offset=37.5, duration=1)
    np.testing.assert_allclose(span, reference[:, 1800000:1848000], atol=1e-5)
    assert sum(size for _, size in storage.reads) < len(storage.data)


def test_seekable_downmix_and_invalid_metadata(tmp_path):
    from lhotse.audio.utils import AudioLoadingError

    pcm = np.arange(32000, dtype=np.int16).reshape(-1, 2)
    file = tmp_path / "pair.wav"
    sf.write(file, pcm, 16000)
    source = AudioSource("seekable", [0], str(file), downmix_channels=2)
    rec = Recording("test", [source], 16000, 16000, 1)
    out = Recording.from_dict(rec.to_dict()).load_audio()
    np.testing.assert_array_equal(out, pcm.mean(axis=1, keepdims=True).T / 32768)
    with pytest.raises(AudioLoadingError, match="sampling rate"):
        source.load_audio(expected_sampling_rate=8000)
    source.downmix_channels = 4
    with pytest.raises(AudioLoadingError, match="channel count"):
        source.load_audio()


def test_backend_restored_when_decoder_fails():
    from lhotse.serialization import get_current_io_backend

    previous = get_current_io_backend()
    with pytest.raises(RuntimeError):
        with io_backend(Storage(b"")):
            raise RuntimeError("failed")
    assert get_current_io_backend() is previous
