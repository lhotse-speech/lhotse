from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from lhotse import CutSet, Recording, audio_backend
from lhotse.audio.backend import TorchcodecBackend, torchaudio_ffmpeg_backend_available
from lhotse.shar import AudioTarWriter, SharWriter
from lhotse.testing.dummies import dummy_recording


@pytest.mark.parametrize("bitrate", [0, -1, True, 24.0, "24000"])
def test_audio_tar_writer_rejects_invalid_bitrate(tmp_path, bitrate):
    with pytest.raises(ValueError, match="positive integer"):
        AudioTarWriter(tmp_path / "audio.tar", format="opus", bitrate=bitrate)


@pytest.mark.parametrize("format", ["wav", "flac", "original"])
def test_audio_tar_writer_rejects_bitrate_for_other_formats(tmp_path, format):
    with pytest.raises(ValueError, match="opus.*mp3"):
        AudioTarWriter(tmp_path / "audio.tar", format=format, bitrate=24000)


@pytest.mark.parametrize("fields", [{}, {"recording": "wav"}, {"features": "numpy"}])
def test_shar_rejects_bitrate_for_missing_or_non_lossy_field(tmp_path, fields):
    with pytest.raises(ValueError, match="audio_bitrate"):
        SharWriter(tmp_path, fields=fields, audio_bitrate={"recording": 24000})


def test_shar_uses_separate_bitrates_for_audio_fields(tmp_path):
    cut = dummy_recording(0, with_data=True).to_cut()
    cut.custom_recording = cut.recording
    with patch("lhotse.shar.writers.audio.save_audio") as save:
        with SharWriter(
            tmp_path,
            fields={"recording": "opus", "custom_recording": "mp3"},
            audio_bitrate={"recording": 24000, "custom_recording": 64000},
            warn_unused_fields=False,
            create_index=False,
        ) as writer:
            writer.write(cut)
    assert [call.kwargs["bitrate"] for call in save.call_args_list] == [24000, 64000]
    assert [call.kwargs["format"] for call in save.call_args_list] == ["opus", "mp3"]


def test_to_shar_passes_bitrate(tmp_path):
    cuts = CutSet.from_cuts([dummy_recording(0, with_data=True).to_cut()])
    with patch("lhotse.shar.writers.audio.save_audio") as save:
        cuts.to_shar(
            tmp_path,
            fields={"recording": "opus"},
            audio_bitrate={"recording": 24000},
            warn_unused_fields=False,
            create_index=False,
        )
    assert save.call_args.kwargs["bitrate"] == 24000


@pytest.mark.parametrize("num_jobs", [1, 2])
def test_to_shar_bitrate_roundtrip(tmp_path, monkeypatch, num_jobs):
    if TorchcodecBackend().is_applicable(tmp_path / "audio.wav"):
        backend = "TorchcodecBackend"
    elif torchaudio_ffmpeg_backend_available():
        import torchaudio

        if "ffmpeg" not in torchaudio.list_audio_backends():
            pytest.skip("TorchAudio FFmpeg libraries are unavailable")
        backend = "TorchaudioFFMPEGBackend"
    else:
        pytest.skip("Requires an FFmpeg audio encoder")
    src = tmp_path / "audio.wav"
    audio = np.random.default_rng(0).uniform(-0.2, 0.2, (48000, 2))
    sf.write(src, audio, 48000)
    with audio_backend("LibsndfileBackend"):
        recording = Recording.from_file(src)
    cuts = CutSet.from_cuts([recording.to_cut().with_id(str(i)) for i in range(4)])
    monkeypatch.setenv("LHOTSE_AUDIO_BACKEND", backend)
    sizes = []
    for bitrate in (24000, 96000):
        target = tmp_path / str(bitrate)
        target.mkdir()
        with audio_backend(backend):
            paths = cuts.to_shar(
                target,
                fields={"recording": "opus"},
                audio_bitrate={"recording": bitrate},
                shard_size=2,
                num_jobs=num_jobs,
                create_index=False,
            )
        sizes.append(sum(Path(p).stat().st_size for p in paths["recording"]))
        with audio_backend("LibsndfileBackend"):
            restored = list(CutSet.from_shar(in_dir=target))
            assert [c.id for c in restored] == [c.id for c in cuts]
            for cut in restored:
                assert cut.duration == 1.0
                decoded = cut.load_audio()
                assert decoded.shape == (2, 48000)
                assert np.isfinite(decoded).all()
    assert sizes[1] > sizes[0]
