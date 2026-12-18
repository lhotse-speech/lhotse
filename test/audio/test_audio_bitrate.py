import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lhotse.audio.backend import (
    AudioBackend,
    CompositeAudioBackend,
    LibsndfileBackend,
    TorchaudioDefaultBackend,
    TorchaudioFFMPEGBackend,
    TorchcodecBackend,
    audio_backend,
    save_audio,
)
from lhotse.audio.utils import AudioSavingError


@pytest.mark.parametrize("bitrate", [0, -1, True, 24.0, "24000"])
def test_invalid_audio_bitrate(bitrate):
    with pytest.raises(ValueError, match="positive integer"):
        save_audio(BytesIO(), np.zeros((1, 16000)), 16000, "opus", bitrate=bitrate)


@pytest.mark.parametrize("backend", [LibsndfileBackend, TorchaudioDefaultBackend])
def test_backend_rejects_unsupported_bitrate(backend):
    with pytest.raises(ValueError, match="bitrate"):
        backend().save_audio(
            BytesIO(), np.zeros((1, 16000)), 16000, "opus", bitrate=24000
        )


@pytest.mark.parametrize("dest", [Path("audio.opus"), BytesIO()])
def test_torchcodec_bitrate(monkeypatch, dest):
    module = ModuleType("torchcodec.encoders")
    encoder = Mock()
    module.AudioEncoder = Mock(return_value=encoder)
    monkeypatch.setitem(sys.modules, "torchcodec.encoders", module)

    TorchcodecBackend().save_audio(
        dest, np.zeros((1, 16000), dtype=np.float32), 16000, "opus", bitrate=24000
    )

    if isinstance(dest, Path):
        encoder.to_file.assert_called_once_with(dest, bit_rate=24000)
    else:
        encoder.to_file_like.assert_called_once_with(
            dest, format="opus", bit_rate=24000
        )


def test_torchaudio_ffmpeg_bitrate(monkeypatch):
    monkeypatch.setattr(
        "lhotse.audio.backend.check_torchaudio_version_gt", lambda version: False
    )
    module = ModuleType("torchaudio")
    module.__version__ = "2.8.0"
    module.save = Mock()
    module.io = ModuleType("torchaudio.io")
    module.io.CodecConfig = Mock()
    monkeypatch.setitem(sys.modules, "torchaudio", module)
    dest = BytesIO()
    src = torch.zeros(1, 16000)

    TorchaudioFFMPEGBackend().save_audio(dest, src, 16000, "opus", bitrate=24000)

    module.io.CodecConfig.assert_called_once_with(bit_rate=24000)
    module.save.assert_called_once_with(
        dest,
        src,
        sample_rate=16000,
        format="opus",
        encoding=None,
        backend="ffmpeg",
        compression=module.io.CodecConfig.return_value,
    )


def test_composite_bitrate_does_not_fall_back_to_default_encoding():
    unsupported = LibsndfileBackend()
    supported = TorchcodecBackend()
    supported.is_applicable = Mock(return_value=True)
    supported.save_audio = Mock()
    dest = BytesIO()
    audio = np.zeros((1, 16000), dtype=np.float32)

    with audio_backend(CompositeAudioBackend([unsupported, supported])):
        save_audio(dest, audio, 16000, "opus", bitrate=24000)

    supported.save_audio.assert_called_once_with(
        dest=dest,
        src=audio,
        sampling_rate=16000,
        format="opus",
        encoding=None,
        bitrate=24000,
    )


def test_composite_rejects_bitrate_when_no_backend_can_apply_it():
    with audio_backend(CompositeAudioBackend([LibsndfileBackend()])):
        with pytest.raises(AudioSavingError, match="bitrate"):
            save_audio(BytesIO(), np.zeros((1, 16000)), 16000, "opus", bitrate=24000)


def test_default_encoding_preserves_custom_backend_signature(monkeypatch):
    monkeypatch.setattr(
        AudioBackend, "KNOWN_BACKENDS", dict(AudioBackend.KNOWN_BACKENDS)
    )

    class LegacyBackend(AudioBackend):
        def save_audio(self, dest, src, sampling_rate, format=None, encoding=None):
            dest.write(b"encoded")

    dest = BytesIO()
    with audio_backend(LegacyBackend()):
        save_audio(dest, np.zeros((1, 16000)), 16000, "opus")
    assert dest.getvalue() == b"encoded"


@pytest.mark.parametrize("format", ["wav", "flac"])
def test_audio_bitrate_rejects_lossless_formats(format):
    with pytest.raises(ValueError, match="opus.*mp3"):
        save_audio(BytesIO(), np.zeros((1, 16000)), 16000, format, bitrate=24000)


def test_torchcodec_bitrate_rejects_mismatched_extension():
    with pytest.raises(ValueError, match="extension must match"):
        TorchcodecBackend().save_audio(
            Path("audio.wav"), np.zeros((1, 16000)), 16000, "opus", bitrate=24000
        )


def test_torchaudio_bitrate_rejects_removed_ffmpeg_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchaudio", ModuleType("torchaudio"))
    monkeypatch.setattr(
        "lhotse.audio.backend.check_torchaudio_version_gt", lambda version: True
    )
    with pytest.raises(ValueError, match="TorchcodecBackend"):
        TorchaudioFFMPEGBackend().save_audio(
            BytesIO(), np.zeros((1, 16000)), 16000, "opus", bitrate=24000
        )


@pytest.mark.parametrize(
    "backend_name", ["TorchcodecBackend", "TorchaudioFFMPEGBackend"]
)
@pytest.mark.parametrize("format", ["opus", "mp3"])
@pytest.mark.parametrize("in_memory", [False, True])
def test_bitrate_changes_encoded_size(tmp_path, backend_name, format, in_memory):
    backend = AudioBackend.new(backend_name)
    if not backend.is_applicable(BytesIO()):
        pytest.skip(f"{backend_name} is unavailable")
    if backend_name == "TorchaudioFFMPEGBackend":
        import torchaudio

        if "ffmpeg" not in torchaudio.list_audio_backends():
            pytest.skip("TorchAudio FFmpeg libraries are unavailable")
    audio = (
        np.random.default_rng(0).uniform(-0.2, 0.2, (2, 3 * 48000)).astype(np.float32)
    )
    sizes = []
    for bitrate in (24000, 96000):
        dest = BytesIO() if in_memory else tmp_path / f"audio-{bitrate}.{format}"
        # Cover extension inference for filesystem paths as well as file objects.
        backend.save_audio(
            dest, audio, 48000, format if in_memory else None, bitrate=bitrate
        )
        if in_memory:
            sizes.append(len(dest.getvalue()))
            dest.seek(0)
        else:
            sizes.append(dest.stat().st_size)
        restored, sr = LibsndfileBackend().read_audio(dest)
        assert sr == 48000
        assert restored.shape == audio.shape
        assert np.isfinite(restored).all()
    assert sizes[1] > sizes[0] * 2
