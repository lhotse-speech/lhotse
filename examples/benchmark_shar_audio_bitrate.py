"""Measure Shar storage and audio I/O on a fixed subset of a CutSet.

Example:
    python examples/benchmark_shar_audio_bitrate.py \
        --cuts cuts.jsonl.gz --output-dir benchmark --num-cuts 100 --repeats 3

Requires TorchCodec and its FFmpeg libraries. The input must reference local
audio files. This measures CPU audio I/O, not model accuracy or GPU utilization.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from lhotse import CutSet, audio_backend


def command_output(*args):
    try:
        return subprocess.check_output(
            args,
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def measure(fn):
    wall = time.perf_counter()
    cpu = time.process_time()
    result = fn()
    return result, {
        "wall_seconds": time.perf_counter() - wall,
        "cpu_seconds": time.process_time() - cpu,
    }


def decode(shar_dir, references):
    # Use the same decoder for all encodings. Include resampling to the input
    # rate so each case produces the same amount of model input.
    seen = []
    with audio_backend("LibsndfileBackend"):
        for cut in CutSet.from_shar(in_dir=shar_dir):
            reference = references[cut.id]
            audio = cut.resample(reference.sampling_rate).load_audio()
            assert audio.shape == (reference.num_channels, reference.num_samples)
            assert np.isfinite(audio).all()
            seen.append(cut.id)
    assert seen == list(references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-cuts", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.num_cuts, args.repeats, args.threads) <= 0:
        parser.error("num-cuts, repeats and threads must be positive")
    revision = command_output("git", "rev-parse", "HEAD")
    diff = command_output("git", "diff", "HEAD")
    ffmpeg_version = command_output("ffmpeg", "-version")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    cuts = CutSet.from_file(args.cuts).subset(first=args.num_cuts).to_eager()
    references = {cut.id: cut for cut in cuts}
    if not references:
        parser.error("input CutSet is empty")
    seconds = sum(c.duration for c in cuts)
    configs = [("wav", None), ("flac", None), ("opus", None)] + [
        ("opus", rate) for rate in (16000, 24000, 32000, 64000)
    ]
    # Warm up both encoders and the resampler outside timed measurements.
    with audio_backend("TorchcodecBackend"):
        for codec in ("wav", "flac", "opus"):
            warmup_dir = args.output_dir / f"warmup-{codec}"
            warmup_dir.mkdir()
            cuts.subset(first=1).to_shar(
                warmup_dir,
                fields={"recording": codec},
                create_index=False,
                warn_unused_fields=False,
            )
    results = []
    for codec, bitrate in configs:
        name = f"{codec}-{bitrate or 'default'}"
        for repeat in range(args.repeats):
            target = args.output_dir / f"{name}-{repeat}"
            target.mkdir()
            with audio_backend("TorchcodecBackend"):
                paths, export = measure(
                    lambda: cuts.to_shar(
                        target,
                        fields={"recording": codec},
                        shard_size=32,
                        create_index=False,
                        warn_unused_fields=False,
                        audio_bitrate=(
                            None if bitrate is None else {"recording": bitrate}
                        ),
                    )
                )
            payload_bytes = 0
            for path in paths["recording"]:
                with tarfile.open(path) as archive:
                    payload_bytes += sum(
                        member.size
                        for member in archive
                        if member.name.endswith(f".{codec}")
                    )
            total_bytes = sum(p.stat().st_size for p in target.iterdir())
            _, first_read = measure(lambda: decode(target, references))
            _, warm_read = measure(lambda: decode(target, references))
            result = {
                "codec": codec,
                "requested_bitrate": bitrate,
                "repeat": repeat,
                "audio_payload_bytes": payload_bytes,
                "shar_bytes": total_bytes,
                "observed_payload_bps": payload_bytes * 8 / seconds,
                "export": export,
                "first_read": first_read,
                "warm_read": warm_read,
            }
            results.append(result)
            print(json.dumps(result), flush=True)
    report = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "lhotse",
                    "torch",
                    "torchcodec",
                    "soundfile",
                    "numpy",
                )
            },
            "revision": revision,
            "dirty": None if diff is None else bool(diff),
            "torch_threads": args.threads,
            "cpu_count": os.cpu_count(),
            "processor": platform.processor(),
            "libsndfile": sf.__libsndfile_version__,
            "ffmpeg": ffmpeg_version.splitlines()[0] if ffmpeg_version else None,
            "encoder_backend": "TorchcodecBackend",
            "decoder_backend": "LibsndfileBackend",
        },
        "input": {
            "cuts": len(cuts),
            "audio_seconds": seconds,
            "manifest_sha256": hashlib.sha256(args.cuts.read_bytes()).hexdigest(),
        },
        "notes": [
            "Single-process export; CPU times exclude other processes.",
            "Reads may use the OS cache, including the first read after export.",
            "Read timing includes decode, resampling, shape and finiteness checks.",
            "Payload bitrate includes audio container overhead; it is not codec CBR.",
            "No ASR, training, network storage or GPU benchmark was performed.",
        ],
        "results": results,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
