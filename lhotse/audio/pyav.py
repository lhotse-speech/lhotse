"""Timestamp-based decoding for the optional PyAV audio backend."""

from contextlib import contextmanager
from typing import TYPE_CHECKING, BinaryIO, Iterator, Optional, Union

import numpy as np

from lhotse.audio.utils import AudioLoadingError
from lhotse.utils import Pathlike, Seconds, compute_num_samples

if TYPE_CHECKING:
    import av


@contextmanager
def open_audio_stream(
    source: Union[Pathlike, BinaryIO],
) -> Iterator[tuple["av.container.InputContainer", "av.AudioStream"]]:
    try:
        import av
    except ImportError as exc:
        raise ImportError("PyAVBackend requires 'pip install av'.") from exc

    try:
        with av.open(source, mode="r") as container:
            if len(container.streams.audio) != 1:
                raise AudioLoadingError("Expected a single audio stream")
            yield container, container.streams.audio[0]
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise AudioLoadingError(f"PyAV could not read {source}: {exc}") from exc


def stream_length(stream: "av.AudioStream") -> Optional[int]:
    """Number of playable samples, excluding the Ogg Opus decoder delay."""
    if stream.duration is None:
        return None
    length = round(stream.duration * stream.time_base * stream.rate)
    if stream.codec_context.name == "opus" and stream.container.format.name == "ogg":
        length -= stream.codec_context.delay
    return length


def pyav_load(
    source: Union[Pathlike, BinaryIO],
    offset: Seconds,
    duration: Optional[Seconds],
) -> tuple[np.ndarray, int]:
    """Seek with one second of decoder warm-up, then slice by presentation time."""
    with open_audio_stream(source) as (container, stream):
        import av

        rate = stream.rate
        start = compute_num_samples(offset, rate)
        end = stream_length(stream)
        if duration is not None:
            requested_end = start + compute_num_samples(duration, rate)
            end = requested_end if end is None else min(end, requested_end)
        if end is not None and start >= end:
            raise AudioLoadingError("Requested audio is outside the stream")
        origin = stream.start_time or 0
        if start > rate:
            container.seek(
                origin + int((start - rate) / (rate * stream.time_base)), stream=stream
            )
        position = start
        pieces = []
        convert = av.AudioResampler(format="fltp")
        for frame in container.decode(stream):
            if frame.pts is None or frame.sample_rate != rate:
                raise AudioLoadingError("Expected timestamped audio at a constant rate")
            first = round(
                (frame.pts * frame.time_base - origin * stream.time_base) * rate
            )
            if first + frame.samples <= position:
                continue
            if first > position:
                raise AudioLoadingError("Non-contiguous audio clock after seek")
            stop = first + frame.samples
            if end is not None:
                stop = min(stop, end)
            samples = convert.resample(frame)[0].to_ndarray()
            pieces.append(samples[:, position - first : stop - first])
            position = stop
            if position == end:
                break
        if not pieces:
            raise AudioLoadingError("No audio returned after seek")
        return np.concatenate(pieces, axis=1), rate
