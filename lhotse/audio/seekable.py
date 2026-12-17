"""Seekable, bounded reads for independently addressable audio objects."""

import io
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from math import gcd

import numpy as np

from lhotse.audio.backend import soundfile_load
from lhotse.audio.utils import AudioLoadingError
from lhotse.utils import compute_num_samples, is_valid_url

_PAGE = 128 * 1024
_PAGES = 128
_batch_pages = ContextVar("audio_pages", default=None)


@contextmanager
def audio_read_batch():
    """Reuse up to 16 MiB of encoded ranges in the current batch only."""
    with ExitStack() as stack:
        token = _batch_pages.set((OrderedDict(), {}, stack))
        try:
            yield
        finally:
            _batch_pages.reset(token)


@contextmanager
def _remote_audio(path):
    from lhotse.indexing import _open_for_indexed_read

    batch = _batch_pages.get()
    if batch is not None:
        pages, handles, stack = batch
        # Reuse the size probe and open handle for repeated tracks. Bound
        # descriptors even when one batch contains many distinct objects.
        if path not in handles and len(handles) < 16:
            handle = stack.enter_context(_open_for_indexed_read(path))
            handles[path] = handle, handle.seek(0, io.SEEK_END)
        if path in handles:
            handle, size = handles[path]
            yield _PagedAudio(handle, path, size, pages)
            return
    else:
        pages = OrderedDict()
    with _open_for_indexed_read(path) as handle:
        yield _PagedAudio(handle, path, handle.seek(0, io.SEEK_END), pages)


class _PagedAudio:
    """Translate the decoder's small reads into aligned remote requests."""

    def __init__(self, handle, path, size, pages):
        self.handle = handle
        self.path = path
        self.position = 0
        self.size = size
        self.pages = pages
        self.error = None

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        pos = (0, self.position, self.size)[whence] + offset
        if pos < 0:
            raise ValueError("negative seek")
        self.position = pos
        return pos

    def _page(self, start):
        key = (self.path, self.size, start)
        if key in self.pages:
            self.pages.move_to_end(key)
            return self.pages[key]
        count = min(_PAGE, self.size - start)
        self.handle.seek(start)
        block = self.handle.read(count)
        if len(block) != count:
            raise AudioLoadingError(
                f"Expected {count} bytes at offset {start}, received {len(block)}"
            )
        if len(self.pages) >= _PAGES:
            self.pages.popitem(last=False)
        self.pages[key] = block
        return block

    def read(self, size=-1):
        # libsndfile callbacks cannot propagate Python exceptions. Preserve the
        # original failure even if a decoder returns a plausible short result.
        if self.error is not None:
            return b""
        end = self.size if size < 0 else min(self.position + size, self.size)
        data = bytearray()
        try:
            while self.position < end:
                start = self.position // _PAGE * _PAGE
                stop = min(end, start + _PAGE)
                data.extend(self._page(start)[self.position - start : stop - start])
                self.position = stop
        except Exception as exc:
            self.error = exc
            return b""
        return bytes(data)


def load_seekable_audio(path, offset, duration):
    """Decode an interval of a seekable recording using local or remote I/O."""
    from lhotse.audio.source import resolve_s3_to_local_mirror

    path = resolve_s3_to_local_mirror(str(path))
    decoder = (
        _read_timestamped
        if path.lower().endswith((".m4a", ".mp4", ".opus", ".ogg"))
        else soundfile_load
    )
    if not is_valid_url(path):
        return decoder(path, offset=offset, duration=duration)
    with _remote_audio(path) as source:
        try:
            result = decoder(source, offset=offset, duration=duration)
        finally:
            if source.error is not None:
                raise AudioLoadingError(
                    f"Range read failed for {path}"
                ) from source.error
        return result


def resampling_window(offset, duration, total, rate, source_rate):
    """Read a guard on a common time grid, returning an output sample slice."""
    first = compute_num_samples(offset, rate)
    last = total if duration is None else first + compute_num_samples(duration, rate)
    if not 0 <= first < last <= total:
        raise AudioLoadingError("Requested audio is outside the recording")
    # An integer number of periods corresponds to exact samples on both clocks.
    period = rate // gcd(rate, source_rate)
    guard = (rate + 99) // 100
    left = max(0, (first - guard) // period * period)
    right = (last + guard + period - 1) // period * period
    length = None if right >= total else (right - left) / rate
    return left / rate, length, slice(first - left, last - left)


def _read_timestamped(source, offset, duration):
    """Seek in a single compressed stream and trim by presentation timestamp."""
    try:
        import av
    except ImportError as exc:
        raise ImportError("Seekable MP4 and Ogg audio requires pip install av") from exc

    with av.open(source, mode="r") as container:
        if len(container.streams.audio) != 1:
            raise AudioLoadingError("Expected one audio stream")
        stream = container.streams.audio[0]
        rate = stream.rate
        start = compute_num_samples(offset, rate)
        end = None if duration is None else start + compute_num_samples(duration, rate)
        origin = stream.start_time or 0
        # Decode a warm-up interval for decoder state before returning any samples.
        if start > rate:
            container.seek(
                origin + int((start - rate) / (rate * stream.time_base)), stream=stream
            )
        position = start
        pieces = []
        for frame in container.decode(stream):
            if (
                frame.pts is None
                or frame.sample_rate != rate
                or frame.format.name != "fltp"
            ):
                raise AudioLoadingError("Expected timestamped planar float audio")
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
            pieces.append(frame.to_ndarray()[:, position - first : stop - first])
            position = stop
            if position == end:
                break
        if not pieces:
            raise AudioLoadingError("No audio returned after seek")
        return np.concatenate(pieces, axis=1), rate
