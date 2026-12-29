"""Bounded random access to encoded audio in object storage."""

import io
import os
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import BinaryIO, Iterator, Optional

from lhotse.audio.utils import AudioLoadingError
from lhotse.serialization import open_seekable

_PAGE_SIZE = 128 * 1024
_MAX_PAGES = 128  # 16 MiB of encoded audio
_MAX_HANDLES = 16
_Pages = OrderedDict[tuple[str, int, int], bytes]


def audio_range_reads_enabled() -> bool:
    """Whether URL-backed audio should use the backend's random-access reader."""
    return os.environ.get("LHOTSE_AUDIO_RANGE_READS") == "1"


class CachedRangeReader:
    """Give a decoder its own cursor over aligned, cacheable byte ranges."""

    def __init__(self, handle: BinaryIO, path: str, size: int, pages: _Pages):
        self.handle = handle
        self.name = path
        self.size = size
        self.pages = pages
        self.position = 0
        self.error: Optional[Exception] = None

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError(f"Unsupported seek mode: {whence}")
        if offset < 0:
            raise ValueError("Cannot seek before the start of a file")
        self.position = offset
        return offset

    def _page(self, start: int) -> bytes:
        key = (self.name, self.size, start)
        if key in self.pages:
            self.pages.move_to_end(key)
            return self.pages[key]
        count = min(_PAGE_SIZE, self.size - start)
        self.handle.seek(start)
        block = self.handle.read(count)
        if len(block) != count:
            raise EOFError(
                f"Expected {count} bytes at offset {start}, received {len(block)}"
            )
        if len(self.pages) >= _MAX_PAGES:
            self.pages.popitem(last=False)
        self.pages[key] = block
        return block

    def read(self, size: int = -1) -> bytes:
        # libsndfile callbacks swallow Python exceptions. Propagate the first
        # failure when the decoder exits, even if it returned plausible audio.
        if self.error is not None:
            return b""
        end = self.size if size < 0 else min(self.position + size, self.size)
        data = bytearray()
        try:
            while self.position < end:
                start = self.position // _PAGE_SIZE * _PAGE_SIZE
                stop = min(end, start + _PAGE_SIZE)
                data.extend(self._page(start)[self.position - start : stop - start])
                self.position = stop
        except Exception as exc:
            self.error = exc
            return b""
        return bytes(data)


class _AudioReadCache:
    def __init__(self, stack: Optional[ExitStack] = None):
        self.pages: _Pages = OrderedDict()
        self.handles: dict[str, tuple[BinaryIO, int]] = {}
        self.stack = stack

    def reader(self, path: str, temporary: ExitStack) -> CachedRangeReader:
        if path in self.handles:
            handle, size = self.handles[path]
        else:
            handle = temporary.enter_context(open_seekable(path))
            size = handle.seek(0, io.SEEK_END)
            # Transfer ownership only after a successful size probe. Extra
            # objects stay open just for the current decode.
            if self.stack is not None and len(self.handles) < _MAX_HANDLES:
                self.stack.enter_context(temporary.pop_all())
                self.handles[path] = handle, size
        return CachedRangeReader(handle, path, size, self.pages)


_batch_cache: ContextVar[Optional[_AudioReadCache]] = ContextVar(
    "audio_read_cache", default=None
)


@contextmanager
def audio_read_cache(*, enabled: bool) -> Iterator[None]:
    """Share pages and handles only while reading a batch serially."""
    if not enabled or not audio_range_reads_enabled():
        yield
        return
    with ExitStack() as stack:
        token = _batch_cache.set(_AudioReadCache(stack))
        try:
            yield
        finally:
            _batch_cache.reset(token)


@contextmanager
def open_audio_range(path: str) -> Iterator[CachedRangeReader]:
    """Keep transport and callback failures visible to fault-tolerant loaders."""
    try:
        with ExitStack() as temporary:
            cache = _batch_cache.get() or _AudioReadCache()
            reader = cache.reader(path, temporary)
            try:
                yield reader
            finally:
                if reader.error is not None:
                    raise reader.error
    except (AudioLoadingError, ImportError):
        raise
    except Exception as exc:
        raise AudioLoadingError(f"Range read failed for {path}: {exc}") from exc
