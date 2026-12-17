Indexed Manifests and IteratorNodes
===================================

Indexed manifests are the foundation for exact O(1) restore of Lhotse's
dataloading pipeline. This page explains what they are, how they compose through
lazy iterator graphs, how checkpointing uses them, and what contract new
``IteratorNode`` implementations must satisfy.

What an indexed manifest is
---------------------------

An indexed manifest is a lazy manifest backed by an auxiliary binary ``.idx``
file that lets Lhotse jump directly to a specific example instead of scanning
from the beginning.

Typical examples are:

* an uncompressed ``.jsonl`` manifest with ``cuts.jsonl.idx``
* a gzip ``.jsonl.gz`` manifest with ``cuts.jsonl.gz.idx`` and
  ``cuts.jsonl.gz.gzidx``
* an uncompressed Shar manifest shard such as ``cuts.000000.jsonl`` together
  with ``cuts.000000.jsonl.idx``
* an uncompressed tar shard together with ``recording.000000.tar.idx``

When the underlying data is indexed, Lhotse can reconstruct a buffered example
directly during checkpoint restore rather than replaying earlier batches.
Sampler checkpointing requires indexed inputs: since Lhotse 2.0, eager
``CutSet`` objects and streaming manifests cannot be checkpointed.

Creating indexes
----------------

For standalone manifests:

.. code-block:: bash

   lhotse index jsonl /path/to/cuts.jsonl
   lhotse index jsonl /path/to/cuts.jsonl.gz
   lhotse index tar /path/to/recording.tar

For Shar:

.. code-block:: bash

   lhotse index shar /path/to/shar_dir/

When writing Shar from Python, enable index creation. With ``lhotse[gzip]``
installed, both plain and gzip JSONL shards are indexed as they are finalized:

.. code-block:: python

   from lhotse.shar import SharWriter

   writer = SharWriter(
       "data/",
       fields={"recording": "wav"},
       shard_size=1000,
       compress_jsonl=True,
       create_index=True,
   )

.. note::

   Gzip JSONL requires the optional ``indexed_gzip`` dependency
   (``pip install lhotse[gzip]``). The ``.idx`` offsets address the
   uncompressed byte stream, while ``.gzidx`` stores gzip decompression
   checkpoints. Both files must travel with the source or its index mirror.
   Gzip seeks decompress at most the configured checkpoint spacing, so they
   have bounded work per lookup rather than a single physical byte-range read.
   Pipes and compressed tar files remain unsupported. Remote sources require
   a seekable storage backend.

   Automatic reader selection falls back to streaming when ``indexed_gzip``
   is unavailable, even if gzip sidecars exist. Explicit ``indexed=True``
   still requires the dependency. Shar writing reports indexing failures as
   warnings; completed source shards remain readable in streaming mode.

By default, indexed readers create a missing index when they open a source,
which reads the whole file and writes the sidecar next to it (or under
``indexes_root``). In training jobs this can mean many processes indexing the
same files at startup. Pass ``auto_create_index=False`` to
``CutSet.from_shar``, :class:`~lhotse.shar.readers.indexed.LazyIndexedSharIterator`,
:class:`~lhotse.lazy.LazyIndexedManifestIterator`,
:class:`~lhotse.indexing.IndexedJsonlReader` or
:class:`~lhotse.indexing.IndexedTarReader` to require pre-built indexes instead:
a missing index then raises ``FileNotFoundError``, for local and remote
(``s3://``, ``ais://``) sources alike.

.. code-block:: python

   cuts = CutSet.from_shar(in_dir="ais://bucket/shar", indexed=True, auto_create_index=False)

Packing many sidecars into one ``.idxpack``
-------------------------------------------

A very large sharded dataset may have hundreds of thousands of ``.idx``
sidecars. Opening one reader per shard can then spend significant time on
filesystem metadata operations and create one Python or NumPy object per index.
An ``.idxpack`` is an optional storage optimization for this case: it combines
the existing sidecar payloads, ordered shard catalog, and collection metadata
into one immutable, memory-mapped file. Opening the pack maps one file and the
operating system faults in offset pages only when records are requested.

An index pack does not replace the source data or change checkpoint semantics.
For gzip JSONL, it stores offsets into the uncompressed stream and embeds the
``.gzidx`` seek index. After packing, the loose ``.idx`` and ``.gzidx`` files
are unnecessary for packed reads. The reader verifies the embedded seek index
before opening the gzip source. The pack is built from sidecars that already
exist. The pack itself must be a local seekable file.
Lhotse deliberately leaves dataset discovery to the caller, so a pack can hold
one or more application-defined logical collections (for example, a manifest
collection and a payload collection).

The following example packs two ordered CutSet JSONL shards and reads them as
one lazy virtual collection:

.. code-block:: python

   from lhotse import CutSet
   from lhotse.index_pack import (
       IndexPackCollectionSpec,
       write_index_pack,
   )
   from lhotse.packed_lazy import LazyPackedManifestIterator

   paths = (
       "/data/cuts.000000.jsonl",
       "/data/cuts.000001.jsonl",
   )
   # Each path must already have a corresponding .idx sidecar.
   spec = IndexPackCollectionSpec(
       role="cuts",
       kind="jsonl",
       source_spec="/data/cuts.{000000..000001}.jsonl",
       paths=paths,
   )
   write_index_pack("/data/cuts.idxpack", [spec])

   source = LazyPackedManifestIterator("/data/cuts.idxpack", spec.key)
   cuts = CutSet(source)
   print(len(cuts), cuts[0].id)

``role``, ``kind``, and ``source_spec`` define the stable collection key; their
meaning is application-defined. ``paths`` is the exact expanded shard order
used at runtime. Repeated physical sources are stored once inside the pack, so
several logical collections may refer to them without duplicating offset
payloads.

Index packs may also contain sharded, record-aligned ``uint32`` metadata. Use
:class:`lhotse.index_pack.IndexPackArraySpec` with raw little-endian build
files, then read values through ``collection.value()`` or
``collection.value_in_shard()``. The build-file paths are not persisted:

.. code-block:: python

   from lhotse.index_pack import IndexPack, IndexPackArraySpec

   route = IndexPackArraySpec(
       role="manifest-to-payload",
       kind="member-ordinal",
       source_spec={"manifest": "cuts.*.jsonl", "payload": "audio.*.tar"},
       shard_paths=("route.000000.u32", "route.000001.u32"),
   )
   write_index_pack("/data/cuts.idxpack", [spec, route])
   with IndexPack("/data/cuts.idxpack") as pack:
       member_ordinal = pack.collection(route.key).value_in_shard(0, 10)

Packs containing only conventional offsets or path catalogs retain the
version-2 format. Adding a fixed array selects version 3; adding gzip JSONL
selects version 4. Current readers accept all three versions; older readers
reject newer versions explicitly.

``write_index_pack()`` normally reads the sidecar returned by
:func:`lhotse.indexing.index_file_path` and requires its final sentinel to
match the local source size, or the uncompressed stream size for gzip JSONL.
Gzip sources require a corresponding ``.gzidx`` sidecar. Sources may be local
files or AIStore/S3 objects.
The builder independently obtains the uncompressed EOF before validating the
``.idx`` sentinel, including gzip files containing concatenated members.
Builders that have independently validated a
repair may override either value for selected sources:

.. code-block:: python

   write_index_pack(
       "/data/cuts.idxpack",
       [spec],
       source_size_overrides={source_path: validated_size},
       index_path_overrides={source_path: repaired_sidecar},
   )

Both mappings are keyed by the exact source path stored in the collection.
For gzip JSONL, an index-path override also locates its ``.gzidx`` companion;
source-size overrides are unavailable because the offset space is uncompressed.
They affect only the new pack and do not modify source files or sidecars. A
source-size override replaces the copied sidecar sentinel and bypasses the
normal stale-mtime rejection for that source, so the caller must verify that
any additional bytes are safe to include, such as trailing archive padding
rather than another record.

Use one pack per independently configured dataset rather than one global pack
for an entire training mixture. This keeps rebuilds, validation, and deployment
scoped to the dataset whose source declaration changed. For direct catalog and
byte-range lookup, use :class:`lhotse.index_pack.IndexPack`; for sharded JSONL
manifest iteration with deterministic shuffle and checkpoint support, use
:class:`lhotse.packed_lazy.LazyPackedManifestIterator`.

Reading indexed data
--------------------

Use ``indexed=True`` when reading plain manifests:

.. code-block:: python

   from lhotse import CutSet

   cuts = CutSet.from_file("cuts.jsonl", indexed=True)

For Shar:

.. code-block:: python

   cuts = CutSet.from_shar(in_dir="data/", indexed=True)

``CutSet.from_shar(..., indexed=None)`` will auto-detect indexed mode when all
requested field shards are indexable and have matching indexes available.
JSONL shards may be gzip-compressed; tar shards must be uncompressed.
Streaming options such as shard splitting, randomized seeds, ``cut_map_fns``,
and ``slice_length`` preserve streaming mode during automatic selection.

Indexed Shar supports binary fields added separately with
``SharWriter(include_cuts=False)``. Lazy reading recovers their metadata from
the tar while deferring binary payload reads. Extended tar headers preserve
long and Unicode cut IDs.

Packing Shar sidecars into an ``.idxpack``
------------------------------------------

An indexed Shar reader opens one ``.idx`` sidecar per shard and per field, which
is slow for directories with thousands of shards. Combine the sidecars of one or
more Shar directories into a single index pack (the pack format is described in the
section on packing many sidecars above):

.. code-block:: bash

   lhotse index shar /data/shar_a/          # sidecars must exist
   lhotse index shar-pack shar.idxpack /data/shar_a /data/shar_b

or from Python:

.. code-block:: python

   from lhotse.shar import write_shar_index_pack

   write_shar_index_pack("shar.idxpack", ["/data/shar_a", "/data/shar_b"])

Then pass the pack to the reader; no ``.idx`` file is opened or created:

.. code-block:: python

   from lhotse import CutSet

   cuts = CutSet.from_shar(in_dir="/data/shar_a", index_pack="shar.idxpack")

   # equivalently, with the iterator itself
   from lhotse.shar import LazyIndexedSharIterator

   it = LazyIndexedSharIterator(
       in_dir="/data/shar_a", index_pack="shar.idxpack", index_pack_max_open_files=32
   )

The reader behaves exactly like the sidecar-based one: it yields the same cuts in
the same order, supports ``shuffle``, worker partitioning, ``lazy`` pointers and
random access, and a ``state_dict()`` taken from one can be restored into the
other. ``index_pack`` is mutually exclusive with ``index_path`` and
``indexes_root``. ``index_pack_max_open_files`` bounds the number of shard files
held open (shared by all readers of one pack in a process).

**Sources and their identity.** One pack may hold several Shar *sources*, each read
by its own reader (for example one per directory of a multiplexed dataset). A
source is either a Shar directory or a per-field mapping
``{"cuts": [...], "recording": [...], ...}`` as accepted by the ``fields``
argument of the reader (a mapping with only ``"cuts"`` reads metadata without
touching any tar). A reader finds its source in the pack through the arguments it
is given:

* a local directory or object-store location is identified by its path or URL.
  Use the same spelling when writing and reading (a trailing slash does not matter);
* a mapping is identified by its field names and its ordered shard paths.

A pack written from a directory is therefore not found when the same files are
requested as a mapping; list both as sources if both are needed. Files shared by
several sources are stored once.

Shards and sidecars may be local files or AIStore/S3 objects. Remote reads use
AIStore byte-range requests. Keep the pack on local disk for memory mapping::

    write_shar_index_pack("shar.idxpack", "ais://bucket/dataset")
    cuts = CutSet.from_shar(in_dir="ais://bucket/dataset", index_pack="shar.idxpack")

Lhotse checks that each field has the same number of shards and records as the
cuts, and that any bytes after the last indexed tar sample are zero padding.
For local shards and sidecars, it also compares modification times. Gzip JSONL
uses the ``.gzidx`` seek index; tar shards must be uncompressed.
The pack file is ignored when listing a Shar directory.

How iterator composition works
------------------------------

Lhotse builds a lazy iterator graph underneath ``CutSet``. The concrete nodes
in that graph are subclasses of :class:`lhotse.lazy.IteratorNode`.

Examples:

* ``CutSet.from_file(..., indexed=True)`` creates a
  :class:`lhotse.lazy.LazyIndexedManifestIterator`
* ``cuts.filter(...)`` wraps the current iterator with
  :class:`lhotse.lazy.LazyFilter`
* ``cuts.map(...)`` wraps it with :class:`lhotse.lazy.LazyMapper`
* ``CutSet.mux(a, b)`` creates :class:`lhotse.lazy.LazyIteratorMultiplexer`
* ``cuts.mix(...)`` creates :class:`lhotse.cut.set.LazyCutMixer`

``CutSet`` itself is just a manifest wrapper. Graph-building code should work on
the underlying iterator stored in ``CutSet.data``. The helper
``resolve_iterator_source()`` does exactly that.

Three important capabilities
----------------------------

Every ``IteratorNode`` exposes three related but distinct properties:

* ``is_checkpointable``: the node can save and restore its internal iteration
  state.
* ``is_indexed``: the node is backed by indexed data.
* ``has_constant_time_access``: the node can reconstruct a specific output item
  directly through ``__getitem__``.

``has_constant_time_access`` is the crucial property for exact O(1) restore.
It does **not** mean the node has a dense integer index. It only means the node
can take a restore token and rebuild the matching output item directly.

For example:

* a plain indexed manifest may use integer tokens such as ``17``
* a multiplexer may use ``(source_idx, child_token)``
* a repeater may use ``(repeat_idx, child_token)``
* an indexed Shar iterator may use ``(global_idx, shar_epoch)``

Property summary for built-in iterators
---------------------------------------

The following table summarizes the three properties for the iterator nodes
shipped with Lhotse. ``checkpointable`` means ``state_dict`` /
``load_state_dict`` work; ``indexed`` means the node is backed by
random-access data; ``O(1)`` means ``__getitem__`` reconstructs the exact
item directly from a graph token without replay.

"delegates" means the property is a Python ``@property`` that returns the
value of the same property on the wrapped source — so the answer depends on
what you compose the transform with. To check at runtime, use
``getattr(node, "is_indexed", False)`` etc., or the helper
``supports_graph_restore(node)`` for a combined check.

================================  ================  ===========  ===========
Iterator                          Checkpointable    Indexed      O(1)
================================  ================  ===========  ===========
``LazyJsonlIterator``             no                no           no
``LazyManifestIterator``          yes               no           no
``LazyIndexedManifestIterator``   yes               delegates    delegates
``LazySharIterator``              yes               no           no
``LazyIndexedSharIterator``       yes               delegates    delegates
``LazyIteratorChain``             yes               delegates    delegates
``LazyIteratorMultiplexer``       yes               delegates    delegates
``LazyMapper``                    yes               delegates    delegates
``LazyFilter``                    yes               delegates    delegates
``LazyShuffler``                  delegates         delegates    delegates
``LazyFlattener``                 delegates         delegates    delegates
``LazyCutMixer``                  delegates         delegates    delegates
``LazyRepeater``                  yes               delegates    delegates
================================  ================  ===========  ===========

The leaf manifest iterators (``LazyJsonlIterator``, ``LazyManifestIterator``,
``LazySharIterator``) are streaming-only. To get indexed / O(1) behavior,
construct them via ``CutSet.from_file(..., indexed=True)`` /
``CutSet.from_shar(..., indexed=True)``, which build
``LazyIndexedManifestIterator`` / ``LazyIndexedSharIterator`` instead.

Checkpointing: graph tokens
---------------------------

Indexed restore uses ``_graph_origin`` tokens attached to yielded items:

1. the sampler saves a token for every buffered item
2. on restore it calls ``source[token]``
3. each iterator node consumes its part of the token and delegates the rest to
   its child
4. the graph reconstructs the same output item without replay

Why this enables O(1) restore
-----------------------------

Replay-based restore would start from the beginning and skip already-consumed
data, which is expensive for large blends. Lhotse 2.0 removed it entirely.

Graph-token restore avoids replay:

* the sampler restores its own RNG and buffer state
* buffered items are rebuilt from their saved tokens
* iterator nodes restore their internal cursor/RNG state
* iteration continues from the next batch

Lhotse treats this as a strict contract:

* saving or loading the state of a sampler whose inputs are not all
  O(1)-restorable is a hard error
* missing indexed checkpoint state is a hard error
* missing ``_graph_origin`` on graph-restorable buffered items is a hard error

Worker-process restore
----------------------

With ``torchdata.stateful_dataloader.StatefulDataLoader``, each worker process
stores its own iterator graph state. Indexed restore works in workers for the
same reason it works in the main process: workers also rebuild buffered items
from graph tokens rather than replaying from the start.

Implementing a new IteratorNode
-------------------------------

Start with this checklist.

1. Derive from :class:`lhotse.lazy.IteratorNode`.
2. Store children in ``self.source`` or ``self.sources``.
3. Call ``resolve_iterator_source()`` in ``__init__`` so ``CutSet`` wrappers do
   not leak into the graph.
4. Set ``is_checkpointable`` correctly.
5. Delegate child checkpoint state from ``state_dict()`` / ``load_state_dict()``
   when the child is checkpointable.
6. If the node supports exact reconstruction, implement ``__getitem__`` and
   ``has_constant_time_access``.
7. Propagate graph tokens through iteration and reconstruction.
8. If the node has mutable iteration state, include that state in
   ``state_dict()`` and ``load_state_dict()``.

Checkpointable does not imply O(1)
----------------------------------

``is_checkpointable`` and ``has_constant_time_access`` are different contracts.

Examples of checkpointable but non-O(1) nodes in the codebase:

* ``LazyManifestIterator``
* ``LazySharIterator``

Set ``is_checkpointable = True`` when the node can resume exactly, even if that
resume path is sequential rather than random-access. Set
``has_constant_time_access = True`` only when ``__getitem__`` can rebuild a
specific output item directly from a token.

Minimal stateless transform node
--------------------------------

This is the simplest useful pattern for a transform that preserves exact O(1)
restore when its source supports it. The important detail is that a
checkpointable parent must delegate child state explicitly; checkpoint graph
traversal does not recurse into checkpointable children of a checkpointable
parent.

.. code-block:: python

   from lhotse.lazy import (
       IteratorNode,
       attach_graph_origin,
       get_graph_origin,
       maybe_attach_graph_origin,
       normalize_graph_token,
       resolve_iterator_source,
       supports_graph_restore,
   )


   class MyTransform(IteratorNode):
       is_checkpointable = True

       def __init__(self, source):
           self.source = resolve_iterator_source(source)

       @property
       def is_indexed(self):
           return getattr(self.source, "is_indexed", False)

       @property
       def has_constant_time_access(self):
           return supports_graph_restore(self.source)

       def __getitem__(self, token):
           token = normalize_graph_token(token)
           item = self.source[token]
           item = transform(item)
           return attach_graph_origin(item, token)

       def __iter__(self):
           for item in self.source:
               yield maybe_attach_graph_origin(transform(item), get_graph_origin(item))

       def state_dict(self):
           state = {}
           if getattr(self.source, "is_checkpointable", False):
               state["source"] = self.source.state_dict()
           return state

       def load_state_dict(self, state):
           if "source" in state:
               self.source.load_state_dict(state["source"])

Stateful node with RNG or cursor state
--------------------------------------

If the node has its own position, RNG state, or per-epoch behavior, that state
must be part of the checkpoint. Typical examples are:

* multiplexer choice RNG
* iterator position within a shard
* current repeat epoch
* per-iteration seed used to derive deterministic item-level randomness

State restoration must satisfy this rule:

    after ``load_state_dict()``, the node must yield the same remaining outputs
    as an uninterrupted run

When a node also supports exact reconstruction, its token must contain all
information needed to rebuild the exact output. Indexed Shar is a good example:
the token includes both the global item index and the Shar epoch metadata that
was attached when the item was first produced.

When a node should not support exact restore
--------------------------------------------

Some iterator shapes are intentionally not checkpointable or not exact:

* infinite approximate multiplexers
* transforms whose output cannot be reconstructed exactly and whose in-flight
  state cannot be serialized compactly

For these nodes:

* keep ``is_checkpointable = False`` only when exact resumption of any kind is
  not implementable
* do not claim ``has_constant_time_access = True``
* prefer an explicit exception over an implicit fallback

Nodes such as ``LazyShuffler`` and ``LazyFlattener`` can still be exact for
indexed outer sources by saving compact local state:

* ``LazyShuffler`` saves its shuffle buffer and RNG state
* ``LazyFlattener`` saves the outer token and the local offset inside the
  current inner collection

Transforms that change cardinality
**********************************

Transforms whose output cardinality depends on the input data — i.e. one
input row produces a variable number of output rows — *can* still preserve
indexedness and O(1) restore, but only when they implement the composite-
token contract.

``LazyFlattener`` is the canonical example. Each input row contains a
collection that may have anywhere between 0 and N items, and the flattener
emits ``(outer_token, inner_token)`` pairs as graph tokens. Its
``__getitem__((outer_token, inner_token))`` rebuilds the right inner item
by indexing into the outer source first and then into the materialized
collection. So a ``LazyFlattener`` over an indexed source remains indexed,
checkpointable, and O(1) — there is no replay degradation.

The pitfall is with **custom** cardinality-changing transforms that don't
implement that contract. If your transform yields more than one item per
input row but does not expose ``__getitem__`` taking a composite token (and
does not propagate graph origins on yielded items), the resulting iterator
can no longer reconstruct a specific output item from a saved token. In an
indexed pipeline this surfaces as a hard error from Lhotse's strict
graph-token contract above.

Two safe patterns for custom cardinality-changing transforms:

* **Materialize offline.** Run the transform once and write the expanded
  manifest. Downstream iterators then see one row per output item and the
  whole graph stays indexed end-to-end. This is the simplest option when
  the expansion is deterministic and the storage cost is acceptable.
* **Implement composite tokens** following the ``LazyFlattener`` pattern:
  emit ``(outer_token, inner_token)`` graph origins from ``__iter__``,
  implement ``__getitem__`` to dispatch on them, and delegate
  ``is_indexed`` / ``has_constant_time_access`` to the source.

Runtime metadata rules
----------------------

Checkpoint metadata such as ``_graph_origin`` is runtime-only. Do not attach it
through normal custom fields on cuts, because that would serialize it into
manifests.

Use ``attach_graph_origin(...)``. This helper bypasses cut serialization hooks
and keeps checkpoint metadata process-local.

Testing new IteratorNodes
-------------------------

A new node should have tests for:

* uninterrupted iteration vs checkpoint/restore equality
* main-process restore
* worker-process restore when supported
* graph-token propagation if it wraps another indexed node
* failure behavior when reconstruction is impossible
* strict errors when the node claims graph restore support but emitted items are
  missing ``_graph_origin``

The checkpoint matrix in ``test/test_iterator_node_e2e_checkpoint.py`` is the
main coverage gate for production ``IteratorNode`` subclasses.

Seeking inside audio objects
----------------------------

An indexed manifest locates a cut. To fetch a short interval from a long,
independently addressable recording, use a ``seekable`` audio source. Supply
the native rate, sample count per channel and channel IDs from your inventory.

.. code-block:: python

    from lhotse import AudioSource, Recording

    source = AudioSource("seekable", [0, 1], "s3://bucket/recording.flac")
    recording = Recording("session", [source], 48000, 2880000, 60.0)
    crop = recording.to_cut().truncate(offset=29.5, duration=1)
    stereo = crop.load_audio()
    resampled = crop.resample(16000).load_audio()

Local files and S3 mirrors use the native decoder's file access. Remote
sources use the active I/O backend. For direct S3 install ``smart_open[s3]``
with support for ``range_chunk_size`` and select ``SmartOpenIOBackend``.
AIStore uses ``AISRangeReader``. Require immutable objects with range support.
The usual single-process ``AudioSamples`` collation context reuses up to 128
encoded 128 KiB pages across cuts in a batch. Small or poorly indexed
objects may still require all pages.

PCM WAV and FLAC use SoundFile. For Ogg Opus and M4A AAC install ``av``.
The timestamped decoder expects a single planar float audio stream and
seeks with one second of warm-up. Lossy codecs may return different samples
after seeking. Check the target corpus against sequential decoding.
A single lazy resample transform adds context on the native recording
clock and trims to the requested output samples. For an explicit mono
view of a stereo source use ``channels=[0], downmix_channels=2``.
Averaging occurs on decode, before track composition. Existing ``file``
and ``url`` sources keep their original behavior.
