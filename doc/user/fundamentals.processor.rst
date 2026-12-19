.. _fundamentals-processor:

################
Data Ingestion
################

:py:class:`alsdb.ALSDatabase` manages the entire ingestion workflow: reading LAZ files via PDAL, writing point data to the TileDB array, tracking ingestion status in a manifest, and consolidating fragments for query performance.

Overview of the ingestion workflow
------------------------------------

1. **Read the LAZ header**: year, CRS, bounding box, and tile name are extracted from the file using PDAL metadata and the ``PNOATileName`` / ``GenericTileName`` parser. A file whose CRS differs from the array's is refused, unless both give the same coordinates (e.g. EPSG:3042 and EPSG:25830, which differ only in axis order); a file without a CRS takes the array's. A file whose header bounds reach outside the array's X/Y domain is refused before any point is read.

2. **Check the manifest**: if the file has already been ingested (same filename, status ``"ok"``), it is skipped. Pass ``overwrite=True`` to force re-ingestion.

3. **Read the points**: ``ALSTile.iter_chunks()`` returns the points as structured NumPy arrays. Points outside the file's own header bounds (by more than 1 m) are corrupt records and are dropped before anything else sees them; their count is recorded (``dropped_outside_header``). If more than 0.1 % of the points lie outside, the header is what is wrong and the file fails instead. An optional classification filter can restrict ingestion to specific LAS class codes.

4. **Write to TileDB**: all points of a file are written at once, as one fragment, at a timestamp recorded in the manifest first (status ``"writing"``).

5. **Update the manifest**: on success the entry becomes ``"ok"`` with point count, CRS and the extent of the stored points; on failure ``"failed"`` with the error.

6. **Consolidate**: after every ``consolidate_every`` tiles ``ingest_many()`` consolidates the array metadata (commits, fragment metadata, manifest entries); the fragments are merged at the end only with ``optimize=True`` (off by default).

Example usage
-------------

**Single tile**

.. code-block:: python

    import alsdb
    from alsdb import ALSDatabase

    alsdb.setup_logging()

    db = ALSDatabase(storage_type="local", uri="my_array")
    db.ingest("path/to/tile.laz")

**Batch ingest (parallel, with consolidation)**

.. code-block:: python

    from pathlib import Path

    paths = sorted(Path("/data/als/").glob("*.laz"))

    db.ingest_many(
        paths,
        n_workers=8,            # parallel LAZ readers / TileDB writers
        consolidate_every=50,   # consolidate the array metadata every 50 tiles
    )

**Filter to specific LAS classes**

Pass a list of LAS class codes to ``ingest()`` or ``ingest_many()`` to restrict which points are stored. This reduces array size when only ground (2) and first vegetation returns (3–5) are needed:

.. code-block:: python

    db.ingest("tile.laz", classification_filter=[2, 3, 4, 5])

**Re-ingest from scratch**

.. code-block:: python

    db.ingest_many(paths, overwrite=True)

Inspecting the manifest
------------------------

The manifest records the ingestion status of every file. It is stored in the TileDB array metadata, one JSON entry per file, so recording a file costs the same however many are already ingested.

.. code-block:: python

    for entry in db.list_ingested():
        print(entry["filename"], entry["year"], entry["n_points"], entry["status"])

    # Check stored CRS
    print(db.stored_crs())   # e.g. "EPSG:25830"

Fragment compaction
-------------------

Every ingested tile creates a new TileDB *fragment*. ``ingest_many()``
consolidates the array **metadata** (commits, fragment metadata, manifest
entries) every ``consolidate_every`` tiles, which keeps opening the array fast.
Merging the fragments themselves is optional:

.. code-block:: python

    db.optimize()   # iterative compaction, bounded memory; returns the fragments left

On a local disk, reading 100 fragments was as fast as reading one, and
products are identical either way. Compaction may help with many thousands of
fragments or on object storage (untested); ``ingest_many(..., optimize=True)``
runs it after ingesting.

Large collections
-----------------

For many thousands of files, e.g. a national survey on a shared file system:

.. code-block:: python

    db.ingest_many(
        paths,
        n_workers=24,                # files at once, lowered to what fits in memory
        parallel="processes",        # threads level off at ~2x one worker
        stage_dir="/tmp/als_stage",  # copy each file locally first (network shares)
        consolidate_every=2000,
    )

- **Processes**: reading and preparing points holds Python's global lock, so threads level off (PNOA: 1 thread 2.6, 4 threads 4.5 M points/s); ``parallel="processes"`` scales with the cores.
- **Memory**: ingesting a file takes about 0.3 GB plus 45 times its LAZ size (measured: an 11 M-point PNOA file 2.5 GB, a 72 M-point file 14.7 GB, without classification). ``n_workers`` is lowered so that the largest file fits as many times as there are workers, within the memory available (the Slurm/cgroup limit included). A worker process killed for lack of memory anyway has its files retried with half the workers; a file that kills a worker running alone is recorded as failed and the others go on.
- **Staging**: with ``stage_dir`` each file is copied in one sequential read and read from the copy (PDAL reading a PNOA LAZ from NFS: ~3 MB/s; a copy: 22 MB/s).
- **Interruptions**: every file is recorded as it finishes, so after a crash or a killed job the same call goes on where it stopped. A file whose write was interrupted between its fragment and its manifest entry still says ``"writing"``; the next call deletes exactly that fragment (it was written at the recorded timestamp) and ingests the file again, so no file is stored twice, without reading the metadata of every fragment. Run one ingest per array at a time: the files of another running ingest are ``"writing"`` too.
- **Damaged files**: a LAZ whose end is missing or zero-filled can make the decoder loop forever; it is checked before any point is read and fails with ``CorruptLASError``.

Performance considerations
--------------------------

- Keep ``consolidate_every`` between 50 and a few thousand: each pass consolidates only metadata, so it is cheap, but too infrequent passes slow down opening the array.
- On S3, set ``multipart_part_size`` in the TileDB S3 config to at least 50 MB for efficient multipart uploads.
- The TileDB domain bounds are set once at array creation, and files outside them are refused. Choose domain bounds conservatively (see :ref:`fundamentals-setup`); integer X/Y (``xy_scale``) needs a domain that fits 32-bit integers at that step.
