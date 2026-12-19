# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""Tiling, querying and parallel execution shared by the products."""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pdal

from alsdb.utils.retry import retry_transient
from alsdb.utils.schema import LAS_ATTRIBUTES

if TYPE_CHECKING:
    from alsdb.providers.tiledb_provider import TileDBProvider

logger = logging.getLogger(__name__)

# Canonical PDAL dtype mapping shared by chm.py and biomass.py
PDAL_DTYPES: dict[str, type] = {
    "X": np.float64,
    "Y": np.float64,
    **LAS_ATTRIBUTES,
}


_QUERIES_SINCE_FULL_COLLECTION = [0]


def release_query_buffers() -> None:
    """Free the result buffers of finished TileDB queries now.

    Every TileDB-Py read leaves a few objects in a reference cycle that keep
    its result buffers alive until Python's cyclic collector runs, which can
    take hundreds of queries: reading 300 plots of the Barcelona array that
    way held 7.7 GB. They are young, so collecting generation 0 after the
    results are copied frees them for about 1 ms per query. With threads, a
    collection while other reads are running promotes their cycles to older
    generations, so every 16th call collects all generations (4 threads: 3.3
    GB after 150 plots with generation 0 alone).
    """
    import gc

    count = _QUERIES_SINCE_FULL_COLLECTION
    count[0] += 1
    if count[0] >= 16:
        count[0] = 0
        gc.collect()
    else:
        gc.collect(0)


def query_to_array(
    provider: TileDBProvider,
    bbox: tuple[float, float, float, float] | None,
    year: int | None = None,
    attributes: tuple[str, ...] | None = None,
) -> np.ndarray:
    """
    Query the TileDB array and return a PDAL-compatible numpy structured array.

    Parameters
    ----------
    provider:
        TileDB provider (ALSProvider or ALSDatabase).
    bbox:
        Optional spatial filter ``(min_x, min_y, max_x, max_y)``.
        Reads the full array if ``None``.
    year:
        Optional survey year filter.  ``None`` returns all years.

    Returns
    -------
    np.ndarray
        Structured numpy array with X, Y and the selected LAS attribute fields.
        ``attributes=None`` preserves the default of reading all attributes.
    """
    # Retried as a whole: an S3 error mid-query also drops a kept reader
    # (alsdb.utils.retry; the open inside is not retried separately).
    return retry_transient(_query_to_array, provider, bbox, year, attributes, what="tile query")


def _query_to_array(provider, bbox, year, attributes):
    with provider.open("r") as arr:
        attrs = list(LAS_ATTRIBUTES if attributes is None else dict.fromkeys(attributes))
        unknown = set(attrs) - LAS_ATTRIBUTES.keys()
        if unknown:
            raise ValueError(f"Unknown LAS attributes: {sorted(unknown)}")
        # Ask only for the fields the array stores; the others read as zeros below.
        stored = {arr.schema.attr(i).name for i in range(arr.schema.nattr)}
        query_attrs = [a for a in attrs if a in stored]
        yr_dim = arr.schema.domain.dim("Year")
        y0 = year if year is not None else int(yr_dim.domain[0])
        y1 = (year + 1) if year is not None else int(yr_dim.domain[1]) + 1
        if bbox is not None:
            # Floats: tiledb-py reads a float slice as closed [min, max] but an
            # integer one as half-open, so (0, 0, 600, 600) lost the points of
            # the last metre in X and Y (0.36% of a 600 m tile).
            min_x, min_y, max_x, max_y = (float(v) for v in bbox)
            data = arr.query(attrs=query_attrs)[min_x:max_x, min_y:max_y, y0:y1]
        else:
            data = arr.query(attrs=query_attrs)[:, :, y0:y1]

    n = len(data["X"])
    logger.debug("Queried %d points from TileDB", n)

    fields = ["X", "Y", *attrs]
    dtype = [(name, PDAL_DTYPES[name]) for name in fields]
    out = np.empty(n, dtype=dtype)
    for name in fields:
        if name in data:
            out[name] = data[name]  # assignment casts to the field type; no astype copy
        else:
            out[name] = 0  # attribute absent from the array: zeros
    del data
    release_query_buffers()
    return out


def array_crs(provider) -> str:
    """
    Return the CRS string stored in the TileDB array metadata.

    Returns an empty string if no CRS has been written (e.g. the array was
    created without one).
    """
    with provider.open("r") as arr:
        return arr.meta.get("crs", "")


def array_data_bbox(provider) -> tuple[float, float, float, float]:
    """
    Return the bounding box of **actually stored** data via ``nonempty_domain``.

    This is the real extent of the points in the array, not the declared
    schema domain.  Use it as the default extent for processing so tiles are
    only generated where data exists.

    Returns
    -------
    tuple[float, float, float, float]
        ``(min_x, min_y, max_x, max_y)``

    Raises
    ------
    RuntimeError
        If the array is empty (no points ingested yet).
    """
    with provider.open("r") as arr:
        ned = arr.nonempty_domain()
    if ned is None:
        raise RuntimeError("TileDB array is empty — no points have been ingested yet.")
    # nonempty_domain() returns a tuple of (min, max) pairs in dimension order:
    # ned[0] = (min_x, max_x), ned[1] = (min_y, max_y), ned[2] = (min_year, max_year)
    return (
        float(ned[0][0]),
        float(ned[1][0]),
        float(ned[0][1]),
        float(ned[1][1]),
    )


def year_tiles(manifest, grid, tile_size, year) -> list[int] | None:
    """Return the indices (:meth:`GridSpec.tiles` order) of the tiles holding points of *year*.

    From the file extents of an alsdb array's ingestion *manifest*
    (:meth:`ALSDatabase.load_manifest`), so the many empty tiles of a large
    grid are never queried. None without a manifest (or without entries for
    *year*): then every tile of the grid counts. Upper edges are exclusive:
    a file ending on a tile boundary does not claim the next tile.
    """
    if not manifest:
        return None
    boxes = np.asarray(
        [
            e["bbox"]
            for e in manifest.values()
            if e.get("status") == "ok"
            and e.get("year") == int(year)
            and e.get("n_points", 1) > 0
            and e.get("bbox")
        ],
        dtype=float,
    ).reshape(-1, 4)
    if not len(boxes):
        return None
    rows, cols = grid.tile_layout(tile_size)
    c0 = np.maximum(0, np.floor((boxes[:, 0] - grid.x0) / tile_size)).astype(int)
    c1 = np.minimum(cols - 1, np.ceil((boxes[:, 2] - grid.x0) / tile_size).astype(int) - 1)
    r0 = np.maximum(0, np.floor((grid.y1 - boxes[:, 3]) / tile_size)).astype(int)
    r1 = np.minimum(rows - 1, np.ceil((grid.y1 - boxes[:, 1]) / tile_size).astype(int) - 1)
    tiles = set()
    for a, b, c, d in zip(r0, np.maximum(r0, r1), c0, np.maximum(c0, c1), strict=True):
        if a < rows and c < cols:
            tiles.update(r * cols + k for r in range(a, b + 1) for k in range(c, d + 1))
    return sorted(tiles)


def split_part(tiles, cols, part, block=20) -> list[int]:
    """Return the tiles of *part* ``(i, n)``: the i-th of n near-equal shares of *tiles*.

    Tiles are ordered by blocks of ``block`` x ``block`` tiles (10 km at
    500 m), so each share is a compact area and its jobs read few files
    twice. The same tiles, *cols* and *n* always give the same shares.
    """
    i, n = (int(v) for v in part)
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"part must be (i, n) with 0 <= i < n, not {part!r}")
    order = sorted(tiles, key=lambda t: ((t // cols) // block, (t % cols) // block, t))
    return order[i * len(order) // n : (i + 1) * len(order) // n]


def _require_year(year) -> None:
    """Raise a clear ValueError when *year* is None in a processing function."""
    if year is None:
        raise ValueError(
            "year must be an integer survey year (e.g. year=2021), not None. "
            "Call provider.available_years() to see what years are stored."
        )


def check_year_exists(year: int, provider) -> bool:
    """
    Return ``True`` if *year* falls within the ingested year range.

    Logs a warning and returns ``False`` when the year is outside the stored
    range, so callers can bail out early.
    """
    with provider.open("r") as arr:
        ned = arr.nonempty_domain()
    if ned is None:
        logger.warning("TileDB array is empty — nothing to process.")
        return False
    # ned[2] = (min_year, max_year) for the Year dimension
    y_min, y_max = int(ned[2][0]), int(ned[2][1])
    if year < y_min or year > y_max:
        logger.warning(
            "Requested year %d is outside the stored year range [%d, %d] "
            "— nothing will be computed.",
            year,
            y_min,
            y_max,
        )
        return False
    return True


def check_bbox_overlap(
    requested: tuple[float, float, float, float],
    provider,
) -> bool:
    """Return True if *requested* overlaps the stored data extent.

    Logs a warning and returns False otherwise.

    Parameters
    ----------
    requested:
        ``(min_x, min_y, max_x, max_y)``.
    provider:
        TileDB provider.
    """
    try:
        data_bbox = array_data_bbox(provider)
    except RuntimeError:
        logger.warning("TileDB array is empty — nothing to process.")
        return False

    rx0, ry0, rx1, ry1 = requested
    dx0, dy0, dx1, dy1 = data_bbox

    if rx1 <= dx0 or rx0 >= dx1 or ry1 <= dy0 or ry0 >= dy1:
        logger.warning(
            "Requested bbox (%.0f, %.0f, %.0f, %.0f) does not overlap "
            "the stored data extent (%.0f, %.0f, %.0f, %.0f) — "
            "nothing will be computed.",
            rx0,
            ry0,
            rx1,
            ry1,
            dx0,
            dy0,
            dx1,
            dy1,
        )
        return False

    return True


def _filter_ground_outliers(arr: np.ndarray) -> np.ndarray:
    """Reclassify low ground outliers as class 7 with PDAL ``filters.elm``.

    Only ground (class 2) is checked: ELM (10 m cells, 1 m threshold) flags the
    lowest returns of a cell lying at least 1 m below the next ones, such as
    multipath returns. High ground points are trusted to the classification,
    as in lidR and LAStools. Returns a reclassified copy (order preserved), or
    *arr* unchanged when nothing is flagged or PDAL fails.
    """
    gnd_mask = arr["Classification"] == 2
    n_gnd = int(gnd_mask.sum())
    if n_gnd < 4:
        return arr

    # ELM reads coordinates and writes classes: the other fields stay behind.
    gnd_arr = np.empty(
        n_gnd, dtype=[(name, arr.dtype[name]) for name in ("X", "Y", "Z", "Classification")]
    )
    for name in gnd_arr.dtype.names:
        gnd_arr[name] = arr[name][gnd_mask]
    stages = [{"type": "filters.elm"}]

    try:
        p = pdal.Pipeline(json.dumps(stages), arrays=[gnd_arr])
        p.execute()
        filtered_gnd = p.arrays[0] if p.arrays else gnd_arr
    except RuntimeError as exc:
        logger.debug(
            "_filter_ground_outliers: PDAL pipeline failed (%s) — skipping outlier removal", exc
        )
        return arr

    # Points reclassified away from Class 2 (→ Class 7 noise) are outliers.
    # PDAL preserves point order for in-place filters, so index correspondence holds.
    outlier_in_gnd = filtered_gnd["Classification"] != 2
    n_out = int(outlier_in_gnd.sum())

    if n_out == 0:
        return arr

    out = arr.copy()
    gnd_indices = np.where(gnd_mask)[0]
    out["Classification"][gnd_indices[outlier_in_gnd]] = 7  # noise, never canopy
    logger.debug(
        "_filter_ground_outliers: reclassified %d/%d low ground outliers (ELM)",
        n_out,
        n_gnd,
    )
    return out


# Peak memory of one tile (DTM + DSM + spike-free CHM, one process), measured
# on 3rd-coverage PNOA tiles (2026-12-19): 1.3 GB at 1.2 M points, 1.6-1.7 GB
# at 3 M, 2.3 GB at 12.6 M (Cataluña, 50 points/m2): about 1.5 GB plus 65 B
# per point; 100 B leaves a margin. A worker process also holds its own open
# of the array: ~12 KB per fragment (0.7 GB for 55,000 fragments, 3.4 GB for
# 372,000). 20 workers on the densest H31 tiles (~18 M points with buffer)
# then need ~80 GB, and ran out of 64 GB.
TILE_BASE_BYTES = 1.5e9
TILE_BYTES_PER_POINT = 100
OPEN_BYTES_PER_FRAGMENT = 12e3


def tile_points(manifest, tile_boxes, year) -> np.ndarray:
    """Estimated points in each of *tile_boxes* (query bboxes), from a manifest's file extents.

    Each file's points are taken as spread evenly over its extent; files
    that overlap (border tiles delivered twice) both count, as both are stored.
    """
    files = [
        (e["bbox"], e["n_points"])
        for e in (manifest or {}).values()
        if e.get("status") == "ok"
        and e.get("year") == int(year)
        and e.get("n_points")
        and e.get("bbox")
    ]
    out = np.zeros(len(tile_boxes))
    if not files:
        return out
    boxes = np.asarray([b for b, _ in files], dtype=float)
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1.0)
    density = np.asarray([n for _, n in files], dtype=float) / area
    tiles = np.asarray(tile_boxes, dtype=float).reshape(-1, 4)
    if len(tiles):  # only the files near these tiles (a zone holds ~10^5)
        near = ((boxes[:, 2] >= tiles[:, 0].min()) & (boxes[:, 0] <= tiles[:, 2].max())
                & (boxes[:, 3] >= tiles[:, 1].min()) & (boxes[:, 1] <= tiles[:, 3].max()))  # fmt: skip
        boxes, density = boxes[near], density[near]
    for k, (x0, y0, x1, y1) in enumerate(tile_boxes):
        w = np.clip(np.minimum(boxes[:, 2], x1) - np.maximum(boxes[:, 0], x0), 0, None)
        h = np.clip(np.minimum(boxes[:, 3], y1) - np.maximum(boxes[:, 1], y0), 0, None)
        out[k] = float((density * w * h).sum())
    return out


def memory_budget() -> float:
    """Bytes the tiles of this process may still use.

    The smallest of the node's available memory and, under a memory-limited
    cgroup (a Slurm job), the limit less this process's resident memory.
    """
    import os

    def read(path):
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return None

    meminfo = read("/proc/meminfo") or ""
    available = [int(line.split()[1]) * 1024 for line in meminfo.splitlines()
                 if line.startswith("MemAvailable:")]  # fmt: skip
    budget = float(available[0]) if available else float("inf")
    limits = []
    for line in (read("/proc/self/cgroup") or "").splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # cgroup v2: the job's limit sits on a parent of the task
            parts = path.strip("/").split("/") if path.strip("/") else []
            for i in range(len(parts), -1, -1):
                value = read("/sys/fs/cgroup/" + "/".join(parts[:i]) + "/memory.max")
                if value and value.isdigit():
                    limits.append(int(value))
        elif "memory" in controllers.split(","):  # cgroup v1
            value = read(f"/sys/fs/cgroup/memory{path}/memory.limit_in_bytes")
            if value and value.isdigit() and int(value) < 2**60:
                limits.append(int(value))
    if limits:
        statm = (read("/proc/self/statm") or "0 0").split()
        resident = int(statm[1]) * os.sysconf("SC_PAGE_SIZE")
        budget = min(budget, min(limits) - resident)
    return max(budget, 0.0)


def workers_for_memory(n_workers, points, fragments=0, processes=True, budget=None) -> int:
    """Return how many of *n_workers* fit in memory with tiles of up to *points* points.

    Each worker needs :data:`TILE_BASE_BYTES` plus :data:`TILE_BYTES_PER_POINT`
    per point and, as a process, its own array open (*fragments* times
    :data:`OPEN_BYTES_PER_FRAGMENT`); 90% of :func:`memory_budget` is used.
    """
    budget = memory_budget() if budget is None else budget
    need = TILE_BASE_BYTES + TILE_BYTES_PER_POINT * float(points)
    if processes:
        need += OPEN_BYTES_PER_FRAGMENT * fragments
    fit = max(1, int(0.9 * budget // need))
    if fit < n_workers:
        logger.info(
            "run_tiled: %d workers instead of %d: tiles of up to %.1f M points need "
            "~%.1f GB each, %.1f GB available",
            fit, n_workers, points / 1e6, need / 1e9, budget / 1e9,
        )  # fmt: skip
    return min(n_workers, fit)


_TILE_WORKER: dict = {}  # per-process state of run_tiled worker processes


def _available_cpus() -> int:
    """CPUs this process may use (its affinity, e.g. a Slurm allocation)."""
    import os

    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


def _init_tile_worker(worker_fn, provider, store, kwargs, threads):
    """Set up one tile worker process: its own TileDB context and store handle."""
    # Several processes share the machine: fewer TileDB threads and a small
    # tile cache each, instead of every process claiming all cores and 1 GiB.
    n = str(threads)
    provider = provider.with_config(**{
        "sm.num_reader_threads": n, "sm.num_tiledb_threads": n,
        "sm.compute_concurrency_level": n, "sm.io_concurrency_level": n,
        "sm.tile_cache_size": str(128 * 1024**2),
    })  # fmt: skip
    if hasattr(provider, "keep_reader_open"):
        # one open per worker, not per tile: an open re-reads every fragment's
        # metadata (35 MB for 80,000 fragments, ~40% of a tile's S3 traffic)
        provider.keep_reader_open()
    _TILE_WORKER.update(fn=worker_fn, provider=provider, store=store, kwargs=kwargs, done=0)


def _run_tile(item):
    """Process one tile in a worker process; return the data years it wrote."""
    w = _TILE_WORKER
    idx, (query_bbox, crop_bbox) = item
    w["fn"](w["provider"], query_bbox, crop_bbox, w["store"], idx, **w["kwargs"])
    w["done"] += 1
    if w["done"] % 20 == 0:
        gc.collect()  # reference cycles of PDAL/GDAL objects
    return w["store"].take_pending_years()


def _map_in_processes(items, n_workers, worker_args):
    """Yield ``_run_tile(item)`` from spawned worker processes as tiles finish.

    Workers start with ``spawn`` (a forked child would inherit TileDB's
    threads in whatever state they were). The tiles of a worker that dies
    (out of memory) are retried with half the workers
    (:class:`~alsdb.utils.parallel.RetryingProcessPool`).
    """
    from alsdb.utils.parallel import RetryingProcessPool

    with RetryingProcessPool(
        n_workers,
        initializer=_init_tile_worker,
        initargs_for=lambda n: (*worker_args, max(1, _available_cpus() // n)),
        describe=lambda item: f"tile {item[0]}",
    ) as pool:
        for _, future in pool.map_unordered(_run_tile, items):
            yield future.result()  # re-raise worker exceptions


def run_tiled(
    worker_fn: Callable,
    provider,
    tiles,
    store,
    n_workers: int,
    progress_every: int = 500,
    gc_every: int = 100,
    skip: set[int] | frozenset[int] = frozenset(),
    parallel: str = "threads",
    indices=None,
    **kwargs,
) -> None:
    """Run *worker_fn* over all *tiles*, sequentially, in threads or in processes.

    The worker signature is
    ``worker_fn(provider, query_bbox, crop_bbox, store, tile_index, **kwargs)``.
    Progress is logged every *progress_every* tiles, and ``gc.collect()`` runs
    every *gc_every* tiles to free reference cycles of PDAL/GDAL objects.
    Tiles in *skip* keep their index but are not processed. *indices* gives
    each tile's index in its full grid when *tiles* is a subset of it. Results are
    consumed as tiles finish, so one slow tile does not idle the others.

    ``parallel="processes"`` (with ``n_workers > 1``) runs the tiles in
    worker processes instead of threads. Most of a tile's work holds Python's
    global lock, so threads level off at two to three times one worker, while
    processes use one core each. It needs a module-level *worker_fn*,
    picklable *kwargs*, a store prepared with
    :meth:`~alsdb.storage.ALSZarrStore.prepare_tile_writes`, and, in scripts,
    an ``if __name__ == "__main__":`` guard (processes start with ``spawn``).
    Each process holds its own tile in memory. Arguments that cannot be
    pickled (e.g. a lambda model) fall back to threads, with a warning. If a
    worker process dies (out of memory), its tiles and the others in flight
    are retried with half the workers, down to one (callers size
    *n_workers* beforehand with :func:`workers_for_memory`).
    """
    if parallel not in ("threads", "processes"):
        raise ValueError("parallel must be 'threads' or 'processes'")
    total = len(tiles)
    index_of = (lambda i: i) if indices is None else indices.__getitem__
    completed = 0
    if skip:
        completed = sum(1 for i in range(total) if index_of(i) in skip)
        logger.info("run_tiled: resuming, %d/%d tiles already complete", completed, total)

    def _note_progress() -> None:
        nonlocal completed
        completed += 1
        if completed % progress_every == 0 or completed == total:
            logger.info("run_tiled: %d/%d tiles completed", completed, total)
        if completed % gc_every == 0:
            gc.collect()

    def process(item):
        idx, (query_bbox, crop_bbox) = item
        return worker_fn(provider, query_bbox, crop_bbox, store, idx, **kwargs)

    todo = ((index_of(i), tile) for i, tile in enumerate(tiles) if index_of(i) not in skip)
    if parallel == "processes" and n_workers > 1:
        import pickle

        try:
            pickle.dumps((worker_fn, kwargs))
        except Exception as exc:  # noqa: BLE001 - pickling failures vary (lambdas, closures)
            logger.warning(
                "run_tiled: worker arguments cannot be sent to processes (%s); using threads",
                type(exc).__name__,
            )
        else:
            written = set()
            try:
                for years in _map_in_processes(
                    todo, n_workers, (worker_fn, provider, store, kwargs)
                ):
                    written |= years
                    _note_progress()
            finally:
                store.record_data_years(written)
            return
    for _ in bounded_map_unordered(process, todo, n_workers):
        _note_progress()


def bounded_map_unordered(fn, items, n_workers=1):
    """Map *fn* over *items* in a thread pool, yielding results as each finishes.

    Keeps at most ``2 * n_workers`` items in flight and refills from whichever
    task completes first, so a slow item never blocks the rest of the pool.
    Use when result order doesn't matter.
    """
    from concurrent.futures import FIRST_COMPLETED, wait

    if n_workers < 1:
        raise ValueError("n_workers must be positive")
    if n_workers == 1:
        yield from map(fn, items)
        return
    items = iter(items)
    sentinel = object()
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        pending = set()
        for item in items:
            pending.add(executor.submit(fn, item))
            if len(pending) >= 2 * n_workers:
                break
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()  # re-raise worker exceptions
                item = next(items, sentinel)
                if item is not sentinel:
                    pending.add(executor.submit(fn, item))
                yield result


class PointGrid:
    """Points sorted into square cells of the search radius, for disc queries.

    A disc of that radius touches at most the 3 x 3 cells around its centre,
    each a contiguous run of the sorted points, so a query returns an index
    array without building per-point Python lists (as cKDTree's
    ``query_ball_point`` does: millions of ints for dense footprints).
    """

    def __init__(self, x, y, origin, cell):
        self.x, self.y, self.origin, self.cell = x, y, origin, cell
        cx = np.floor((x - origin[0]) / cell).astype(np.int64)
        cy = np.floor((y - origin[1]) / cell).astype(np.int64)
        self.nx, self.ny = int(cx.max()) + 1, int(cy.max()) + 1
        key = cy * self.nx + cx
        self.order = np.argsort(key, kind="stable")
        self.bounds = np.searchsorted(key[self.order], np.arange(self.nx * self.ny + 1))

    def disc(self, x0, y0, radius):
        """Return the indices of the points within *radius* of (x0, y0), ascending."""
        fx = int(np.floor((x0 - self.origin[0]) / self.cell))
        fy = int(np.floor((y0 - self.origin[1]) / self.cell))
        runs = []
        for gy in range(max(fy - 1, 0), min(fy + 2, self.ny)):
            lo, hi = max(fx - 1, 0), min(fx + 2, self.nx)
            if lo < hi:  # the cells of one row are consecutive in the sorted order
                runs.append(
                    self.order[self.bounds[gy * self.nx + lo] : self.bounds[gy * self.nx + hi]]
                )
        if not runs:
            return np.empty(0, np.int64)
        idx = np.concatenate(runs)
        inside = (self.x[idx] - x0) ** 2 + (self.y[idx] - y0) ** 2 <= radius**2
        return np.sort(idx[inside])
