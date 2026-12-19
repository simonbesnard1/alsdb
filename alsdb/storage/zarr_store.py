# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""
Zarr-backed storage for ALS gridded products.

Layout
------
Each :class:`ALSZarrStore` is a Zarr directory store with one group per
resolution:

    {root}/
    ├── .zattrs              → bbox, crs_wkt
    ├── 1m/
    │   ├── .zattrs          → resolution, x_origin, y_origin, nx, ny, crs_wkt
    │   ├── time             (T,)         int32   [survey years]
    │   ├── y                (ny,)        float64 [cell centres, north-up]
    │   ├── x                (nx,)        float64 [cell centres]
    │   ├── chm              (T, ny, nx)  float32
    │   ├── dtm              (T, ny, nx)  float32
    │   └── dsm              (T, ny, nx)  float32
    └── 10m/
        ├── ...              (same coordinates)
        ├── gap              (T, ny, nx)  float32
        ├── lai              (T, ny, nx)  float32
        ├── biomass          (T, ny, nx)  float32
        └── h50 … density    (T, ny, nx)  float32

The CRS is stored as a string in group attributes (``crs_wkt`` key) rather
than as a separate Zarr array, which avoids object-dtype compatibility issues
across Zarr versions.  :meth:`to_dataset` writes it via rioxarray so the
returned :class:`xarray.Dataset` is CRS-aware.

Runs and concurrent writes
--------------------------
Each product run (variable, resolution, year) has a record (status,
settings, input fingerprint) and one empty marker object per written tile,
under the root group ``_alsdb_tiles``::

    _alsdb_tiles/<res>/<variable>/<year>/run.json
    _alsdb_tiles/<res>/<variable>/<year>/<fingerprint[:16]>/<tile index>

Records and markers are independent objects, never read-modify-written, so
jobs on many nodes (``part=(i, n)`` of the surface products) and jobs of other
years can write side by side; markers sit under their run's settings, so a run
never counts another's tiles. Stores written before keep their records in the
array attribute ``processing_runs`` and their markers directly under the year;
both are still read.

Tiles are non-overlapping chunks, and Zarr writes each chunk as one object, so
concurrent tile writes are safe. The time axis and array shapes are set before
the tiles (:meth:`prepare_tile_writes`); within one store instance a
per-resolution lock serialises metadata updates.

Usage::

    from alsdb.storage import ALSZarrStore

    # Processing functions auto-initialize groups as needed:
    store = ALSZarrStore("output/spain.zarr")
    compute_chm(provider, store, resolution=1.0, year=2021)

    # Or create explicitly upfront:
    store = ALSZarrStore.create(
        "output/spain.zarr",
        bbox=(308000, 4688000, 780000, 4900000),
        crs_wkt="EPSG:25830",
        variables={
            "1m":  ["chm", "dtm", "dsm"],
            "10m": ["gap", "lai", "biomass",
                    "h50", "h75", "h95", "hmean", "cc", "density"],
        },
        tile_size=500.0,
    )

    # Read as xarray Dataset
    ds = store.to_dataset(resolution=1.0)
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path

import numpy as np

from alsdb.utils.retry import retrying

logger = logging.getLogger(__name__)

_COORD_ARRAYS = {"x", "y", "time"}

_S3_DEFAULT_RETRIES = 10
# Larger than botocore's default (10): threads beyond the pool size wait for
# a connection.
_S3_DEFAULT_MAX_POOL_CONNECTIONS = 100


def _apply_s3_client_defaults(storage_options: dict) -> dict:
    """Inject sensible defaults for a busy, multi-threaded S3 backend.

    Configures botocore adaptive retry mode (covers throttling and
    transient AWS/S3-compatible endpoint errors) and a connection pool large
    enough for realistic worker counts (see _S3_DEFAULT_MAX_POOL_CONNECTIONS).
    User-supplied values in *storage_options* are never overwritten. They
    go through s3fs's ``config_kwargs``; a ``config`` key in
    ``client_kwargs`` would collide with s3fs's own.
    """
    opts = storage_options.copy()
    config_kwargs = opts.setdefault("config_kwargs", {})
    config_kwargs.setdefault("retries", {"max_attempts": _S3_DEFAULT_RETRIES, "mode": "adaptive"})
    config_kwargs.setdefault("max_pool_connections", _S3_DEFAULT_MAX_POOL_CONNECTIONS)
    return opts


@retrying("open Zarr group")
def _open_group_retrying(path: str, mode: str, storage_options: dict | None = None):
    """Open a Zarr group, retrying on transient S3 failures."""
    import zarr

    if storage_options is not None:
        return zarr.open_group(path, mode=mode, storage_options=storage_options)
    return zarr.open_group(path, mode=mode)


def _res_str(resolution: float) -> str:
    """Format resolution as a group name, e.g. 1.0 → '1m', 0.5 → '0.5m'."""
    if resolution == int(resolution):
        return f"{int(resolution)}m"
    return f"{resolution}m"


def _fingerprint(configuration) -> str:
    """sha256 of *configuration* as canonical JSON: the identity of a run."""
    encoded = json.dumps(configuration, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _same_configuration(record, fingerprint):
    """Whether a stored run record has the configuration of *fingerprint*.

    Runs recorded before local array paths were made absolute may carry a
    relative ``source``: it counts as the same if it resolves (against the
    current directory) to the source of the new configuration.
    """
    import hashlib
    import json
    import os

    if record["fingerprint"] == fingerprint:
        return True
    configuration = record.get("configuration")
    source = configuration.get("source") if isinstance(configuration, dict) else None
    if not isinstance(source, str) or "://" in source or os.path.isabs(source):
        return False
    resolved = {**configuration, "source": os.path.abspath(source)}
    encoded = json.dumps(resolved, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest() == fingerprint


class ALSZarrStore:
    """
    Zarr-backed store for ALS gridded products.

    Parameters
    ----------
    path:
        Directory path for the Zarr store.  Local path or an ``s3://`` URI.
    mode:
        ``"a"`` (default) opens existing store or creates a new empty one.
        ``"r"`` opens read-only.
    storage_options:
        Keyword arguments forwarded to the fsspec/s3fs backend when *path*
        is an S3 URI.  Typical keys: ``key``, ``secret``, ``endpoint_url``,
        ``client_kwargs``.  Ignored for local paths.
    """

    def __init__(
        self,
        path: str | Path,
        mode: str = "a",
        storage_options: dict | None = None,
    ) -> None:
        self.path = path  # keep as-is so S3 URIs survive repr
        self._storage_options = storage_options or {}
        _path_str = str(path)
        if self._storage_options and _path_str.startswith("s3://"):
            s3_opts = _apply_s3_client_defaults(self._storage_options)
            self._root = _open_group_retrying(_path_str, mode, s3_opts)
        else:
            self._root = _open_group_retrying(_path_str, mode)
        # Per-resolution-group locks so different variables can be written
        # concurrently (e.g. CHM and DTM in parallel) without blocking each other.
        self._group_locks: dict[str, threading.Lock] = {}
        self._group_locks_create = threading.Lock()  # protects the dict itself
        # Caches for write_tile: on S3 every group or array open is a request.
        # Grid attributes never change; the rest is invalidated by begin_run.
        self._grid_attrs: dict[str, tuple[float, float, int, int]] = {}
        self._time_index: dict[tuple[str, int], int] = {}
        self._arrays: dict[tuple[str, str, int], object] = {}  # (res, var, t) -> sized handle
        self._years_recorded: set[tuple[str, str, int]] = set()
        self._var_locks: dict[tuple[str, str], threading.Lock] = {}
        self._tile_group_ready = False
        # In a worker process (see __setstate__) the store only writes chunks
        # and tile markers: metadata updates are noted here for the parent.
        self._in_worker = False
        self._pending_years: set[tuple[str, str, int]] = set()
        # Fingerprint of the run each (resolution, variable, year) writes, so
        # worker processes mark their tiles under the run they belong to.
        self._runs: dict[tuple[str, str, int], str] = {}

    # ------------------------------------------------------------------
    # Worker processes
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        """Return the picklable state: where the store is, not its open handles."""
        return {"path": self.path, "storage_options": self._storage_options, "runs": self._runs}

    def __setstate__(self, state: dict) -> None:
        """Reopen the store in a worker process, in chunk-writing mode."""
        self.__init__(state["path"], mode="r+", storage_options=state["storage_options"])
        self._runs = dict(state.get("runs", {}))
        self._in_worker = True

    def prepare_tile_writes(self, variables, resolution: float, year: int, years=()) -> None:
        """Size *variables* for *year* and create the tile-marker group now.

        After this, :meth:`write_tile` and :meth:`mark_tile_complete` only
        write chunks and marker objects, which worker processes can do side
        by side; the time axis and array shapes are no longer touched.

        *years* (e.g. every survey year of the input) are added to the time
        axis with *year*, in one step and in sorted order: jobs of different
        years that prepare the same store at the same moment then all write
        the same axis instead of each appending its own year at the same
        index.
        """
        res_key = _res_str(resolution)
        if years:
            with self._group_lock(res_key):
                self._add_years(self._root[res_key], sorted({int(y) for y in years} | {int(year)}))
        for variable in variables:
            self._sized_array(res_key, variable, int(year))
        self._ensure_tile_group()

    def take_pending_years(self) -> set[tuple[str, str, int]]:
        """Return and clear the (group, variable, year) written with data in this worker."""
        pending, self._pending_years = self._pending_years, set()
        return pending

    def record_data_years(self, written) -> None:
        """Add the years of *written* (from :meth:`take_pending_years`) to ``data_years``.

        A no-op in chunk-writing mode (a worker process, or a coordinated
        worker job): attributes are left to the parent or the finishing call.
        """
        if self._in_worker:
            return
        for res_key, variable, year in sorted(set(written)):
            with self._group_lock(res_key):
                # Read again after writing: a job closing another year of the
                # same array at the same moment can overwrite the attributes.
                for _ in range(5):
                    arr = self._root[res_key][variable]
                    years = list(arr.attrs.get("data_years", []))
                    if year in years:
                        break
                    arr.attrs["data_years"] = sorted(years + [year])
                else:
                    raise RuntimeError(f"could not record {year} in {variable}.data_years")
                self._years_recorded.add((res_key, variable, year))

    # ------------------------------------------------------------------
    # Internal lock management
    # ------------------------------------------------------------------

    def _group_lock(self, res_key: str) -> threading.Lock:
        """Return the lock for resolution group *res_key*, creating it if needed."""
        with self._group_locks_create:
            if res_key not in self._group_locks:
                self._group_locks[res_key] = threading.Lock()
            return self._group_locks[res_key]

    def _var_lock(self, res_key: str, variable: str) -> threading.Lock:
        """Lock for chunk read-modify-write on one array (unaligned windows only)."""
        with self._group_locks_create:
            return self._var_locks.setdefault((res_key, variable), threading.Lock())

    def _invalidate_caches(self, res_key: str) -> None:
        """Drop cached handles/indices for *res_key* (caller holds its group lock)."""
        self._time_index = {k: v for k, v in self._time_index.items() if k[0] != res_key}
        self._arrays = {k: v for k, v in self._arrays.items() if k[0] != res_key}
        self._years_recorded = {k for k in self._years_recorded if k[0] != res_key}

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        path: str | Path,
        bbox: tuple[float, float, float, float],
        crs_wkt: str,
        variables: dict[str, list[str]],
        tile_size: float = 500.0,
        storage_options: dict | None = None,
    ) -> ALSZarrStore:
        """
        Create a new Zarr store pre-allocated for *bbox* and *variables*.

        Parameters
        ----------
        path:
            Store directory.  Existing content is overwritten.
        bbox:
            Full spatial extent ``(min_x, min_y, max_x, max_y)`` in metres.
        crs_wkt:
            CRS as an EPSG string (e.g. ``"EPSG:25830"``) or WKT.
        variables:
            Mapping of resolution string → list of variable names, e.g.
            ``{"1m": ["chm", "dtm", "dsm"], "10m": ["gap", "biomass"]}``.
        tile_size:
            Chunk size in CRS units.  Should match the ``tile_size`` used
            during processing so chunk boundaries align with tile boundaries.
        """
        store = cls(path, mode="w", storage_options=storage_options)
        store._root.attrs.update({"bbox": list(bbox), "crs_wkt": crs_wkt})

        for res_key, var_names in variables.items():
            store._init_group(res_key, bbox, crs_wkt, var_names, tile_size, root=store._root)

        return cls(path, mode="a", storage_options=storage_options)

    # ------------------------------------------------------------------
    # Group initialisation (internal)
    # ------------------------------------------------------------------

    def _init_group(
        self,
        res_key: str,
        bbox: tuple[float, float, float, float],
        crs_wkt: str,
        var_names: list[str],
        tile_size: float,
        root=None,
    ) -> None:
        """Create a resolution group with coordinate arrays and data variables."""
        if root is None:
            root = self._root

        min_x, _min_y, _max_x, max_y = bbox
        res = float(res_key.rstrip("m"))
        from alsdb.methods._grid import GridSpec

        grid = GridSpec.from_bbox(bbox, res)
        ny, nx = grid.shape
        chunk_ny = min(ny, max(1, int(tile_size / res)))
        chunk_nx = min(nx, max(1, int(tile_size / res)))

        grp = root.require_group(res_key)
        grp.attrs.update(
            {
                "resolution": res,
                "x_origin": min_x,
                "y_origin": max_y,  # top-left corner, north-up
                "nx": nx,
                "ny": ny,
                "crs_wkt": crs_wkt,
            }
        )

        # Coordinate arrays (cell centres, written once)
        if "x" not in grp:
            x_coords = min_x + (np.arange(nx, dtype=np.float64) + 0.5) * res
            x_arr = grp.create_array("x", shape=(nx,), dtype=np.float64, chunks=(nx,))
            x_arr[:] = x_coords
        if "y" not in grp:
            y_coords = max_y - (np.arange(ny, dtype=np.float64) + 0.5) * res
            y_arr = grp.create_array("y", shape=(ny,), dtype=np.float64, chunks=(ny,))
            y_arr[:] = y_coords
        if "time" not in grp:
            grp.create_array("time", shape=(0,), chunks=(1,), dtype=np.int32)

        # Data variables (time axis starts at 0, grows on demand)
        for var in var_names:
            if var not in grp:
                arr = grp.create_array(
                    var,
                    shape=(0, ny, nx),
                    chunks=(1, chunk_ny, chunk_nx),
                    dtype=np.float32,
                    fill_value=np.nan,
                )
                arr.attrs["_FillValue"] = "NaN"
                arr.attrs["data_years"] = []

        logger.info(
            "ALSZarrStore: initialised group '%s'  (%d×%d px, chunk %d×%d, vars: %s)",
            res_key,
            ny,
            nx,
            chunk_ny,
            chunk_nx,
            ", ".join(var_names),
        )

    @retrying("create Zarr group")
    def ensure_group(
        self,
        variable: str,
        resolution: float,
        bbox: tuple[float, float, float, float],
        crs_wkt: str,
        tile_size: float = 500.0,
    ) -> None:
        """
        Ensure the resolution group and *variable* array exist.

        Called automatically by processing functions before the first tile
        write.  Safe to call from multiple threads — uses the store lock.

        Parameters
        ----------
        variable:
            Variable name to ensure, e.g. ``"chm"``.
        resolution:
            Cell size in metres.
        bbox:
            Spatial extent ``(min_x, min_y, max_x, max_y)`` for the global
            grid.  Typically ``array_data_bbox(provider)``.
        crs_wkt:
            CRS string stored in group attributes.
        tile_size:
            Chunk size in CRS units.
        """
        from zarr.errors import ContainsArrayError, ContainsGroupError

        try:
            self._ensure_group(variable, resolution, bbox, crs_wkt, tile_size)
        except (ContainsArrayError, ContainsGroupError):
            # Another job created it a moment ago: what exists is checked again.
            self._ensure_group(variable, resolution, bbox, crs_wkt, tile_size)

    def _ensure_group(self, variable, resolution, bbox, crs_wkt, tile_size) -> None:
        res_key = _res_str(resolution)
        with self._group_lock(res_key):
            if res_key in self._root:
                from alsdb.methods._grid import GridSpec

                expected = GridSpec.from_bbox(bbox, resolution)
                attrs = self._root[res_key].attrs
                if (
                    int(attrs["nx"]) != expected.nx
                    or int(attrs["ny"]) != expected.ny
                    or not np.allclose(
                        [attrs["x_origin"], attrs["y_origin"]],
                        [expected.x0, expected.y1],
                        rtol=0,
                        atol=resolution * 1e-8,
                    )
                    or attrs["crs_wkt"] != crs_wkt
                ):
                    raise ValueError("Requested grid/CRS differs from the existing store grid")
            if res_key not in self._root:
                self._init_group(res_key, bbox, crs_wkt, [variable], tile_size)
            elif variable not in self._root[res_key]:
                grp = self._root[res_key]
                ny = int(grp.attrs["ny"])
                nx = int(grp.attrs["nx"])
                chunk_ny = min(ny, max(1, int(tile_size / resolution)))
                chunk_nx = min(nx, max(1, int(tile_size / resolution)))
                # Always start at 0; _upsert_year will resize to match the
                # current time axis before the first write.
                arr = grp.create_array(
                    variable,
                    shape=(0, ny, nx),
                    chunks=(1, chunk_ny, chunk_nx),
                    dtype=np.float32,
                    fill_value=np.nan,
                )
                arr.attrs["_FillValue"] = "NaN"
                arr.attrs["data_years"] = []
                logger.info("ALSZarrStore: added variable '%s' to group '%s'", variable, res_key)

    def check_run(self, variable, resolution, year, configuration, *, overwrite=False):
        """Return True only for a completed run with identical provenance.

        Raises for a completed run with other settings or input (and for
        untracked data) unless *overwrite*: finished products are never
        replaced silently. An unfinished run with other settings is simply
        superseded by :meth:`begin_run`.
        """
        if overwrite:
            return False
        record = self.run_record(variable, resolution, year)
        if record is None:
            if self.has_data(variable, resolution, year):
                raise ValueError(
                    f"{variable}/{year} has no processing provenance; use overwrite=True"
                )
            return False
        if record["status"] != "complete":
            return False
        if not _same_configuration(record, _fingerprint(configuration)):
            raise ValueError(
                f"{variable}/{year} has a different processing configuration; use overwrite=True"
            )
        return True

    def begin_run(
        self, variable, resolution, year, configuration, variables, *, resume=False, shared=False
    ):
        """Record a run of *variable*/*year* as running; returns True if it resumes one.

        With ``resume=True`` and an existing run of the same configuration
        (interrupted, failed, or started by another job), its written tiles
        count: :meth:`completed_tiles` lists them.

        Otherwise the run starts fresh. Tile markers are kept per
        configuration, so a fresh run never counts the tiles of another one.
        A single caller (``shared=False``) also clears the year slice of every
        name in *variables* and the old markers. Calls that fill the store
        side by side (``shared=True``) never delete anything: another job may
        be writing, and each tile of the new run overwrites its chunks.
        """
        key = _res_str(resolution)
        configuration = json.loads(json.dumps(configuration, sort_keys=True, allow_nan=False))
        fingerprint = _fingerprint(configuration)
        with self._group_lock(key):
            self._invalidate_caches(key)
            previous = self.run_record(variable, resolution, year)
            resumed = bool(resume and previous and _same_configuration(previous, fingerprint))
            if not resumed and not shared:
                self._delete_prefix(self._year_prefix(key, variable, year))
                group = self._root[key]
                years = np.asarray(group["time"][:])
                found = np.flatnonzero(years == year)
                if len(found):
                    t = int(found[0])
                    for name in variables:
                        if name in group and group[name].shape[0] > t:
                            self._clear_time_slice(group[name], t)
                            group[name].attrs["data_years"] = [
                                y for y in group[name].attrs.get("data_years", []) if y != year
                            ]
            record = {
                "status": "running",
                "fingerprint": fingerprint,
                "configuration": configuration,
            }
            if previous != record:
                self._write_record(key, variable, year, record)
            self._runs[(key, variable, int(year))] = fingerprint
            return resumed

    def run_record(self, variable, resolution, year) -> dict | None:
        """Return the run record of *variable*/*year* (status, fingerprint, configuration), or None.

        Records are one object per run, so jobs of other years or products
        never overwrite each other's. Stores written before keep theirs in
        the array's ``processing_runs`` attribute, read as a fallback.
        """
        from zarr.core.buffer import default_buffer_prototype
        from zarr.core.sync import sync

        key = _res_str(resolution)
        raw = sync(
            self._root.store.get(self._record_key(key, variable, year), default_buffer_prototype())
        )
        if raw is not None:
            return json.loads(raw.to_bytes())
        try:
            records = self._root[key][variable].attrs.get("processing_runs", {})
        except KeyError:
            return None
        record = records.get(str(year))
        return {**record, "legacy": True} if record else None

    def _write_record(self, res_key, variable, year, record) -> None:
        from zarr.core.buffer import default_buffer_prototype
        from zarr.core.sync import sync

        self._ensure_tile_group()
        data = json.dumps({k: v for k, v in record.items() if k != "legacy"}, sort_keys=True)
        sync(
            self._root.store.set(
                self._record_key(res_key, variable, year),
                default_buffer_prototype().buffer.from_bytes(data.encode()),
            )
        )

    def grid_bbox(self, resolution) -> tuple[float, float, float, float] | None:
        """Return the bbox of the store's grid at *resolution*, or None before the first run."""
        key = _res_str(resolution)
        if key not in self._root:
            return None
        attrs = self._root[key].attrs
        x0, y1 = float(attrs["x_origin"]), float(attrs["y_origin"])
        res = float(attrs["resolution"])
        return (x0, y1 - int(attrs["ny"]) * res, x0 + int(attrs["nx"]) * res, y1)

    # ------------------------------------------------------------------
    # Raw store helpers (chunk sweep, tile completion markers)
    # ------------------------------------------------------------------

    def _store_key(self, *parts) -> str:
        base = self._root.path
        return "/".join(([base] if base else []) + [str(p) for p in parts])

    def _list_prefix(self, prefix: str) -> list[str]:
        from zarr.core.sync import sync

        async def collect():
            return [k async for k in self._root.store.list_prefix(prefix)]

        return sync(collect())

    def _delete_prefix(self, prefix: str) -> None:
        from zarr.core.sync import sync

        for k in self._list_prefix(prefix):
            sync(self._root.store.delete(k))

    def _clear_time_slice(self, arr, t: int) -> None:
        """Remove the stored chunks of time slice *t* (reads back as NaN fill).

        Writing NaN over the whole slice made zarr visit every chunk of the
        grid - one S3 DELETE per possible chunk (~58k per variable for zone 31
        at 1 m), whether or not it held data. Listing c/<t>/ touches only the
        chunks that exist (one LIST per 1000 keys).
        """
        from zarr.core.chunk_key_encodings import DefaultChunkKeyEncoding

        encoding = arr.metadata.chunk_key_encoding
        if not isinstance(encoding, DefaultChunkKeyEncoding) or encoding.separator != "/":
            arr[t, :, :] = np.nan  # unknown key layout: safe, slow fallback
            return
        self._delete_prefix(self._store_key(arr.path, "c", t) + "/")

    def _year_prefix(self, res_key: str, variable: str, year: int) -> str:
        return self._store_key("_alsdb_tiles", res_key, variable, int(year)) + "/"

    def _record_key(self, res_key: str, variable: str, year: int) -> str:
        return self._year_prefix(res_key, variable, year) + "run.json"

    def _tiles_prefix(self, res_key: str, variable: str, year: int) -> str:
        """Where the tile markers of the current run of *variable*/*year* live."""
        fingerprint = self._runs.get((res_key, variable, int(year)))
        if fingerprint is None:
            record = self.run_record(variable, float(res_key.rstrip("m")), year)
            if record is None or record.get("legacy"):
                # Runs recorded in the array attributes kept their markers
                # directly under the year.
                return self._year_prefix(res_key, variable, year)
            fingerprint = record["fingerprint"]
        return self._year_prefix(res_key, variable, year) + fingerprint[:16] + "/"

    def mark_tile_complete(self, variable, resolution, year, tile_index) -> None:
        """Record that *tile_index* of the current run of *variable*/*year* is written.

        One empty object per tile (independent keys, so concurrent workers
        never contend), under the run's configuration: a run with other
        settings never counts them. Stored under a root-level
        ``_alsdb_tiles`` zarr group so hierarchy listings don't warn about
        unrecognised objects.
        """
        from zarr.core.buffer import default_buffer_prototype
        from zarr.core.sync import sync

        self._ensure_tile_group()
        key = self._tiles_prefix(_res_str(resolution), variable, year) + str(int(tile_index))
        sync(self._root.store.set(key, default_buffer_prototype().buffer.from_bytes(b"")))

    def _ensure_tile_group(self) -> None:
        if not self._tile_group_ready:
            with self._group_locks_create:
                if not self._tile_group_ready:
                    self._root.require_group("_alsdb_tiles")
                    self._tile_group_ready = True

    def completed_tiles(self, variable, resolution, year) -> set[int]:
        """Tile indices marked complete for the current run of *variable*/*year*."""
        prefix = self._tiles_prefix(_res_str(resolution), variable, year)
        names = (k[len(prefix) :] for k in self._list_prefix(prefix))
        return {int(n) for n in names if n.isdigit()}

    def finish_run(self, variable, resolution, year, *, failed=False):
        """Mark the current run of *variable*/*year* complete (or failed)."""
        key = _res_str(resolution)
        with self._group_lock(key):
            record = self.run_record(variable, resolution, year)
            record["status"] = "failed" if failed else "complete"
            self._write_record(key, variable, year, record)

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    @retrying("write tile")
    def write_tile(
        self,
        variable: str,
        resolution: float,
        year: int,
        data: np.ndarray,
        crop_bbox: tuple[float, float, float, float],
    ) -> None:
        """
        Write a processed tile into the store.

        Parameters
        ----------
        variable:
            Variable name, e.g. ``"chm"``.
        resolution:
            Cell size in metres, e.g. ``1.0``.
        year:
            Survey year (integer).  A new time slice is appended if *year* is
            not already present; otherwise the existing slice is overwritten.
        data:
            2-D float32 array ``(ny_tile, nx_tile)`` in north-up orientation.
            NaN encodes missing values.
        crop_bbox:
            ``(min_x, min_y, max_x, max_y)`` of the tile's non-buffered
            extent.  Used to compute pixel offsets into the global grid.
        """
        if year is None:
            raise ValueError(
                "write_tile() requires an integer survey year (e.g. year=2021), not None. "
                "All processing functions that write to a store must receive an explicit year."
            )
        res_key = _res_str(resolution)
        if res_key not in self._grid_attrs:
            attrs = dict(self._root[res_key].attrs)
            self._grid_attrs[res_key] = (
                float(attrs["x_origin"]),
                float(attrs["y_origin"]),
                int(attrs["ny"]),
                int(attrs["nx"]),
            )
        x_origin, y_origin, ny_store, nx_store = self._grid_attrs[res_key]

        cx0, cy0, cx1, cy1 = crop_bbox

        # Pixel offsets (north-up: row 0 = top of grid)
        col0 = round((cx0 - x_origin) / resolution)
        col1 = round((cx1 - x_origin) / resolution)
        row0 = round((y_origin - cy1) / resolution)
        row1 = round((y_origin - cy0) / resolution)

        # Clamp to store bounds (last tile may be smaller than tile_size)
        col1 = min(col1, nx_store)
        row1 = min(row1, ny_store)

        if row0 >= row1 or col0 >= col1:
            logger.debug("write_tile: empty slice for %s, skipping", variable)
            return

        tile_ny = row1 - row0
        tile_nx = col1 - col0
        if row0 < 0 or col0 < 0 or data.shape[0] < tile_ny or data.shape[1] < tile_nx:
            raise ValueError("Tile data/window does not fit the store grid")
        year = int(year)
        window = data[:tile_ny, :tile_nx].astype(np.float32, copy=False)
        arr = self._sized_array(res_key, variable, year)
        t_idx = self._time_index[(res_key, year)]
        # Unaligned windows require a lock because they share Zarr chunks.
        cy, cx = arr.chunks[1], arr.chunks[2]
        aligned = (
            row0 % cy == 0
            and col0 % cx == 0
            and (row1 % cy == 0 or row1 == ny_store)
            and (col1 % cx == 0 or col1 == nx_store)
        )
        if aligned:
            arr[t_idx, row0:row1, col0:col1] = window
        else:
            with self._var_lock(res_key, variable):
                arr[t_idx, row0:row1, col0:col1] = window
        if (res_key, variable, year) not in self._years_recorded and np.isfinite(window).any():
            if self._in_worker:  # the parent process records it (record_data_years)
                self._pending_years.add((res_key, variable, year))
                self._years_recorded.add((res_key, variable, year))
                return
            with self._group_lock(res_key):
                years = list(arr.attrs.get("data_years", []))
                if year not in years:
                    arr.attrs["data_years"] = sorted(years + [year])
                self._years_recorded.add((res_key, variable, year))

    def _sized_array(self, res_key: str, variable: str, year: int):
        """Array handle whose time axis already covers *year* (cached per instance)."""
        cached = self._arrays.get((res_key, variable, year))
        if cached is not None:
            return cached
        with self._group_lock(res_key):
            cached = self._arrays.get((res_key, variable, year))
            if cached is None:
                grp = self._root[res_key]
                self._time_index[(res_key, year)] = self._upsert_year(grp, year)
                # Re-open after _upsert_year: a handle opened before a resize
                # keeps the old shape and rejects writes to the new slice.
                cached = grp[variable]
                self._arrays[(res_key, variable, year)] = cached
            return cached

    def _add_years(self, grp, years) -> None:
        """Append the *years* missing from the time axis (sorted), and size every variable.

        Caller holds the group lock. The result depends only on the axis
        found and *years*, so concurrent callers with the same *years* write
        identical values; a caller that finds another one's axis afterwards
        refuses to go on rather than write into the wrong slice.
        """
        time_arr = grp["time"]
        existing = [int(y) for y in time_arr[:]] if time_arr.shape[0] else []
        missing = [y for y in years if y not in existing]
        if missing:
            final = existing + missing
            time_arr.resize((len(final),))
            time_arr[len(existing) :] = np.asarray(missing, dtype=np.int32)
            logger.debug("ALSZarrStore: appended years %s", missing)
        ny, nx = int(grp.attrs["ny"]), int(grp.attrs["nx"])
        axis = [int(y) for y in grp["time"][:]]
        if len(set(axis)) != len(axis) or not set(years) <= set(axis):
            raise RuntimeError(
                f"time axis {axis} of {grp.path} was changed by another job while adding "
                f"{list(years)}: rerun (each year must appear once)"
            )
        for name in grp.array_keys():
            if name not in _COORD_ARRAYS and grp[name].shape[0] < len(axis):
                grp[name].resize((len(axis), ny, nx))

    def _upsert_year(self, grp, year: int) -> int:
        """Return the time index for *year*, appending a new slice if needed.

        Caller must hold the per-group lock for *grp* before calling this method.

        Also ensures every data variable in the group is at least (t+1) deep —
        this handles variables added after the time axis was already populated.
        """
        self._add_years(grp, [int(year)])
        return int(np.flatnonzero(np.asarray(grp["time"][:]) == year)[0])

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def to_dataset(self, resolution: float):
        """
        Return an :class:`xarray.Dataset` for *resolution*.

        Parameters
        ----------
        resolution:
            Resolution group to open, e.g. ``1.0`` or ``10.0``.
        """
        import xarray as xr

        res_key = _res_str(resolution)
        grp = self._root[res_key]
        attrs = dict(grp.attrs)

        time_vals = grp["time"][:]
        x_vals = grp["x"][:]
        y_vals = grp["y"][:]
        crs_wkt = attrs.get("crs_wkt", "")

        coords = {
            "time": ("time", time_vals),
            "y": ("y", y_vals),
            "x": ("x", x_vals),
        }

        n_time = len(time_vals)
        n_y = len(y_vals)
        n_x = len(x_vals)

        data_vars: dict = {}
        for name in grp.array_keys():
            if name in _COORD_ARRAYS:
                continue
            arr = grp[name]
            if arr.shape[0] == 0:
                # Variable was initialised but no data written yet — fill with NaN
                data = np.full((n_time, n_y, n_x), np.nan, dtype=np.float32)
            else:
                data = arr[:]
            da = xr.DataArray(
                data,
                dims=["time", "y", "x"],
                coords=coords,
                attrs=dict(arr.attrs),
            )
            data_vars[name] = da

        ds = xr.Dataset(data_vars, attrs=attrs)

        if crs_wkt:
            try:
                import rioxarray  # noqa: F401

                ds = ds.rio.write_crs(crs_wkt)
            except ImportError:
                pass

        return ds

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @retrying("check stored data")
    def has_data(self, variable: str, resolution: float, year: int) -> bool:
        """
        Return True if finite values have been written for this variable/year.

        This does not prove completion: surface workflows use check_run and
        the run provenance to tell complete from interrupted runs.

        Parameters
        ----------
        variable:
            Variable name, e.g. ``"chm"``.
        resolution:
            Resolution group in metres.
        year:
            Survey year to check.
        """
        res_key = _res_str(resolution)
        if res_key not in self._root:
            return False
        grp = self._root[res_key]
        if variable not in grp:
            return False
        time_arr = grp["time"]
        if time_arr.shape[0] == 0:
            return False
        return year in (grp[variable].attrs.get("data_years") or [])

    @property
    def resolutions(self) -> list[float]:
        """Resolution values present in the store."""
        result = []
        for key in self._root.group_keys():
            try:
                result.append(float(key.rstrip("m")))
            except ValueError:
                pass
        return sorted(result)

    def variables(self, resolution: float) -> list[str]:
        """Variable names available at *resolution*."""
        res_key = _res_str(resolution)
        grp = self._root[res_key]
        return [n for n in grp.array_keys() if n not in _COORD_ARRAYS]

    def __repr__(self) -> str:
        """Return the store path and variables grouped by resolution."""
        parts = [f"  {_res_str(r)}: {self.variables(r)}" for r in self.resolutions]
        return f"ALSZarrStore({self.path})\n" + "\n".join(parts)
