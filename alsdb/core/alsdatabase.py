# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""High-level management of an ALS TileDB database."""

import hashlib
import json
import logging
import os
import re
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import tiledb

from alsdb.core.alstile import ALSTile
from alsdb.methods.classification import ClassificationConfig
from alsdb.providers.tiledb_provider import TileDBProvider
from alsdb.tile.tile import Tile
from alsdb.utils.retry import retry_transient, retrying
from alsdb.utils.schema import TileDBSchemaConfig, check_on_grid, create_schema, scale_grids

logger = logging.getLogger(__name__)

_MANIFEST_KEY = "ingestion_manifest"  # arrays ingested before per-file entries: one JSON
_MANIFEST_PREFIX = "ingestion_manifest/"  # one metadata key per ingested file
_WRITE_REVISION_PREFIX = "write_revision/"  # per year: changed by every write()
_CRS_KEY = "crs"

_EPSG_RE = re.compile(r'AUTHORITY\["EPSG","(\d+)"\]\s*\]?\s*$')


def _manifest_from(meta: dict) -> dict[str, dict]:
    """Return the ingestion manifest held in array metadata *meta* (one entry per file)."""
    # Arrays written before per-file entries hold the whole manifest in one key.
    manifest = json.loads(meta.get(_MANIFEST_KEY, "{}"))
    for key, raw in meta.items():
        if key.startswith(_MANIFEST_PREFIX):
            manifest[key[len(_MANIFEST_PREFIX) :]] = json.loads(raw)
    return manifest


_NAME_RE = re.compile(r'(?:PROJCS|GEOGCS)\["([^"]+)"')


_NO_CRS = "EPSG:0"  # what tile-name parsing reports for headers without a CRS


def _classification_neighbors(paths: list[Path], buffer: float) -> dict[Path, tuple[Path, ...]]:
    """Files whose native bounds intersect each file's buffered bounds."""
    if buffer <= 0:
        return {path: () for path in paths}
    tiles = [Tile(path) for path in paths]
    bounds = np.asarray([tile.native_bbox for tile in tiles], dtype=float)
    years = np.asarray([tile.name.year for tile in tiles])
    crs = np.asarray([tile.name.crs for tile in tiles], dtype=object)
    result = {}
    for index, path in enumerate(paths):
        x0, y0, x1, y1 = bounds[index]
        intersects = (
            (bounds[:, 2] >= x0 - buffer)
            & (bounds[:, 0] <= x1 + buffer)
            & (bounds[:, 3] >= y0 - buffer)
            & (bounds[:, 1] <= y1 + buffer)
            & (years == years[index])
            & (crs == crs[index])
        )
        intersects[index] = False
        result[path] = tuple(paths[i] for i in np.flatnonzero(intersects))
    return result


def _same_coordinates(a: str, b: str) -> bool:
    """Whether CRS *a* and *b* give points the same coordinates (e.g. EPSG:3042 and 25830).

    PNOA headers carry EPSG:3042 (ETRS89 / UTM 30N, northing-easting axis
    order) for files of zone 30 whose neighbours carry 25830: a LAS file
    stores easting as X whatever the axis order, so both hold the same
    coordinates. Compared through their PROJ strings, which leave the axis
    order out (``CRS.equals(ignore_axis_order=True)`` still told these apart).
    """
    if a == b:
        return True
    import warnings

    from pyproj import CRS

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # to_proj4 warns that it drops information
            pa, pb = CRS.from_user_input(a).to_proj4(), CRS.from_user_input(b).to_proj4()
    except Exception:  # noqa: BLE001 - an unparsable CRS is simply not the same
        return False
    return bool(pa) and pa == pb


def _fragment_stamps(names: list[str]) -> list[tuple[int, int]]:
    """Timestamp ranges ``(t1, t2)`` of fragment folder names ``__t1_t2_uuid_v``."""
    stamps = []
    for name in names:
        parts = name.rstrip("/").rsplit("/", 1)[-1].lstrip("_").split("_")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            stamps.append((int(parts[0]), int(parts[1])))
    return stamps


#: Ingest memory per file, measured on PNOA (11 M points: 2.5 GB, 36x the LAZ)
#: and Brazil (72 M points: 14.7 GB, 43x) without classification.
INGEST_BASE_BYTES = 0.3e9
INGEST_BYTES_PER_LAZ_BYTE = 45


def _ingest_workers(n_workers: int, paths: list[Path], budget: float | None = None) -> int:
    """At most *n_workers* files at once, as many as fit in memory with the largest file."""
    from alsdb.products._tiling import memory_budget

    sizes = [p.stat().st_size for p in paths if p.exists()]
    if n_workers <= 1 or not sizes:
        return max(1, n_workers)
    per_file = INGEST_BASE_BYTES + INGEST_BYTES_PER_LAZ_BYTE * max(sizes)
    budget = memory_budget() if budget is None else budget
    fit = max(1, int(0.9 * budget // per_file))
    if fit < n_workers:
        logger.info("%d workers instead of %d: %.1f GB per file (largest %.0f MB) in %.0f GB",
                    fit, n_workers, per_file / 1e9, max(sizes) / 1e6, budget / 1e9)  # fmt: skip
    return min(n_workers, fit)


_INGEST_WORKER: dict = {}


def _init_ingest_worker(db: "ALSDatabase", options: dict, log_level: int) -> None:
    """Set up one ingest worker process (the database arrives pickled, with its config)."""
    from alsdb import setup_logging

    setup_logging(log_level)  # a spawned process starts without the caller's logging
    _INGEST_WORKER.update(db=db, options=options)


def _ingest_in_worker(item: tuple[Path, tuple[Path, ...]]) -> tuple[str, int, dict]:
    """Ingest one file in a worker process."""
    path, context = item
    return _INGEST_WORKER["db"]._ingest_file(path, context, **_INGEST_WORKER["options"])


def _keep_crs(tile_crs: str, stored_crs: str | None) -> str:
    """CRS for a recreated array: the tile's, unless it has none and the array had one."""
    if tile_crs == _NO_CRS and stored_crs and stored_crs != _NO_CRS:
        return stored_crs
    return tile_crs


def _short_crs(crs_str: str) -> str:
    """Return a compact CRS label for logging (e.g. EPSG:25830)."""
    m = _EPSG_RE.search(crs_str.strip())
    if m:
        return f"EPSG:{m.group(1)}"
    m2 = _NAME_RE.match(crs_str)
    if m2:
        name = m2.group(1)
        return name if len(name) <= 40 else name[:37] + "..."
    return crs_str[:40]


def _available_cpus() -> int:
    """CPUs this process may use (its affinity, e.g. a Slurm allocation)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


class ALSDatabase(TileDBProvider):
    """
    Write interface for the ALS TileDB array.

    Inherits storage / context management from
    :class:`~alsdb.providers.tiledb_provider.TileDBProvider`.  Creates the
    TileDB array on first write if it does not exist, then appends subsequent
    tiles as new fragments.

    The array uses three dimensions — X, Y (UTM metres) and Year (int16) —
    so repeated surveys of the same tile in different years are stored and
    queryable independently.

    An ingestion manifest is kept in the array's metadata, one key per file
    (``"ingestion_manifest/<filename>"``), so recording a file costs the same
    however many are already ingested.  Each entry records the acquisition
    year, point count, status (``"ok"`` / ``"failed"``), and UTC timestamp.
    Re-ingesting a file that is already marked ``"ok"`` is a no-op unless
    ``overwrite=True`` is passed.

    Parameters
    ----------
    storage_type:
        ``"local"`` or ``"s3"``.
    uri:
        Array URI (filesystem path or ``s3://`` URI).
    schema_cfg:
        Domain and tile-size configuration.  Uses sensible UTM Zone 30N
        defaults when not provided.
    url:
        S3 endpoint URL (required for S3 storage).
    region:
        S3 region.
    credentials:
        S3 credentials dict (keys: ``"AccessKeyId"``, ``"SecretAccessKey"``,
        ``"SessionToken"``).
    s3_config_overrides:
        Raw TileDB ``vfs.s3.*`` overrides.
    max_reader_threads:
        Threads per query inside TileDB; see
        :class:`~alsdb.providers.tiledb_provider.TileDBProvider`.
    """

    def __init__(
        self,
        storage_type: str = "local",
        uri: str | None = None,
        schema_cfg: TileDBSchemaConfig | None = None,
        url: str | None = None,
        region: str = "eu-central-1",
        credentials: dict[str, str] | None = None,
        s3_config_overrides: dict[str, str] | None = None,
        max_reader_threads: int | None = None,
    ) -> None:
        super().__init__(
            storage_type=storage_type,
            uri=uri,
            url=url,
            region=region,
            credentials=credentials,
            s3_config_overrides=s3_config_overrides,
            max_reader_threads=max_reader_threads,
        )
        # None means "derive from first tile's CRS at ingest time"
        self._schema_cfg = schema_cfg

    # ------------------------------------------------------------------
    # Array lifecycle
    # ------------------------------------------------------------------

    @retrying("read the array CRS")
    def stored_crs(self) -> str | None:
        """Return the CRS stored in array metadata, or ``None`` if not set."""
        if not self.array_exists():
            return None
        with self.open("r") as arr:
            return arr.meta.get(_CRS_KEY)

    def create(self, overwrite: bool = False, crs: str | None = None) -> None:
        """
        Explicitly create the TileDB array.

        Parameters
        ----------
        overwrite:
            If ``True`` and the array already exists, it is deleted first.
        crs:
            CRS string (e.g. ``"EPSG:25830"``) used to select domain bounds
            when no ``schema_cfg`` was provided at construction time.
            Stored in array metadata so subsequent ingestions can validate CRS
            consistency.
        """
        self._grids = None  # the schema's scaled fields, read again at the next write
        if self.array_exists():
            if not overwrite:
                logger.debug("Array already exists at %s — skipping creation.", self.array_uri)
                return
            logger.info("Removing existing array at %s", self.array_uri)
            tiledb.remove(self.array_uri, ctx=self.ctx)
            self._schema_cache = None
            self._exists = False

        cfg = self._schema_cfg
        if cfg is None:
            cfg = TileDBSchemaConfig.for_crs(crs) if crs else TileDBSchemaConfig()

        schema = create_schema(cfg)
        tiledb.Array.create(self.array_uri, schema, ctx=self.ctx)
        logger.info(
            "Created array at %s (CRS=%s)", self.array_uri, _short_crs(crs) if crs else "unknown"
        )

        if crs:
            with self.open("w") as arr:
                arr.meta[_CRS_KEY] = crs

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    @retrying("read the manifest")
    def load_manifest(self) -> dict[str, dict]:
        """
        Return the ingestion manifest stored in array metadata.

        Returns an empty dict if the array does not exist yet or no manifest
        has been written.
        """
        if not self.array_exists():
            return {}
        with self.open("r") as arr:
            return _manifest_from(dict(arr.meta.items()))

    @retrying("read the data revision")
    def data_revision(self, year: int) -> str | None:
        """Fingerprint of the points stored for *year*, or None if the array cannot tell.

        Hashes the manifest entries of the files ingested for *year* and the
        revision :meth:`write` records per year. It changes when points of
        *year* are written, and not when other years are ingested or fragments
        are consolidated (the same points), so products of one survey year stay
        valid while another year of the same array is ingested. None when
        neither exists (an array written without alsdb): callers then
        fingerprint all fragments. Reads the array metadata once: 2.4 s for
        276k manifest entries on S3, where listing the fragments took 31 s.
        """
        if not self.array_exists():
            return None
        with self.open("r") as arr:
            meta = dict(arr.meta.items())
        records = sorted(
            (name, entry)
            for name, entry in _manifest_from(meta).items()
            if entry.get("year") == year
        )
        written = meta.get(f"{_WRITE_REVISION_PREFIX}{year}")
        if not records and written is None:
            return None
        encoded = json.dumps({"files": records, "written": written}, sort_keys=True)
        return hashlib.sha256(encoded.encode()).hexdigest()

    def _save_manifest_entry(self, filename: str, entry: dict) -> None:
        """Record one file: a single small metadata write, whatever the manifest size."""
        if not self.array_exists():
            return
        self._write_metadata(_MANIFEST_PREFIX + filename, json.dumps(entry))

    def list_ingested(self) -> list[dict]:
        """
        Return a list of manifest entries, sorted by timestamp.

        Each entry is a dict with keys: ``filename``, ``year``, ``region``,
        ``tile_x_km``, ``tile_y_km``, ``n_points``, ``status``, ``ts``,
        and optionally ``error``.
        """
        manifest = self.load_manifest()
        entries = [{"filename": k, **v} for k, v in manifest.items()]
        return sorted(entries, key=lambda e: e.get("ts", ""))

    # ------------------------------------------------------------------
    # Consolidation
    # ------------------------------------------------------------------

    @retrying("list fragments")
    def fragment_count(self) -> int:
        """Return the current number of fragments in the array."""
        return len(tiledb.array_fragments(self.array_uri, ctx=self.ctx).uri)

    def consolidate(
        self,
        mode: str = "fragments",
        fragment_size: int = 100_000_000,
        memory_budget: int = 8_000_000_000,
        step_max_frags: int = 50,
        step_size_ratio: float = 0.5,
    ) -> None:
        """
        Consolidate and vacuum the TileDB array.

        Parameters
        ----------
        mode:
            TileDB consolidation mode.  Use ``"commits"`` or
            ``"fragment_meta"`` for lightweight metadata-only passes (fast,
            negligible memory).  Use ``"fragments"`` for full data compaction.
        fragment_size:
            Per-fragment read buffer (bytes).  Keep small to avoid OOM on
            large arrays — 100 MB is safe even with thousands of fragments.
        memory_budget:
            Total memory across all buffers in one consolidation pass.
        step_max_frags:
            Maximum fragments merged in a single pass.  Lower = less memory
            per pass, more passes needed.
        step_size_ratio:
            Size ratio window (0.0 = merge all regardless of size;
            0.5 = merge fragments within 50 % of each other in size).
        """
        if mode != "fragments":
            cfg = tiledb.Config({"sm.consolidation.mode": mode})
            retry_transient(tiledb.consolidate, self.array_uri, config=cfg, ctx=self.ctx,
                            what=f"consolidate {mode}")  # fmt: skip
            vac_cfg = tiledb.Config({"sm.vacuum.mode": mode})
            retry_transient(tiledb.vacuum, self.array_uri, config=vac_cfg, ctx=self.ctx,
                            what=f"vacuum {mode}")  # fmt: skip
            return

        # Large fragment sets require the available RAM for tile-offset reads.
        cfg = tiledb.Config(
            {
                "sm.consolidation.mode": "fragments",
                "sm.consolidation.buffer_size": str(fragment_size),
                "sm.consolidation.total_buffer_size": str(memory_budget),
                "sm.consolidation.step_min_frags": "2",
                "sm.consolidation.step_max_frags": str(step_max_frags),
                "sm.consolidation.step_size_ratio": str(step_size_ratio),
                "sm.consolidation.amplification": "1.5",
                "sm.memory_budget": str(memory_budget),
                "sm.memory_budget_var": str(memory_budget // 2),
            }
        )
        vac_cfg = tiledb.Config({"sm.vacuum.mode": "fragments"})
        n_frags = self.fragment_count()
        logger.info("Consolidating %d fragments (step_max=%d)…", n_frags, step_max_frags)
        retry_transient(tiledb.consolidate, self.array_uri, config=cfg, ctx=self.ctx,
                        what="consolidate fragments")  # fmt: skip
        retry_transient(tiledb.vacuum, self.array_uri, config=vac_cfg, ctx=self.ctx,
                        what="vacuum fragments")  # fmt: skip
        logger.info("Consolidation done.")

    # ------------------------------------------------------------------
    # Writes (retried after transient S3 failures)
    # ------------------------------------------------------------------

    def _write_to_tiledb(
        self, coords: tuple, data: dict[str, np.ndarray], timestamp: int | None = None
    ) -> None:
        # Scaled fields (z_scale, xy_scale) round to their grid: refuse values off it.
        grids = getattr(self, "_grids", None)
        if grids is None:
            grids = self._grids = scale_grids(self.schema)
        fields = {"X": coords[0], "Y": coords[1], **data}
        for name, (step, offset) in grids.items():
            if name in fields:
                check_on_grid(name, fields[name], step, offset)
        self._write_points(coords, data, timestamp)

    # Retried as a whole: a failure before the commit leaves no fragment, so
    # the write can be made again (see alsdb.utils.retry).
    @retrying("write points")
    def _write_points(
        self, coords: tuple, data: dict[str, np.ndarray], timestamp: int | None = None
    ) -> None:
        with tiledb.open(self.array_uri, mode="w", ctx=self.ctx, timestamp=timestamp) as array:
            array[coords] = data

    @retrying("write array metadata")
    def _write_metadata(self, key: str, value: str) -> None:
        with tiledb.open(self.array_uri, mode="w", ctx=self.ctx) as array:
            array.meta[key] = value

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def write(
        self,
        x: np.ndarray,
        y: np.ndarray,
        year: int,
        attrs: dict[str, np.ndarray],
        crs: str | None = None,
    ) -> None:
        """
        Append a batch of points to the TileDB array.

        The array is created (with default schema) if it does not exist yet.

        Parameters
        ----------
        x:
            1-D ``float64`` array of UTM easting values.
        y:
            1-D ``float64`` array of UTM northing values.
        year:
            Acquisition year (scalar int, broadcast to all points).
        attrs:
            Dictionary mapping LAS attribute names to typed 1-D numpy arrays.
        crs:
            CRS string passed to :meth:`create` when the array does not yet
            exist (ignored if the array already exists).
        """
        if not self.array_exists():
            self.create(crs=crs)
        year_arr = np.full(len(x), year, dtype=np.int16)
        # Write exactly the schema's attributes: fields it does not store (a
        # trimmed schema) are dropped, fields a tile lacks (e.g. RGB in
        # intensity-only data) are zeros, so TileDB always gets a complete row.
        n = len(x)
        with self.open("r") as _arr:
            schema_attrs = [_arr.schema.attr(i) for i in range(_arr.schema.nattr)]
        attrs = {
            a.name: attrs[a.name] if a.name in attrs else np.zeros(n, dtype=a.dtype)
            for a in schema_attrs
        }
        self._write_to_tiledb((x, y, year_arr), attrs)
        # Points written without a manifest entry: mark the year as changed (data_revision).
        self._write_metadata(f"{_WRITE_REVISION_PREFIX}{int(year)}", uuid.uuid4().hex)
        logger.debug("Wrote %d points (year=%d) to %s", len(x), year, self.array_uri)

    def _ingest_tile(
        self,
        laz_path: Path,
        chunk_size: int,
        classification_filter: list[int] | None,
        stored_crs: str | None,
        _tile: ALSTile | None = None,
        reproject_to: str | None = None,
        classification_config: ClassificationConfig | None = None,
        classification_context: tuple[Path, ...] = (),
        classification_workers: int = 1,
    ) -> tuple[int, dict]:
        """
        Read a LAZ file and write its points to the array.

        Does **not** touch the manifest — that is the caller's responsibility.
        Returns ``(n_points, manifest_entry)``.

        Raises ``ValueError`` on CRS mismatch, and
        :class:`~alsdb.tile.tile.CorruptLASError` (a ``ValueError``) for a
        damaged file, before any point is read.
        """
        laz_path = Path(laz_path)
        filename = laz_path.name
        classification_config = classification_config or ClassificationConfig(enabled=False)
        tile = _tile or ALSTile(
            laz_path,
            classification_filter=classification_filter,
            reproject_to=reproject_to,
            classification_config=classification_config,
            classification_context=classification_context,
            classification_workers=classification_workers,
        )
        tile_name = tile.name  # metadata cached on first access
        year = tile_name.year
        crs = tile.target_crs  # use post-reprojection CRS for storage
        if crs == _NO_CRS and stored_crs and stored_crs != _NO_CRS:
            # Header without a CRS (e.g. Sustainable Landscapes Brazil, DE-Hai):
            # trust the CRS the array was created with instead of rejecting it.
            logger.debug(
                "%s has no CRS in its header; using the array's %s",
                filename,
                _short_crs(stored_crs),
            )
            crs = stored_crs

        if stored_crs and stored_crs != crs and _same_coordinates(stored_crs, crs):
            logger.debug("%s: %s holds the same coordinates as the array's %s",
                         filename, _short_crs(crs), _short_crs(stored_crs))  # fmt: skip
            crs = stored_crs
        if stored_crs and stored_crs != crs:
            raise ValueError(
                f"CRS mismatch: array was created with {stored_crs!r}, "
                f"but {filename!r} reports {crs!r}. "
                "Use a separate array or reproject the tile."
            )

        # Accumulate all chunks in memory and write once → exactly 1 fragment per file.
        # Multiple writes within a single open("w") context still create separate
        # S3 objects in TileDB's sparse array model; only a single write avoids this.
        if not self.array_exists():
            self.create(crs=crs)
        self._check_domain(tile, filename)

        xs, ys, attr_chunks = [], [], []
        for x, y, attrs in tile.iter_chunks(chunk_size=chunk_size):
            xs.append(x)
            ys.append(y)
            attr_chunks.append(attrs)

        if not xs:
            entry = {
                "year": year,
                "crs": crs,
                "bbox": list(tile.points_bbox),
                "n_points": 0,
                "status": "ok",
                "ts": datetime.now(UTC).isoformat(),
            }
            if tile.classification_config.active:
                entry["classification"] = tile.classification_config.to_dict()
                entry["classification_hash"] = tile.classification_config.fingerprint
            return 0, entry

        def joined(parts):  # a whole tile usually arrives as one chunk: no copy then
            return parts[0] if len(parts) == 1 else np.concatenate(parts)

        x_all = joined(xs)
        y_all = joined(ys)
        total = len(x_all)
        year_arr = np.full(total, year, dtype=np.int16)

        # Merge per-chunk attribute dicts; attributes a file lacks are zeros.
        # Zero arrays are made only for attributes the file lacks.
        schema = self.schema
        attrs_all: dict[str, np.ndarray] = {}
        for attr in (schema.attr(i) for i in range(schema.nattr)):
            attrs_all[attr.name] = joined(
                [
                    ch[attr.name] if attr.name in ch else np.zeros(len(xs[i]), dtype=attr.dtype)
                    for i, ch in enumerate(attr_chunks)
                ]
            )

        # Crash safety: the fragment is written at a timestamp recorded first,
        # so a file whose write was interrupted before its entry became "ok"
        # can have exactly its fragment removed (_recover_interrupted) instead
        # of being stored twice, without listing every fragment's metadata.
        stamp = time.time_ns() // 1_000_000
        self._save_manifest_entry(
            filename,
            {"status": "writing", "fragment_timestamp": stamp, "ts": datetime.now(UTC).isoformat()},
        )
        self._write_to_tiledb((x_all, y_all, year_arr), attrs_all, timestamp=stamp)

        logger.debug(
            "Wrote %d pts from %s (year=%d, crs=%s) → %s",
            total,
            filename,
            year,
            _short_crs(crs),
            self.array_uri,
        )

        entry = {
            "year": year,
            "crs": crs,
            # Extent of the stored points (after any reprojection): products
            # take the tiles holding a year's points from it.
            "bbox": [
                float(x_all.min()),
                float(y_all.min()),
                float(x_all.max()),
                float(y_all.max()),
            ],
            "n_points": total,
            "status": "ok",
            "fragment_timestamp": stamp,
            "ts": datetime.now(UTC).isoformat(),
        }
        if tile.dropped_outside_header:
            entry["dropped_outside_header"] = tile.dropped_outside_header
        if tile.classification_config.active:
            entry["classification"] = tile.classification_config.to_dict()
            entry["classification_hash"] = tile.classification_config.fingerprint
        return total, entry

    def _check_domain(self, tile: ALSTile, filename: str) -> None:
        """Refuse a file whose header bounds reach outside the array's X/Y domain.

        Checked before any point is read; TileDB would otherwise reject the
        write only after the whole file was read ("out of domain bounds").
        Skipped when the points are reprojected (the header is in another CRS).
        """
        bounds = tile.header_bounds
        if bounds is None or tile.reprojects:
            return
        domain = self.schema.domain
        for dim, lo, hi in (("X", bounds[0], bounds[3]), ("Y", bounds[1], bounds[4])):
            d0, d1 = domain.dim(dim).domain
            if lo < d0 or hi > d1:
                raise ValueError(
                    f"{filename}: {dim} from {lo} to {hi} reaches outside the array's {dim} "
                    f"domain [{d0}, {d1}]; create the array with a TileDBSchemaConfig "
                    "whose domain holds the data"
                )

    def _recover_interrupted(self, manifest: dict[str, dict], names: set[str]) -> set[str]:
        """Remove the fragments of interrupted writes among *names*; return files to leave alone.

        A file whose entry still says ``"writing"`` was interrupted between
        writing its fragment and recording it (a killed process): its
        fragment, if committed, is the one at the recorded timestamp, deleted
        here so the file is ingested once, not twice. When that timestamp is
        shared with a recorded file or lies inside a merged fragment
        (:meth:`optimize` ran since), the fragment cannot be removed alone:
        the file is left out and named. Run one ingest per array at a time:
        another ingest's files are "writing" while it runs.
        """
        writing = {n: e for n, e in manifest.items()
                   if n in names and e.get("status") == "writing"}  # fmt: skip
        if not writing:
            return set()
        vfs = tiledb.VFS(ctx=self.ctx)
        folder = self.array_uri.rstrip("/") + "/__fragments"
        listed = retry_transient(vfs.ls, folder, what="list fragments") if retry_transient(
            vfs.is_dir, folder, what="list fragments") else []  # fmt: skip
        stamps = _fragment_stamps(listed)
        recorded = {
            e.get("fragment_timestamp") for e in manifest.values() if e.get("status") == "ok"
        }
        blocked = set()
        for name, entry in writing.items():
            stamp = entry.get("fragment_timestamp")
            hits = [s for s in stamps if stamp is not None and s[0] <= stamp <= s[1]]
            if not hits:
                logger.info("%s: interrupted before its fragment was written; ingesting it", name)
                continue
            if stamp in recorded or any(s != (stamp, stamp) for s in hits):
                logger.error(
                    "%s: its write was interrupted and its fragment (timestamp %d) cannot be "
                    "removed alone (shared with another file or merged); left out: delete the "
                    "fragment by hand, then its manifest entry",
                    name,
                    stamp,
                )
                blocked.add(name)
                continue
            retry_transient(tiledb.Array.delete_fragments, self.array_uri, stamp, stamp,
                            ctx=self.ctx, what="delete an interrupted fragment")  # fmt: skip
            logger.warning("%s: deleted the fragment of an interrupted write; ingesting it again",
                           name)  # fmt: skip
        return blocked

    def _ingest_file(
        self,
        path: Path,
        context: tuple[Path, ...] = (),
        *,
        stage_dir: str | Path | None = None,
        **options,
    ) -> tuple[str, int, dict]:
        """Ingest one file with a TileDB context of its own; return ``(name, points, entry)``.

        With *stage_dir* the file is first copied there in one sequential read
        and read from the copy, deleted afterwards: PDAL reading a PNOA LAZ
        from an NFS share got ~3 MB/s, a plain copy 22 MB/s. A new context per
        file frees TileDB's write buffers with it.
        """
        path = Path(path)
        writer = self.with_config()
        writer._schema_cache = self.schema
        writer._exists = True
        staged = Path(stage_dir) / uuid.uuid4().hex if stage_dir is not None else None
        try:
            source = path
            if staged is not None:  # own folder: the file keeps its name (the manifest key)
                staged.mkdir(parents=True)
                source = staged / path.name
                shutil.copyfile(path, source)
            n, entry = writer._ingest_tile(source, classification_context=context, **options)
        finally:
            if staged is not None:
                shutil.rmtree(staged, ignore_errors=True)
        return path.name, n, entry

    def ingest(
        self,
        laz_path: str | Path,
        chunk_size: int | None = None,
        classification_filter: list[int] | None = None,
        overwrite: bool = False,
        reproject_to: str | None = None,
        classification_config: ClassificationConfig | None = None,
        classification_workers: int | None = None,
    ) -> None:
        """
        Ingest a single LAZ tile into the TileDB array.

        If the file is already recorded as successfully ingested in the
        manifest, the call is a no-op.  Pass ``overwrite=True`` to force
        re-ingestion regardless of manifest state.

        Points are stored under their survey year (read from the LAZ file
        header), so the same spatial tile can be ingested multiple times from
        different survey years without collision.

        Parameters
        ----------
        laz_path:
            Path to the ``.laz`` file.
        chunk_size:
            Points per write batch.  Defaults to ``TileDBSchemaConfig.chunk_size``.
        classification_filter:
            Optional list of LAS classification codes to retain.
        overwrite:
            Re-ingest even if the file is already in the manifest as ``"ok"``.
        reproject_to:
            Target CRS for the stored points.  ``"auto"`` detects feet-based
            CRS and reprojects to the appropriate UTM zone; an explicit
            ``"EPSG:XXXX"`` string reprojects to that CRS; ``None`` (default)
            keeps the native CRS.
        classification_workers:
            Threads for the runs of the PTD tilt ensemble (default: the CPUs
            available to this process). The labels do not depend on it.
        """
        laz_path = Path(laz_path)
        filename = laz_path.name
        if classification_workers is None:
            classification_workers = _available_cpus()
        classification_config = classification_config or ClassificationConfig(enabled=False)
        if classification_config.active and classification_config.buffer > 0:
            logger.warning(
                "Classification buffer %.1f m has no neighboring files in ingest(); "
                "use ingest_many() for buffered classification",
                classification_config.buffer,
            )
        chunk_size = chunk_size or (self._schema_cfg.chunk_size if self._schema_cfg else 1_000_000)

        manifest = self.load_manifest()
        existing = manifest.get(filename, {})
        if (
            not overwrite
            and existing.get("status") == "ok"
            and classification_config.active
            and existing.get("classification_hash") != classification_config.fingerprint
        ):
            raise ValueError(
                f"{filename} was ingested with a different classification configuration; "
                "pass overwrite=True to rebuild the array"
            )
        if not overwrite and existing.get("status") == "ok":
            logger.info(
                "Already ingested %s — skipping (pass overwrite=True to force)",
                filename,
            )
            return
        if not overwrite and self._recover_interrupted(manifest, {filename}):
            raise ValueError(f"{filename}: an interrupted write left a fragment that cannot "
                             "be removed alone (see the log above)")  # fmt: skip

        # Read tile metadata once up front so the CRS is available before the
        # array is (re)created and is reused in _ingest_tile without a second
        # PDAL pass.
        tile = ALSTile(
            laz_path,
            classification_filter=classification_filter,
            reproject_to=reproject_to,
            classification_config=classification_config,
            classification_workers=classification_workers,
        )
        tile_crs = tile.target_crs

        if overwrite and self.array_exists():
            self.create(overwrite=True, crs=_keep_crs(tile_crs, self.stored_crs()))

        stored = self.stored_crs()

        try:
            total, entry = self._ingest_tile(
                laz_path,
                chunk_size,
                classification_filter,
                stored,
                _tile=tile,
                reproject_to=reproject_to,
                classification_config=classification_config,
            )
        except Exception as exc:
            self._save_manifest_entry(
                filename,
                {"status": "failed", "error": str(exc), "ts": datetime.now(UTC).isoformat()},
            )
            raise

        self._save_manifest_entry(filename, entry)
        logger.info(
            "Ingested %s — %s pts  |  year=%d  |  crs=%s  |  bbox=(%.0f, %.0f, %.0f, %.0f)",
            filename,
            f"{total:,}",
            entry["year"],
            _short_crs(entry["crs"]),
            *entry["bbox"],
        )

    def ingest_many(
        self,
        laz_paths: list[str | Path],
        chunk_size: int | None = None,
        classification_filter: list[int] | None = None,
        consolidate_every: int = 50,
        n_workers: int = 1,
        overwrite: bool = False,
        reproject_to: str | None = None,
        classification_config: ClassificationConfig | None = None,
        optimize: bool = False,
        classification_workers: int | None = None,
        consolidate: bool = True,
        parallel: str = "threads",
        stage_dir: str | Path | None = None,
    ) -> dict[str, int]:
        """
        Ingest a list of LAZ files, skipping already-ingested ones.

        Consolidates the array metadata every *consolidate_every* newly
        written tiles; ``optimize=True`` also merges the fragments at the end.
        Each file is recorded in the manifest as it finishes, so after an
        interruption the same call goes on where it stopped: a file whose
        write was interrupted has its fragment removed and is ingested again
        (never stored twice). Run one ingest per array at a time.

        Parameters
        ----------
        laz_paths:
            Ordered list of ``.laz`` file paths.
        chunk_size:
            Points per write batch.
        classification_filter:
            Optional LAS classification filter applied to every tile.
        consolidate_every:
            Consolidate and vacuum the array's metadata (commits, fragment
            metadata, manifest entries) after this many files.
        n_workers:
            Files ingested at once (default 1: one after the other), lowered
            to what fits in the memory available (about 0.3 GB + 45 times the
            largest LAZ file each, measured without classification). The
            manifest is written by the calling process only.
        overwrite:
            If ``True``, wipe the array and re-ingest all files from scratch,
            ignoring the manifest.  If ``False`` (default), files already
            marked ``"ok"`` in the manifest are skipped.
        consolidate:
            Consolidate the array metadata after each *consolidate_every*
            files. ``False`` when other processes write to the same array at
            the same time: consolidating while they write races with their
            commits; consolidate once they have all finished.
        optimize:
            Also merge the per-file fragments at the end (:meth:`optimize`).
            Off by default: with 100 fragments of 3 M points on a local disk
            it took longer than the ingest and 11 GB of memory, and reads
            were no faster afterwards.
        classification_workers:
            Threads per file for the runs of the PTD tilt ensemble (default:
            the CPUs available to this process divided by *n_workers*, so
            files and runs together do not oversubscribe the machine). The
            labels do not depend on it.
        parallel:
            ``"threads"`` (default) or ``"processes"``. Reading and preparing
            points holds Python's global lock, so threads level off (PNOA:
            1 thread 2.6, 4 threads 4.5 M points/s); processes scale with the
            cores. A process killed for lack of memory has its files retried
            with half the processes
            (:class:`~alsdb.utils.parallel.RetryingProcessPool`); a file that
            kills a process running alone is recorded as failed.
        stage_dir:
            Local folder each file is copied to before it is read, and
            deleted from afterwards: much faster when the files are on a
            network share (PNOA on NFS: PDAL read ~3 MB/s, a copy 22 MB/s).

        Returns
        -------
        dict
            ``{filename: n_points_written}`` for every path in *laz_paths*.
            Skipped files have value 0.
        """
        if parallel not in ("threads", "processes"):
            raise ValueError(f"parallel must be 'threads' or 'processes', not {parallel!r}")
        chunk_size = chunk_size or (self._schema_cfg.chunk_size if self._schema_cfg else 1_000_000)
        classification_config = classification_config or ClassificationConfig(enabled=False)
        laz_paths = [Path(p) for p in laz_paths]

        # Pre-load manifest; filter already-ingested files unless overwrite
        manifest = {} if overwrite else self.load_manifest()
        pending: list[Path] = []
        results: dict[str, int] = {}
        for p in laz_paths:
            existing = manifest.get(p.name, {})
            if (
                existing.get("status") == "ok"
                and classification_config.active
                and existing.get("classification_hash") != classification_config.fingerprint
            ):
                raise ValueError(
                    f"{p.name} was ingested with a different classification configuration; "
                    "pass overwrite=True to rebuild the array"
                )
            if existing.get("status") == "ok":
                logger.debug("Already ingested %s — skipping", p.name)
                results[p.name] = 0
            else:
                pending.append(p)
        blocked = (
            self._recover_interrupted(manifest, {p.name for p in pending}) if manifest else set()
        )
        for name in blocked:
            results[name] = 0
        pending = [p for p in pending if p.name not in blocked]

        n_skip = len(laz_paths) - len(pending)
        if n_skip:
            logger.info("Skipping %d already-ingested file(s)", n_skip)

        if not pending:
            logger.info("Nothing to ingest — all files already present in manifest")
            return results
        neighbors = _classification_neighbors(laz_paths, classification_config.buffer)

        # Ensure the array exists (or recreate it) before dispatching workers
        # so they never race on array creation.
        first_tile = ALSTile(
            pending[0],
            classification_filter=classification_filter,
            reproject_to=reproject_to,
            classification_config=classification_config,
        )
        first_crs = first_tile.target_crs
        if overwrite and self.array_exists():
            self.create(overwrite=True, crs=_keep_crs(first_crs, self.stored_crs()))
        elif not self.array_exists():
            self.create(crs=first_crs)

        n_workers = _ingest_workers(n_workers, pending)
        if classification_workers is None:
            classification_workers = max(1, _available_cpus() // n_workers)
        options = {
            "chunk_size": chunk_size,
            "classification_filter": classification_filter,
            "stored_crs": self.stored_crs(),
            "reproject_to": reproject_to,
            "classification_config": classification_config,
            "classification_workers": classification_workers,
            "stage_dir": stage_dir,
        }
        newly_written = 0
        n_pending = len(pending)
        # ~20 progress lines regardless of file count; at least every 50 files
        progress_every = max(1, min(50, n_pending // 20))

        logger.info(
            "Ingesting %d file(s) → %s  [%s=%d, consolidate_every=%d]",
            n_pending,
            self.array_uri,
            parallel,
            n_workers,
            consolidate_every,
        )

        # Progress counters, updated by the main thread only
        _completed = 0
        _total_pts = 0
        _t0 = time.monotonic()

        pool = None
        if parallel == "processes" and n_workers > 1:
            from alsdb.utils.parallel import RetryingProcessPool

            pool = RetryingProcessPool(
                n_workers,
                initializer=_init_ingest_worker,
                initargs_for=lambda n: (
                    self,
                    options,
                    logging.getLogger("alsdb").getEffectiveLevel(),
                ),
                describe=lambda item: Path(item[0]).name,
            )

        def finished(batch):
            """Yield ``(path, future)`` as the files of *batch* finish."""
            if pool is not None:
                items = [(p, neighbors[p]) for p in batch]
                for item, future in pool.map_unordered(_ingest_in_worker, items, give_up=True):
                    yield item[0], future
                return
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(self._ingest_file, p, neighbors[p], **options): p
                           for p in batch}  # fmt: skip
                for future in as_completed(futures):
                    yield futures[future], future

        # Process in batches so consolidation only runs after all workers in a
        # batch have finished — avoids the race where consolidate() tries to
        # access .wrt commit files that concurrent writers are still using.
        try:
            for batch_start in range(0, n_pending, consolidate_every):
                batch = pending[batch_start : batch_start + consolidate_every]
                for path, future in finished(batch):
                    filename = path.name
                    try:
                        _, n, entry = future.result()
                        manifest[filename] = entry
                        results[filename] = n
                        if n > 0:
                            newly_written += 1
                    except Exception as exc:  # noqa: BLE001 - one bad file must not abort the whole batch
                        logger.error("Failed to ingest %s: %s", filename, exc)
                        manifest[filename] = {
                            "status": "failed",
                            "error": str(exc)[:1000],
                            "ts": datetime.now(UTC).isoformat(),
                        }
                        results[filename] = 0

                    _completed += 1
                    _total_pts += results[filename]

                    if _completed % progress_every == 0 or _completed == n_pending:
                        elapsed = time.monotonic() - _t0
                        rate = _total_pts / elapsed if elapsed > 0 else 0
                        eta = (n_pending - _completed) * elapsed / _completed
                        logger.info(
                            "  [%d/%d] %5.1f%%  |  %.2f B pts  |  %5.1f M pts/s  |  ETA ~%.0f min",
                            _completed,
                            n_pending,
                            100.0 * _completed / n_pending,
                            _total_pts / 1e9,
                            rate / 1e6,
                            eta / 60,
                        )

                    # Record every tile as it finishes so progress survives crashes
                    self._save_manifest_entry(filename, manifest[filename])

                # All workers in this batch are done.
                # Consolidate only metadata — fast, near-zero memory. "array_meta"
                # merges the per-file manifest entries, so opening the array stays
                # quick. Fragment data consolidation is deferred to the end.
                if newly_written > 0 and consolidate:
                    for meta_mode in ("commits", "fragment_meta", "array_meta"):
                        try:
                            self.consolidate(mode=meta_mode)
                        except Exception as exc:  # noqa: BLE001 - best-effort cleanup, never fatal
                            logger.debug("Metadata consolidation (%s) skipped: %s", meta_mode, exc)
        finally:
            if pool is not None:
                pool.close()

        elapsed_total = time.monotonic() - _t0
        n_failed = sum(1 for p in pending if manifest.get(p.name, {}).get("status") == "failed")
        logger.info(
            "Ingestion done: %d/%d files  |  %.2f B pts  |  avg %.1f M pts/s  |  %.1f min%s",
            newly_written,
            n_pending,
            _total_pts / 1e9,
            (_total_pts / elapsed_total / 1e6) if elapsed_total > 0 else 0,
            elapsed_total / 60,
            f"  |  {n_failed} FAILED" if n_failed else "",
        )

        if newly_written > 0 and optimize:
            self.optimize()
        return results

    def optimize(self, memory_budget: int = 8_000_000_000, max_passes: int = 200) -> int:
        """Merge fragments into fewer, larger ones; return the number left.

        Iterative compaction: each pass merges at most 50 fragments of similar
        size, and passes repeat until the count stops falling, so memory stays
        bounded (*memory_budget* per pass) even with thousands of fragments.
        Optional: reading works without it, and on a local disk 100 fragments
        read as fast as one (products are identical either way). It may help
        with many more fragments or on object storage, which is untested.
        """
        logger.info("Starting iterative fragment compaction…")
        prev = None
        for pass_num in range(1, max_passes + 1):
            n_frags = self.fragment_count()
            if n_frags <= 1 or (prev is not None and n_frags >= prev):
                break
            prev = n_frags
            logger.info("  Compaction pass %d: %d fragments remaining", pass_num, n_frags)
            self.consolidate(
                mode="fragments",
                fragment_size=100_000_000,
                memory_budget=memory_budget,
                step_max_frags=50,
                step_size_ratio=0.5,
            )
        final_frags = self.fragment_count()
        logger.info("Compaction complete: %d fragment(s) remaining", final_frags)
        return final_frags
