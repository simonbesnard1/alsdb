"""Shared buffered workers, provenance and restart handling for surface products."""

import logging
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from alsdb.methods._grid import GridSpec
from alsdb.methods._surface import (
    QUALITY_FLAGS,
    CHMConfig,
    clean_points,
    provenance_settings,
    reconstruct_chm,
    surface_mask,
)
from alsdb.methods._terrain import TerrainModel, normalize_points
from alsdb.products._tiling import (
    _filter_ground_outliers,
    _require_year,
    array_crs,
    array_data_bbox,
    check_bbox_overlap,
    check_year_exists,
    query_to_array,
    run_tiled,
)

CHM_VARIABLES = (
    "chm",
    "chm_quality",
    "chm_canopy_count",
    "chm_ground_count",
    "chm_ground_distance",
    "chm_terrain_slope",
    "chm_pulse_density",
    "chm_scan_angle",
)


logger = logging.getLogger(__name__)


def input_revision(provider, year=None):
    """Fingerprint the input of a product run; a change invalidates reuse.

    With *year*, and an alsdb array that records what it holds, only the
    points of that year count (:meth:`ALSDatabase.data_revision`): ingesting
    another survey year into the same array, or consolidating its fragments,
    leaves the products of *year* valid. Otherwise all fragments are
    fingerprinted by name: a fragment name holds its write timestamps and a
    unique ID, so it changes when fragments are written, consolidated or
    vacuumed, and not when only fragment metadata or commits are consolidated.
    The names come from one listing of ``__fragments`` (1,000 names per S3
    request): ``tiledb.array_fragments`` reads every fragment's metadata, which
    on S3 took 546 s for 63,118 fragments (8 s for the listing) and, run by
    every job of a cluster product run, sent millions of requests (HTTP 429).
    """
    if year is not None and hasattr(provider, "data_revision"):
        revision = provider.data_revision(int(year))
        if revision is not None:
            return f"year {int(year)}: {revision}"
    import hashlib
    import json

    import tiledb

    folder = provider.array_uri.rstrip("/") + "/__fragments"
    vfs = tiledb.VFS(ctx=provider.ctx)
    if vfs.is_dir(folder):
        records = sorted(uri.rstrip("/").rsplit("/", 1)[-1] for uri in vfs.ls(folder))
    else:  # array format older than 12: fragments next to the schema
        fragments = tiledb.array_fragments(provider.array_uri, ctx=provider.ctx)
        records = sorted(zip(fragments.uri, fragments.timestamp_range, fragments.cell_num))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def software_versions():
    versions = {}
    for name in ("alsdb", "numpy", "scipy", "pdal", "zarr", "tiledb"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "unknown"
    # 3: ground returns in the CHM surface, pitfree edge trimming, class 9 ground.
    # 4: triangulation and highest-point thinning independent of point order.
    versions["surface_algorithm"] = "4"
    return versions


def backend_versions(config):
    if config.method == "spikefree":
        from alsdb.methods.spikefree import require_backend

        return {"native_spikefree": require_backend().algorithm_version}
    if config.method == "lastools":
        from alsdb.benchmark.lastools import executable_version

        return {"lastools": executable_version(config.lastools_executable)}
    return {}


def _crop(data, outer, inner, resolution):
    r0 = round((outer[3] - inner[3]) / resolution)
    c0 = round((inner[0] - outer[0]) / resolution)
    ny, nx = GridSpec.from_bbox(inner, resolution).shape
    return data[r0 : r0 + ny, c0 : c0 + nx]


def surface_tile(arr, bbox, resolution, config, *, prepared=None, diagnostics=True):
    """Include enough raster halo for every eligible bounded hole and its rim."""
    halo = (config.fill_max_cells + 1) * resolution if config.pit_fill else 0.0
    x0, y0, x1, y1 = bbox
    outer = (x0 - halo, y0 - halo, x1 + halo, y1 + halo)
    result = reconstruct_chm(
        arr, outer, resolution, config, prepared=prepared, diagnostics=diagnostics
    )
    return {name: _crop(data, outer, bbox, resolution) for name, data in result.items()}


def _worker(
    provider,
    query_bbox,
    crop_bbox,
    store,
    tile_index,
    *,
    resolution,
    year,
    products,
    config,
    dtm_method,
    exclude_classes,
    quality,
    ground_outlier_removal,
):
    from alsdb.methods.rasterise import _rasterise

    attributes = ("Z", "Classification", "ReturnNumber", "Withheld")
    if "chm" in products and config.method in ("spikefree", "lastools"):
        attributes += ("NumberOfReturns", "GpsTime", "PointSourceId")
    if "chm" in products and quality:
        attributes += ("ScanAngleRank",)
    arr = clean_points(
        query_to_array(provider, query_bbox, year=year, attributes=attributes), drop_noise=False
    )
    if ground_outlier_removal:
        arr = _filter_ground_outliers(arr)
    grid = GridSpec.from_bbox(crop_bbox, resolution)
    x0, y0, x1, y1 = crop_bbox
    own = (arr["X"] >= x0) & (arr["X"] < x1) & (arr["Y"] > y0) & (arr["Y"] <= y1)

    def binned(points, statistic):
        if not len(points):
            return np.full(grid.shape, np.nan, np.float32)
        y = np.minimum(np.nextafter(points["Y"], -np.inf), y1)
        return _rasterise(points["X"], y, points["Z"], crop_bbox, resolution, statistic)

    is_ground = np.isin(arr["Classification"], config.ground_classes)
    prepared = cleaned = None
    if "chm" in products:
        cleaned = clean_points(arr)
        # Only surface candidates get a height (the TIN lookup is costly), and
        # no nearest-ground distance: nothing reads it per point.
        prepared = normalize_points(
            cleaned[surface_mask(cleaned, config)],
            max_distance=config.max_ground_distance,
            extrapolate=config.ground_extrapolation,
            model=TerrainModel(cleaned[np.isin(cleaned["Classification"], config.ground_classes)]),
            distances=False,
        )
    if "dtm" in products:
        terrain = prepared[1] if prepared is not None else TerrainModel(arr[is_ground])
        if dtm_method == "min":
            data = binned(arr[own & is_ground], "min")
        else:
            gx, gy = grid.centers()
            data, _, _ = terrain.evaluate(
                np.column_stack((gx.ravel(), gy.ravel())),
                method=dtm_method,
                max_distance=config.max_ground_distance,
                extrapolate=config.ground_extrapolation,
                distances=False,
            )
            data = data.reshape(grid.shape).astype(np.float32)
        store.write_tile("dtm", resolution, year, data, crop_bbox)
    if "dsm" in products:
        mask = own & ~np.isin(arr["Classification"], exclude_classes)
        if config.first_returns_only:
            mask &= arr["ReturnNumber"] == 1
        store.write_tile("dsm", resolution, year, binned(arr[mask], "max"), crop_bbox)
    if "chm" in products:
        result = surface_tile(
            cleaned, crop_bbox, resolution, config, prepared=prepared, diagnostics=quality
        )
        for name, data in result.items():
            if name == "chm" or quality:
                store.write_tile(name, resolution, year, data, crop_bbox)
    # Only after every write for this tile succeeded, so a crash mid-tile
    # leaves it unmarked and a resumed run redoes it.
    for product in products:
        store.mark_tile_complete(product, resolution, year, tile_index)


def compute_products(provider, store, products, options):
    """Run the shared orchestration for CHM, DTM, and DSM products."""
    from alsdb.products.chm import _validate_grid_alignment

    resolution, year = options["resolution"], options["year"]
    tile_size = options.get("tile_size", 500.0)
    _require_year(year)
    _validate_grid_alignment(tile_size, resolution)
    config = CHMConfig.from_options(options)
    dtm_method = options.get("dtm_method", "tin")
    if dtm_method not in ("tin", "idw", "min"):
        raise ValueError("dtm_method must be 'tin', 'idw', or 'min'")
    backend = backend_versions(config) if "chm" in products else {}
    bbox = options.get("bbox")
    if bbox is not None and not check_bbox_overlap(bbox, provider):
        return
    if not check_year_exists(year, provider):
        return
    grid = GridSpec.from_bbox(bbox if bbox is not None else array_data_bbox(provider), resolution)
    bbox = grid.bbox
    buffer = options.get("tile_buffer", 50.0) if ("dtm" in products or "chm" in products) else 0.0
    halo = (
        (config.fill_max_cells + 1) * resolution if config.pit_fill and "chm" in products else 0.0
    )
    coordination = options.get("coordination", "local")
    if coordination not in ("local", "register", "worker", "finish"):
        raise ValueError("coordination must be 'local', 'register', 'worker' or 'finish'")
    tile_indices = options.get("tile_indices")
    if tile_indices is not None:
        if coordination not in ("local", "worker"):
            raise ValueError("tile_indices go with coordination='local' or 'worker'")
        tile_indices = sorted({int(i) for i in tile_indices})
        tiles = [grid.tile(i, tile_size, buffer + halo) for i in tile_indices]
    elif coordination == "worker":
        raise ValueError("coordination='worker' needs tile_indices")
    else:
        tiles = list(grid.tiles(tile_size, buffer + halo)) if coordination == "local" else []
    quality = options.get("quality", True)
    clean_ground = options.get("ground_outlier_removal", True)
    exclude = options.get("dsm_exclude_classes", options.get("exclude_classes", (7, 18)))
    revision = input_revision(provider, year)
    base = {
        "bbox": list(bbox),
        "resolution": resolution,
        "tile_size": tile_size,
        "tile_buffer": buffer,
        "source": str(provider.array_uri),
        "source_version": options.get("source_version"),
        "source_revision": revision,
        "ground_outlier_removal": clean_ground,
        "software": software_versions(),
    }
    configurations = {}
    for product in products:
        settings = (
            provenance_settings(config)
            if product == "chm"
            else {
                "method": dtm_method,
                "ground_classes": list(config.ground_classes),
                "max_ground_distance": config.max_ground_distance,
                "ground_extrapolation": config.ground_extrapolation,
            }
            if product == "dtm"
            else {"first_returns_only": config.first_returns_only, "exclude_classes": list(exclude)}
        )
        configurations[product] = dict(
            base,
            settings=settings,
            quality=quality if product == "chm" else False,
            # 2: pulse density and scan angle layers and flags (Fischer et al. 2024).
            **({"quality_layers": 2} if product == "chm" and quality else {}),
            backend=backend if product == "chm" else {},
        )
    reregister = set()
    if coordination in ("worker", "finish"):
        _coordinated(store, products, resolution, year, configurations, coordination)
        if coordination == "finish":
            names = [
                n for p in products for n in (CHM_VARIABLES if p == "chm" and quality else (p,))
            ]
            store.record_data_years([(_res_key(resolution), n, int(year)) for n in names])
            for product in products:
                store.finish_run(product, resolution, year)
            return
        needed = list(products)
    else:
        needed = []
        for p in products:
            try:
                complete = store.check_run(
                    p,
                    resolution,
                    year,
                    configurations[p],
                    overwrite=options.get("overwrite", False),
                )
            except ValueError:
                # Registering again after the input or settings changed: a run
                # that never finished (e.g. registered while the array was
                # still being ingested) is replaced; a completed one is kept
                # unless overwrite=True.
                if (
                    coordination != "register"
                    or _run_status(store, p, resolution, year) == "complete"
                ):
                    raise
                reregister.add(p)
                complete = False
            if not complete:
                needed.append(p)
    if not needed:
        return
    crs = array_crs(provider)
    # check_run already refused a mismatched configuration (without
    # overwrite), so a surviving non-complete record here is an interrupted
    # or failed attempt of this exact run: resume it instead of redoing tiles.
    resume = not options.get("overwrite", False)
    skip = None
    written = []
    for product in needed:
        names = CHM_VARIABLES if product == "chm" and quality else (product,)
        written.extend(names)
        if coordination == "worker":  # registered: only skip what this run already wrote
            done = store.completed_tiles(product, resolution, year)
            skip = done if skip is None else skip & done
            continue
        for name in names:
            store.ensure_group(name, resolution, bbox, crs, tile_size)
        if product == "chm" and quality:
            from alsdb.storage.zarr_store import _res_str

            store._root[_res_str(resolution)]["chm_quality"].attrs["flag_masks"] = QUALITY_FLAGS
        # Clear old diagnostics even when quality has been disabled for this run.
        resumed = store.begin_run(
            product,
            resolution,
            year,
            configurations[product],
            CHM_VARIABLES if product == "chm" else names,
            resume=resume and product not in reregister,
        )
        # A tile is skippable only if every product being computed finished it.
        done = store.completed_tiles(product, resolution, year) if resumed else set()
        skip = done if skip is None else skip & done
    if coordination == "worker":
        # Chunks and tile markers only: shapes, time axis and attributes were
        # set by the registering call and stay untouched, so jobs on other
        # nodes can write side by side.
        store._in_worker = True
    else:
        # Size the arrays for this year now, so tile workers only write chunks.
        store.prepare_tile_writes(written, resolution, year)
        if coordination == "register":  # data_years are set by coordination="finish"
            return
    try:
        run_tiled(
            _worker,
            provider,
            tiles,
            store,
            options.get("n_workers", 1),
            indices=tile_indices,
            skip=skip or frozenset(),
            parallel=options.get("parallel", "threads"),
            resolution=resolution,
            year=year,
            products=needed,
            config=config,
            dtm_method=dtm_method,
            exclude_classes=exclude,
            quality=quality,
            ground_outlier_removal=clean_ground,
        )
        logger.info("tiles done; checking that the input fragments did not change")
        if input_revision(provider, year) != revision:
            raise RuntimeError("Input fragments changed during processing; rerun on stable input")
    except Exception:
        if coordination == "local":  # a failed worker job leaves the shared run running
            for product in needed:
                store.finish_run(product, resolution, year, failed=True)
        raise
    if coordination == "local":
        for product in needed:
            store.finish_run(product, resolution, year)


def _run_status(store, product, resolution, year):
    """Status of the recorded run of *product* / *year*, or None."""
    try:
        records = store._root[_res_key(resolution)][product].attrs.get("processing_runs", {})
    except KeyError:
        return None
    return (records.get(str(year)) or {}).get("status")


def _res_key(resolution):
    from alsdb.storage.zarr_store import _res_str

    return _res_str(resolution)


def _coordinated(store, products, resolution, year, configurations, coordination):
    """Check that a registered run with these settings exists."""
    import hashlib
    import json

    for product in products:
        configuration = json.loads(
            json.dumps(configurations[product], sort_keys=True, allow_nan=False)
        )
        fingerprint = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        try:
            record = (
                store._root[_res_key(resolution)][product]
                .attrs.get("processing_runs", {})
                .get(str(year))
            )
        except KeyError:
            record = None
        if not record or record.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"{product} {year}: no registered run with these settings; call with "
                "coordination='register' first (same bbox and settings)"
            )
