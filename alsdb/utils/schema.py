# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""TileDB schema definitions and compression filters for ALS points."""

from dataclasses import dataclass

import numpy as np
import tiledb

# X, Y, and Year are dimensions; these fields are stored as attributes.
LAS_ATTRIBUTES: dict[str, type] = {
    "Z": np.float64,
    "Intensity": np.uint16,
    "ReturnNumber": np.uint8,
    "NumberOfReturns": np.uint8,
    "ScanDirectionFlag": np.uint8,
    "EdgeOfFlightLine": np.uint8,
    "Classification": np.uint8,
    "ScanAngleRank": np.int8,
    "UserData": np.uint8,
    "PointSourceId": np.uint16,
    "Red": np.uint16,
    "Green": np.uint16,
    "Blue": np.uint16,
    "GpsTime": np.float64,
    "Synthetic": np.uint8,
    "KeyPoint": np.uint8,
    "Withheld": np.uint8,
    "Overlap": np.uint8,
}

# Type-specific decorrelation before ZSTD-9 saves 15--35% over plain ZSTD-9.

# Double-delta does not accept float64, so coordinates use byte shuffle.
_FILTERS_COORD = tiledb.FilterList(
    [
        tiledb.ByteShuffleFilter(),
        tiledb.ZstdFilter(level=9),
    ]
)

# Integer coordinate (Year) — double-delta is ideal for a near-constant integer
# dimension (differences between consecutive year values are tiny).
_FILTERS_YEAR = tiledb.FilterList(
    [
        tiledb.DoubleDeltaFilter(),
        tiledb.ZstdFilter(level=9),
    ]
)

# Floating-point attributes (Z, GpsTime) — not sorted, so byte-shuffle
# groups the mantissa/exponent bytes before ZSTD.
_FILTERS_FLOAT = tiledb.FilterList(
    [
        tiledb.ByteShuffleFilter(),
        tiledb.ZstdFilter(level=9),
    ]
)

# Integer attributes with values that rarely use the full bit width
# (Intensity uint16, PointSourceId uint16, ReturnNumber uint8, …).
_FILTERS_INT = tiledb.FilterList(
    [
        tiledb.BitWidthReductionFilter(),
        tiledb.ZstdFilter(level=9),
    ]
)

# Fallback for any attribute type not covered above.
_FILTERS_DEFAULT = tiledb.FilterList([tiledb.ZstdFilter(level=9)])

# Projected-coordinate domains, including a generous global fallback.
_CRS_DOMAINS: dict[str, dict] = {
    # ETRS89 / UTM Zone 30N — Iberian Peninsula (PNOA)
    "EPSG:25830": {
        "domain_min_x": 100_000,
        "domain_max_x": 900_000,
        "domain_min_y": 3_000_000,
        "domain_max_y": 9_999_900,
    },
    # RD New — Netherlands (AHN)
    "EPSG:28992": {
        "domain_min_x": -7_000,
        "domain_max_x": 300_000,
        "domain_min_y": 289_000,
        "domain_max_y": 629_000,
    },
    # Lambert 93 — France (IGN)
    "EPSG:2154": {
        "domain_min_x": 99_000,
        "domain_max_x": 1_242_000,
        "domain_min_y": 6_049_000,
        "domain_max_y": 7_111_000,
    },
    # British National Grid — UK (EA)
    "EPSG:27700": {
        "domain_min_x": -100_000,
        "domain_max_x": 700_000,
        "domain_min_y": 0,
        "domain_max_y": 1_300_000,
    },
    # Global fallback — covers any projected CRS in metres (UTM, Mercator,
    # national grids, etc.).  Values are set to ±20 000 km, which safely
    # includes the most extreme projected coordinates on Earth.
    "_global": {
        "domain_min_x": -20_000_000,
        "domain_max_x": 20_000_000,
        "domain_min_y": -20_000_000,
        "domain_max_y": 20_000_000,
    },
}


@dataclass
class TileDBSchemaConfig:
    """
    Schema and domain configuration for the ALS TileDB array.

    Rather than constructing this directly, prefer the factory methods:

    * :meth:`for_crs` — sensible defaults for a known CRS.
    * :meth:`from_bbox` — auto-sized domain around a known bounding box.
    """

    tile_extent_x: float = 500.0
    tile_extent_y: float = 500.0
    domain_min_x: float = -20_000_000.0
    domain_max_x: float = 20_000_000.0
    domain_min_y: float = -20_000_000.0
    domain_max_y: float = 20_000_000.0
    year_min: int = 2000
    year_max: int = 2100
    chunk_size: int = 1_000_000
    # Storage layout of new arrays. Writing a tile is dominated by ordering its
    # coordinates: Hilbert order with 100,000 points per data tile halved the
    # write time of an 11 M point tile against TileDB's defaults (row-major,
    # capacity 10,000), with a 10 % smaller array and the same read time.
    # Rasters, metrics and profiles are bit-identical from either layout;
    # waveform energy sums (cover, canopy and ground energy) differ in the
    # last bit (1e-15 relative), as they add the points in stored order.
    cell_order: str = "hilbert"
    capacity: int = 100_000
    # Point fields stored as attributes (None: every field of LAS_ATTRIBUTES).
    # Fields left out read back as zeros. alsdb's products read none of
    # GpsTime, PointSourceId, Red, Green, Blue, UserData, KeyPoint, Synthetic,
    # ScanDirectionFlag or EdgeOfFlightLine; on 1.4 PNOA tiles GpsTime and RGB
    # are 5-6 of the ~21 bytes per point.
    attributes: tuple[str, ...] | None = None
    # Store Z as integers of this step (m) instead of float64 (TileDB
    # FloatScaleFilter, offset 0, 4 bytes). Exact when every Z is a multiple of
    # the step, as LAS coordinates are (scale 0.01 or 0.001 m): 0.001 halved
    # to quartered Z's bytes on PNOA tiles (4.6-5.5 -> 1.3-1.9 bytes/point).
    z_scale: float | None = None
    # Store X and Y as integers of this step (m) instead of float64 (4 bytes
    # each), counted from *xy_offset* (default: the domain's minimum corner).
    # Exact when every coordinate is a whole number of steps from the offset,
    # as LAS coordinates are (n * scale + offset) when the step is the file's
    # scale and the offsets differ by whole steps; bit-identical when they are
    # equal. On 304 M Brazil points (scale 0.01, offset 0) the trimmed schema
    # went from 7.3 to 4.9 bytes/point, the size of the LAZ, at the same read
    # speed. Writes refuse coordinates off this grid instead of rounding them.
    xy_scale: float | None = None
    xy_offset: tuple[float, float] | None = None

    @classmethod
    def for_crs(cls, crs: str, **kwargs) -> "TileDBSchemaConfig":
        """
        Return a config with domain bounds appropriate for *crs*.

        Falls back to the generic UTM domain for unknown CRS codes.

        Parameters
        ----------
        crs:
            CRS string, e.g. ``"EPSG:25830"``.
        **kwargs:
            Override any field (e.g. ``chunk_size=500_000``).
        """
        domain = _CRS_DOMAINS.get(crs, _CRS_DOMAINS["_global"])
        return cls(**{**domain, **kwargs})

    @classmethod
    def from_bbox(
        cls,
        bbox: tuple[float, float, float, float],
        padding: float = 50_000.0,
        **kwargs,
    ) -> "TileDBSchemaConfig":
        """
        Return a config whose domain is derived from *bbox* plus *padding*.

        Useful when you want the array domain to be tight around the actual
        data extent rather than a pre-defined CRS envelope.

        Parameters
        ----------
        bbox:
            ``(min_x, min_y, max_x, max_y)`` in metres.
        padding:
            Extra margin added on all sides (default 50 km).
        **kwargs:
            Override any other field.
        """
        min_x, min_y, max_x, max_y = bbox
        return cls(
            domain_min_x=min_x - padding,
            domain_max_x=max_x + padding,
            domain_min_y=min_y - padding,
            domain_max_y=max_y + padding,
            **kwargs,
        )


def create_schema(cfg: TileDBSchemaConfig) -> tiledb.ArraySchema:
    """
    Build a sparse TileDB array schema for LAS point-cloud data.

    Parameters
    ----------
    cfg:
        Domain and tiling configuration.

    Returns
    -------
    tiledb.ArraySchema
        A sparse 3-D schema with X/Y/Year dimensions and one attribute per LAS
        field.  The Year dimension separates repeated surveys of the same tile
        (e.g. 2019 vs 2021 flights).  All attributes and coordinates use
        ZSTD-9 compression.  ``allows_duplicates=True`` accommodates multiple
        returns at the same XY within a single survey.  Points are stored in
        ``cfg.cell_order`` with ``cfg.capacity`` points per data tile.
    """
    # Float attributes that benefit from byte-shuffle before ZSTD.
    _float_attrs = {"Z", "GpsTime"}
    # Integer attributes that rarely saturate their bit width.
    _int_attrs = {
        "Intensity",
        "PointSourceId",
        "ReturnNumber",
        "NumberOfReturns",
        "ScanDirectionFlag",
        "EdgeOfFlightLine",
        "Classification",
        "ScanAngleRank",
        "UserData",
        "Red",
        "Green",
        "Blue",
        "Synthetic",
        "KeyPoint",
        "Withheld",
        "Overlap",
    }

    def _attr_filters(name: str) -> tiledb.FilterList:
        if name in _float_attrs:
            return _FILTERS_FLOAT
        if name in _int_attrs:
            return _FILTERS_INT
        return _FILTERS_DEFAULT

    def coord_filters(lo, hi, offset):
        if cfg.xy_scale is None:
            return _FILTERS_COORD  # ByteShuffle → Zstd (float64 compatible)
        if not (np.isfinite(cfg.xy_scale) and cfg.xy_scale > 0):
            raise ValueError("xy_scale must be finite and positive")
        steps = max(abs(lo - offset), abs(hi - offset)) / cfg.xy_scale
        if steps >= 2**31:
            raise ValueError(
                f"domain [{lo}, {hi}] spans {steps:.3g} steps of {cfg.xy_scale} from {offset}: "
                "more than 32-bit integers hold; narrow the domain or set xy_offset inside it"
            )
        return tiledb.FilterList([tiledb.FloatScaleFilter(cfg.xy_scale, offset, 4),
                                  tiledb.ByteShuffleFilter(), tiledb.ZstdFilter(level=9)])  # fmt: skip

    offset_x, offset_y = cfg.xy_offset or (cfg.domain_min_x, cfg.domain_min_y)
    domain = tiledb.Domain(
        tiledb.Dim(
            name="X",
            domain=(cfg.domain_min_x, cfg.domain_max_x),
            tile=cfg.tile_extent_x,
            dtype=np.float64,
            filters=coord_filters(cfg.domain_min_x, cfg.domain_max_x, offset_x),
        ),
        tiledb.Dim(
            name="Y",
            domain=(cfg.domain_min_y, cfg.domain_max_y),
            tile=cfg.tile_extent_y,
            dtype=np.float64,
            filters=coord_filters(cfg.domain_min_y, cfg.domain_max_y, offset_y),
        ),
        tiledb.Dim(
            name="Year",
            domain=(cfg.year_min, cfg.year_max),
            tile=1,
            dtype=np.int16,
            filters=_FILTERS_YEAR,  # DoubleDelta → Zstd (int16 compatible)
        ),
    )
    names = list(LAS_ATTRIBUTES) if cfg.attributes is None else list(dict.fromkeys(cfg.attributes))
    unknown = set(names) - LAS_ATTRIBUTES.keys()
    if unknown:
        raise ValueError(f"Unknown LAS attributes: {sorted(unknown)}")
    if "Z" not in names:
        raise ValueError("The schema must store Z")
    if cfg.z_scale is not None and not (np.isfinite(cfg.z_scale) and cfg.z_scale > 0):
        raise ValueError("z_scale must be finite and positive")

    def filters(name):
        if name == "Z" and cfg.z_scale is not None:
            return tiledb.FilterList([tiledb.FloatScaleFilter(cfg.z_scale, 0.0, 4),
                                      tiledb.ByteShuffleFilter(), tiledb.ZstdFilter(level=9)])  # fmt: skip
        return _attr_filters(name)

    attrs = [
        tiledb.Attr(name=name, dtype=LAS_ATTRIBUTES[name], filters=filters(name)) for name in names
    ]
    return tiledb.ArraySchema(
        domain=domain,
        attrs=attrs,
        sparse=True,
        allows_duplicates=True,
        cell_order=cfg.cell_order,
        capacity=cfg.capacity,
    )


def scale_grids(schema: tiledb.ArraySchema) -> dict[str, tuple[float, float]]:
    """``{field: (step, offset)}`` of the dimensions and attributes stored as scaled integers."""
    grids = {}
    fields = [schema.domain.dim(i) for i in range(schema.domain.ndim)]
    fields += [schema.attr(i) for i in range(schema.nattr)]
    for field in fields:
        for f in field.filters:
            if isinstance(f, tiledb.FloatScaleFilter):
                grids[field.name] = (float(f.factor), float(f.offset))
    return grids


def check_on_grid(name: str, values: np.ndarray, step: float, offset: float) -> None:
    """Raise if *values* are not whole numbers of *step* from *offset*.

    A scaled field rounds every value to its grid: a coordinate off it would be
    stored moved by up to half a step, silently. A deviation up to a thousandth
    of a step is float noise in ``n * step + offset`` and passes.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return
    deviation = np.abs(np.round((values - offset) / step) * step + offset - values)
    worst = float(deviation.max())
    if worst > step * 1e-3:
        raise ValueError(
            f"{name}: {int((deviation > step * 1e-3).sum())} values are not whole steps of {step} "
            f"from {offset} (up to {worst:.3g} off); the array would round them: store them in an "
            "array with a matching scale (the LAS file's scale and offset)"
        )
