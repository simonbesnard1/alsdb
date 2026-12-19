# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""Parse spatial and acquisition metadata from ALS tile filenames."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from alsdb.utils.constants import PNOA_TILE_SIZE_M

logger = logging.getLogger(__name__)
_WARNED_NO_CRS = False  # the missing-CRS warning is logged once per process

# ---------------------------------------------------------------------------
# Protocol — the interface every tile-name implementation must satisfy
# ---------------------------------------------------------------------------


@runtime_checkable
class TileNameBase(Protocol):
    """
    Structural interface for tile-name objects.

    Any class that exposes ``year``, ``bbox_native``, and ``crs`` satisfies
    this protocol — no explicit inheritance required.
    """

    @property
    def year(self) -> int:
        """Acquisition year (e.g. 2021)."""
        ...

    @property
    def bbox_native(self) -> tuple[float, float, float, float]:
        """``(min_x, min_y, max_x, max_y)`` in the file's native CRS (metres)."""
        ...

    @property
    def crs(self) -> str:
        """CRS as an EPSG string, e.g. ``"EPSG:25830"``."""
        ...


# ---------------------------------------------------------------------------
# PNOA Spain
# ---------------------------------------------------------------------------

PNOA_FILENAME_PATTERN = re.compile(
    r"PNOA"
    r"_(?P<year>\d{4})"
    r"_(?P<region>[A-Za-z0-9]+-[A-Za-z0-9]+)"
    r"_(?P<tile_x_km>\d+)-(?P<tile_y_km>\d+)"
    r"_(?P<product>.+?)"
    r"\.laz$",
    re.IGNORECASE,
)

_PNOA_CRS = "EPSG:25830"


@dataclass(frozen=True)
class PNOATileName:
    """
    Metadata derived from a PNOA LAZ tile filename.

    Satisfies :class:`TileNameBase` via structural (Protocol) subtyping.
    """

    year: int
    region: str
    tile_x_km: int
    tile_y_km: int
    product: str

    @property
    def bbox_native(self) -> tuple[float, float, float, float]:
        """``(min_x, min_y, max_x, max_y)`` in ETRS89 / UTM Zone 30N (m)."""
        min_x = float(self.tile_x_km * 1000)
        max_x = min_x + PNOA_TILE_SIZE_M
        max_y = float(self.tile_y_km * 1000)
        min_y = max_y - PNOA_TILE_SIZE_M
        return (min_x, min_y, max_x, max_y)

    @property
    def crs(self) -> str:
        """Return the fixed CRS used by PNOA tiles."""
        return _PNOA_CRS


def parse_tile_filename(filename: str | Path) -> PNOATileName:
    """
    Parse a PNOA LAZ filename and return a :class:`PNOATileName`.

    Raises
    ------
    ValueError
        If the filename does not match the PNOA naming convention.
    """
    stem = Path(filename).name
    match = PNOA_FILENAME_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"Filename {stem!r} does not match the expected PNOA pattern.")
    return PNOATileName(
        year=int(match.group("year")),
        region=match.group("region"),
        tile_x_km=int(match.group("tile_x_km")),
        tile_y_km=int(match.group("tile_y_km")),
        product=match.group("product"),
    )


# ---------------------------------------------------------------------------
# Generic — reads year, bbox, and CRS from LAZ header via PDAL metadata
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"(?<!\d)(19|20)\d{2}(?!\d)")


@dataclass(frozen=True)
class GenericTileName:
    """
    Tile name derived from LAZ file header metadata via PDAL.

    Used as a fallback for any dataset whose filename does not match a known
    provider pattern (USGS 3DEP, AHN Netherlands, IGN France, etc.).

    Satisfies :class:`TileNameBase` via structural (Protocol) subtyping.
    """

    year: int
    _bbox: tuple[float, float, float, float]
    _crs: str
    filename: str

    @property
    def bbox_native(self) -> tuple[float, float, float, float]:
        """Return the tile bounds in its native CRS."""
        return self._bbox

    @property
    def crs(self) -> str:
        """Return the tile CRS."""
        return self._crs

    def __repr__(self) -> str:
        """Return a diagnostic representation of the parsed metadata."""
        return (
            f"GenericTileName(filename={self.filename!r}, year={self.year}, "
            f"crs={self._crs!r}, bbox={self._bbox})"
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    def from_pdal_metadata(
        path: str | Path,
        metadata: dict,
    ) -> "GenericTileName":
        """
        Build a :class:`GenericTileName` from a PDAL metadata dict.

        Parameters
        ----------
        path:
            Path to the LAZ file (used for filename-based year fallback).
        metadata:
            Dict as returned by ``json.loads(pdal.Pipeline(...).metadata)``.
        """
        meta = metadata.get("metadata", {})

        # Find the readers.las metadata block
        reader_key = next(
            (k for k in meta if "readers.las" in k),
            None,
        )
        reader_meta: dict = meta.get(reader_key, {}) if reader_key else {}

        # Prefer the survey year in the filename to the header's delivery year.
        m = _YEAR_RE.search(Path(path).name)
        if m:
            year = int(m.group())
        else:
            year = int(reader_meta.get("creation_year", 0) or 0)
            if year < 1980 or year > 2100:
                year = 0

        # --- BBox ---
        minx = reader_meta.get("minx") or reader_meta.get("maxx", 0)
        miny = reader_meta.get("miny") or reader_meta.get("maxy", 0)
        maxx = reader_meta.get("maxx", 0)
        maxy = reader_meta.get("maxy", 0)

        # Prefer filters.stats bbox if present (more precise)
        stats_key = next(
            (k for k in meta if "filters.stats" in k),
            None,
        )
        if stats_key:
            b = meta[stats_key].get("bbox", {}).get("native", {}).get("bbox", {})
            if b:
                minx = b.get("minx", minx)
                miny = b.get("miny", miny)
                maxx = b.get("maxx", maxx)
                maxy = b.get("maxy", maxy)

        bbox = (float(minx), float(miny), float(maxx), float(maxy))

        # --- CRS ---
        crs_str = _parse_crs(reader_meta.get("srs", {}))
        if crs_str == "EPSG:0":
            # Once per process: a survey without CRS headers would log every file.
            global _WARNED_NO_CRS
            level = logging.DEBUG if _WARNED_NO_CRS else logging.WARNING
            _WARNED_NO_CRS = True
            logger.log(
                level,
                "%s: no CRS found in the LAZ file header (returned EPSG:0). "
                "Call db.create(crs='EPSG:XXXX') before ingesting: such tiles then take "
                "the array's CRS. Without it the array is stored without a valid CRS, "
                "which breaks downstream reprojection and co-registration.",
                Path(path).name,
            )

        return GenericTileName(
            year=year,
            _bbox=bbox,
            _crs=crs_str,
            filename=Path(path).name,
        )


def _parse_crs(srs: dict) -> str:
    """
    Extract a CRS string from a PDAL SRS metadata dict.

    Tries, in order:
    1. ``wkt`` / ``compoundwkt`` — parsed via pyproj to resolve EPSG code.
    2. ``prettyprint`` — alternative WKT field some PDAL versions populate.
    3. ``proj4`` — older LAZ files (e.g. pre-2015 surveys) may only carry a
       PROJ.4 string; pyproj resolves it to an EPSG code when possible.

    Returns an ``"EPSG:XXXX"`` string when possible, the raw WKT/PROJ.4 string
    as a fallback, or ``"EPSG:0"`` when no CRS information is present at all.
    """
    if not srs:
        return "EPSG:0"

    def _resolve_via_pyproj(text: str, from_proj4: bool = False) -> str | None:
        try:
            from pyproj import CRS as ProjCRS

            crs_obj = ProjCRS.from_proj4(text) if from_proj4 else ProjCRS.from_wkt(text)
            epsg = crs_obj.to_epsg()
            if epsg:
                return f"EPSG:{epsg}"
            auth = crs_obj.to_authority()
            if auth:
                return f"{auth[0]}:{auth[1]}"
            return crs_obj.to_wkt() if not from_proj4 else text
        except Exception:  # noqa: BLE001 - pyproj may be unavailable, or the CRS text
            # unrecognised/malformed in ways that raise all sorts of errors -
            # any failure here just means "return the input unchanged".
            return text

    # 1. WKT fields
    for key in ("wkt", "compoundwkt", "prettyprint"):
        wkt = srs.get(key, "")
        if wkt:
            result = _resolve_via_pyproj(wkt)
            if result:
                return result

    # 2. PROJ.4 string (common in pre-2015 and some vendor-specific files)
    proj4 = srs.get("proj4", "")
    if proj4 and proj4 not in ("+proj=longlat +datum=WGS84 +no_defs", ""):
        result = _resolve_via_pyproj(proj4, from_proj4=True)
        if result:
            return result

    return "EPSG:0"
