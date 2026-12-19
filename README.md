<p align="center">
  <a href="https://github.com/simonbesnard1/alsdb">
    <img src="https://github.com/simonbesnard1/alsdb/blob/main/doc/_static/logos/alsdb_logo.png"
         alt="alsdb Logo" height="160px">
  </a>
</p>

<h3 align="center">Airborne Laser Scanning point clouds - from LAZ to TileDB at scale</h3>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python"></a>
  <a href="https://tiledb.com"><img src="https://img.shields.io/badge/storage-TileDB-orange.svg" alt="TileDB"></a>
  <a href="https://pdal.io"><img src="https://img.shields.io/badge/processing-PDAL-green.svg" alt="PDAL"></a>
  <a href="https://opensource.org/licenses/EUPL-1.2"><img src="https://img.shields.io/badge/license-EUPL--1.2-blue.svg" alt="License"></a>
  <a href="https://github.com/simonbesnard1/alsdb/actions?query=workflow%3ACI"><img src="https://github.com/simonbesnard1/alsdb/actions/workflows/ci.yaml/badge.svg" alt="Pipelines"></a>
  <a href="https://codecov.io/gh/simonbesnard1/alsdb"><img src="https://codecov.io/gh/simonbesnard1/alsdb/branch/main/graph/badge.svg?flag=unittests" alt="Code coverage"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://alsdb.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/alsdb/badge/?version=latest" alt="Docs"></a>
  <a href="https://doi.org/10.5281/zenodo.23103178"><img src="https://zenodo.org/badge/1192695247.svg" alt="DOI"></a>
</p>

---

**alsDB** reads LAZ/LAS files via [PDAL](https://pdal.io), stores them in a [TileDB](https://tiledb.com) sparse array (locally or on S3-compatible object storage), and provides a full processing pipeline for forest structure and biomass products.

The package is dataset-agnostic — CRS, bounding box, and acquisition year are read directly from the LAZ file header, so any national or global ALS dataset works without custom parsers.

## Features

| | |
|---|---|
| **Scalable ingestion** | Batch ingest in threads or processes, workers sized to memory, local staging; each file becomes one TileDB fragment; resumable after a crash without duplicates; corrupt point records dropped |
| **Multi-temporal** | X / Y / Year dimensions; repeated surveys stored and queryable independently |
| **Ingestion manifest** | Tracks CRS, extent, point count and status; re-ingestion is a no-op by default; products compute only tiles holding points |
| **CRS-aware schema** | Domain bounds selected automatically from tile CRS or global fallback; optional field selection and integer X/Y/Z (~5 bytes per point) |
| **Local + S3 storage** | Identical API for filesystem paths and `s3://` URIs (tested on Ceph / RadosGW) |
| **Zarr gridded output** | CHM, DTM, DSM, AGB, gap fraction, LAI, and LiDAR metrics written directly to Zarr v3; no GeoTIFF intermediates, no mosaic step |
| **Tiled processing** | All products support `tile_size` / `n_workers` for large areas; parallel writes go to non-overlapping Zarr chunks; workers sized to memory |
| **Cluster runs** | `part=(i, n)` splits a surface run into n jobs (e.g. a Slurm array) that fill one store; reruns compute only missing tiles, the last part closes the run |
| **GEDI simulation** | Full-waveform simulation and batch RH metric extraction at GEDI footprint scale |
| **CLI** | `alsdb ingest` and `alsdb info` commands |

---

## Installation

[pixi](https://pixi.sh) is the **only supported install method** — `pdal` and `python-pdal` are conda-only packages and cannot be installed via pip alone.

```bash
git clone https://github.com/simonbesnard1/alsdb.git
cd alsdb
pixi install          # resolves all conda-forge + pip dependencies in one step
pixi shell            # activate the environment
```

> **Note:** `pip install alsdb` will install the pure-Python dependencies but will fail to import without `pdal` present in your environment.

### Dependencies

| Package | Purpose |
|---------|---------|
| `pdal` / `python-pdal` | LAZ/LAS reading, ground filters |
| `rasterio` | TIN rasterisation (tin, pit-free CHMs); from conda-forge, sharing PDAL's GDAL |
| `tiledb` | Sparse point-cloud storage (local + S3) |
| `zarr` | Zarr v3 store for gridded products |
| `numpy` / `scipy` | Array operations, rasterisation, peak detection |
| `pandas` / `xarray` | Query result formats |
| `pyarrow` | Parquet I/O for waveform batch results |
| `pyproj` | CRS parsing from WKT |
| `rioxarray` | CRS attachment on `to_dataset()` output (optional) |
| `matplotlib` / `plotly` | Visualisation |
| `click` | CLI |

---

## Quick start

A sample tile ships with the package, so this runs as written:

```python
import alsdb
from alsdb import ALSDatabase, ALSProvider
from alsdb.datasets import sample_laz
from alsdb.products.chm import compute_all
from alsdb.storage import ALSZarrStore

alsdb.setup_logging()

# Ingest: year, CRS and bounds are read from the LAZ header
db = ALSDatabase(storage_type="local", uri="quickstart_array")
db.ingest(sample_laz())  # your own survey: db.ingest_many(paths, n_workers=8)

# Query
reader = ALSProvider(storage_type="local", uri="quickstart_array")
print(reader.available_years())  # [2014]

# DTM, DSM and pit-free CHM at 1 m
store = ALSZarrStore("quickstart.zarr")
compute_all(reader, store, resolution=1.0, year=2014, method="pitfree")
print(store.to_dataset(resolution=1.0)["chm"].max().item())  # ~42 m
```

The [Quick Overview](https://alsdb.readthedocs.io/en/latest/user/quick-overview.html)
continues with metrics, biomass and GEDI waveforms. Sample data: 100 m x 100 m of
the 2014 RIB_A01 survey, Acre, Brazil (Sustainable Landscapes Brazil): dos-Santos,
M.N., M.M. Keller, and D.C. Morton. 2019. LiDAR Surveys over Selected Forest
Research Sites, Brazilian Amazon, 2008-2018. ORNL DAAC.
https://doi.org/10.3334/ORNLDAAC/1644

---

## Examples

Runnable Jupyter notebooks are in the [`examples/`](examples/) folder:

| Notebook | What it covers |
|---|---|
| [`01_ingest.ipynb`](examples/01_ingest.ipynb) | Single tile, batch ingest, manifest, S3 |
| [`02_processing.ipynb`](examples/02_processing.ipynb) | CHM / DTM / DSM, gap / LAI, metrics, biomass (Næsset + sklearn), xarray, change detection |
| [`03_waveform.ipynb`](examples/03_waveform.ipynb) | Single footprint, batch simulation, 3-D waterfall, GEDI comparison |
| [`04_visualisation.ipynb`](examples/04_visualisation.ipynb) | Point cloud plots, waveform plots, gridded product plots |

Full API documentation and a conceptual guide are on [Read the Docs](https://alsdb.readthedocs.io).

---

## CHM methods

See [the CHM guide](doc/chm_methods.md) for native constrained-Delaunay spike-free
processing, terrain support, quality flags and reproducible benchmarks. The
native backend is optional:

```bash
pixi run -e spikefree build-spikefree
```

## CLI

```bash
# Ingest a tile
alsdb ingest tile.laz my_array

# Ingest to S3
alsdb ingest tile.laz s3://owner.bucket/als_array \
    --storage-type s3 \
    --s3-url https://s3.example.com \
    --s3-access-key KEY --s3-secret-key SECRET

# Show file metadata
alsdb info tile.laz

# Filter to ground + vegetation classes only
alsdb ingest tile.laz my_array -c 2 -c 3 -c 4 -c 5

# Classify an unclassified survey during ingestion
alsdb ingest tile.laz my_array --classify --ground-method csf --denoise
```

The Python API accepts a validated, reusable classification configuration:

```python
from alsdb import ALSDatabase, ClassificationConfig

classification = ClassificationConfig(
    ground_method="csf",
    denoise=True,
    buffer=30.0,
    vegetation_low=0.5,
    vegetation_medium=2.0,
    vegetation_high=5.0,
)
db.ingest("tile.laz", classification_config=classification)
```

Ground methods: `csf` (default; PDAL, Zhang et al. 2016), `ptd` (progressive
TIN densification, Axelsson 2000: the implementation lasR uses,
[r-lidar/PTD](https://github.com/r-lidar/PTD) by Jean-Romain Roussel (MIT),
vendored in `alsdb/methods/native/ptd` and built with
`pixi run -e spikefree build-spikefree`; settings `ptd_seed_resolution`,
`ptd_angle`, `ptd_distance`, `ptd_spacing`), `smrf` and `pmf` (PDAL). alsdb
runs PTD as a tilt ensemble: once as is and on 7 copies tilted by 10° towards
evenly spaced azimuths, keeping as ground what at least 3 of the 8 runs call
ground (`ptd_tilt_runs`, `ptd_tilt`, `ptd_votes`; `ptd_tilt_runs=1` is a single
run). Classifying rotated copies of the point cloud was Fabian Fischer's
(University of Bristol) suggestion. On held-out steep-terrain tiles the ensemble
cut the DTM error of lasR's default PTD by 17-26%, most at low density, and was
never worse than a single run; it costs 8 PTD runs, which run in parallel
threads (`classification_workers` of `ingest`/`ingest_many`, by default the
available CPUs divided by `n_workers`; `workers` of `alsdb.methods.ptd.ptd_ground`)
([doc/benchmarking.md](doc/benchmarking.md#ptd-tilt-ensemble)). On the benchmark's steep and tropical sites PTD gave the lowest DTM and
CHM errors from about 1 pulse/m² up and is recommended; CSF held up best across densities
(best at 0.5 pulses/m² in tropical forest); SMRF was good at full density but
failed below about 2 pulses/m² with PDAL's defaults
([doc/benchmarking.md](doc/benchmarking.md#ground-classification)).

`envelope` (alsdb) seeds a robust thin-plate surface with the PTD tilt
ensemble and refits it to all last returns with Kraus & Pfeifer's (1998)
asymmetric weights, scaled by the local share of multi-return pulses: a lower
envelope under vegetation (sheds the low vegetation PTD accepts), a symmetric
fit on bare ground (keeps the cliffs PTD rejects); other returns are added
only where the seed leaves a gap. It gains most in dense tropical forest at
low density and is weaker on bare rock under sparse trees at full density; it
costs the ensemble plus 20 s to 2 min per 500 m tile on 8 threads (`envelope_*`
settings of `ClassificationConfig`; `alsdb.methods.envelope`; figures in
[doc/benchmarking.md](doc/benchmarking.md#ground-classification)).

Enabled classification settings and their stable fingerprint are recorded in
the ingestion manifest. Re-ingesting a file with different settings requires
`overwrite=True`.

When `buffer` is positive, `ingest_many()` discovers adjacent files from the
same year and CRS, uses their points as classification context, and writes only
the points owned by each source file. This avoids treating file edges as survey
edges. Single-file `ingest()` cannot supply neighboring context.

An optional adapter is available for LAStools `lasground`;
external tools are not installed as alsdb dependencies.

To compare classifiers against existing class-2 labels in real LAS/LAZ files:

```bash
python -m alsdb.benchmark classification-files results/classification \
    --laz-dir /data/laz \
    --tools csf pmf smrf ptd lastools \
    --lastools-dir /opt/LAStools/bin \
    --boundary-width 5
```

Results are appended to `results.csv` (point type I / II errors after Sithole &
Vosselman 2004, and DTM error against the reference terrain) and `strata.csv`
(the same by slope and canopy cover). Successful file/method/parameter runs are
skipped when the command is restarted; failures are recorded and retried. See
[doc/benchmarking.md](doc/benchmarking.md#ground-classification) and its
references for the classifiers (CSF, PMF, SMRF via PDAL; PTD via lasR).

---

## Architecture

```
LAZ file
   │
   ▼
PDAL (readers.las)
   │  year / bbox / CRS ← LAZ header
   ▼
ALSTile.iter_chunks()           ← optional classification (alsdb.methods)
   │  X, Y, attrs numpy arrays (1 M pts/chunk)
   ▼
ALSDatabase.write()
   │  TileDB sparse array  (X × Y × Year)
   │  ByteShuffle+ZSTD for float64 X/Y; DoubleDelta+ZSTD for int16 Year
   │  allows_duplicates=True  (multiple returns per XY)
   ▼
TileDB array (local  /  s3://)
   │
   ├── ALSProvider.query_bbox()          → pandas / xarray
   │
   ├── products.chm / gap / biomass
   │      │  methods: ground TIN normalization, CHM reconstruction
   │      ▼
   │   ALSZarrStore  (Zarr v3, local / s3://)
   │      ├── 1m/   chm, dtm, dsm          (T × ny × nx) float32
   │      └── 10m/  gap, lai, biomass,
   │                h50…density            (T × ny × nx) float32
   │      store.to_dataset(resolution)     → xarray.Dataset (CRS-aware)
   │
   └── products.waveform                 → GEDI-like RH metrics
```

**TileDB schema**

| Dimension | Type | Role |
|-----------|------|------|
| `X` | float64 | UTM easting (m) |
| `Y` | float64 | UTM northing (m) |
| `Year` | int16 | Survey year |

By default all 18 LAS attributes (Z, Intensity, ReturnNumber, Classification, RGB, …) are stored as TileDB attributes with ZSTD-9 compression. Three `TileDBSchemaConfig` options make arrays much smaller, at the same read speed:

- `attributes=(...)` stores only the listed fields (the others read back as zeros);
- `z_scale=0.001` stores Z as exact integer steps (LAS coordinates are integers times the file's scale);
- `xy_scale=0.001` stores X and Y the same way, counted from `xy_offset` (default: the domain's lower corner). Writes refuse points off that grid instead of rounding them, and the domain must fit 32-bit steps.

| array (stored fields) | bytes per point |
|---|---|
| Brazil sample's survey (Acre 2014), 4 tiles, 305 M points: all fields | 17.1 |
| … products' fields + `z_scale=0.01` | 7.3 |
| … + `xy_scale=0.01` | 4.9 (the LAZ: 4.7) |
| PNOA 3rd coverage, 5–50 points/m²: products' fields + `z_scale=0.001` | 10.3–13.0 |
| … + `xy_scale=0.001` | 6.8–7.5 |

Points read back identical (X/Y within 1 nm of the LAS coordinates) and reads are as fast. A scale cannot be changed on an existing array: it needs a new array and ingest. Spatial tile size defaults to 500 × 500 m; domain bounds are selected automatically per CRS. Points are stored in Hilbert order with 100,000 points per data tile (`TileDBSchemaConfig.cell_order`, `capacity`), which halves the write time of a tile against TileDB's row-major default; products do not depend on the stored order, apart from last-bit rounding in waveform energy sums.

Each ingested tile becomes a new TileDB **fragment** and one entry of the ingestion manifest in the array metadata. Array metadata is consolidated every `consolidate_every` tiles (default 50). The fragments themselves are left as they are: merging them (`optimize=True`, or `ALSDatabase.optimize()` later) took longer than the ingest in a 100-fragment test and did not make reads faster.

---

## License

EUPL-1.2 — see [LICENSE](LICENSE).

© 2026 Simon Besnard, Helmholtz Centre Potsdam – GFZ German Research Centre for Geosciences.

Forest processing now supports shared CHM/metrics/gap computation, selective and
reusable biomass metrics, batched footprints and streamed tree segmentation.
See [the area-based products guide](doc/area_products.md).
