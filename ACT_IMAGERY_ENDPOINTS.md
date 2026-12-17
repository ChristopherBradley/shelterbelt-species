# ACT and NSW imagery endpoints

Everything below was probed live on **2026-09-24**. Endpoint availability, capture lists and
service names all change without notice; re-run the scripts in section 5 before trusting this.

## 1. Hosts

ACTmapi's content is split across three hosts:

| Host | Serves | API style |
|---|---|---|
| `data4.actmapi.act.gov.au` | aerial imagery, 2004-05 → 2023-09 | ArcGIS **ImageServer**, `exportImage` |
| `tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy` | aerial imagery, 2023-11 → 2026-05 + "Current"; contours | ArcGIS **hosted tile cache**, tiles only |
| `services1.arcgis.com/E5n4f1VY84i0xSjy` | vector layers (blocks, border, roads, water, soil …) | ArcGIS **FeatureServer**, `query` |

`E5n4f1VY84i0xSjy` is the ACT Government's ArcGIS Online organisation id.

NSW is served from `maps.six.nsw.gov.au` (section 4).

## 2. ACT aerial imagery

### 2.1 ImageServers on data4 — 2004-05 to 2023-09

```
https://data4.actmapi.act.gov.au/arcgis/rest/services/ACT_IMAGERY_MGA2020/{capture}/ImageServer/exportImage
    ?bbox=<xmin,ymin,xmax,ymax>&bboxSR=7855&imageSR=7855
    &size=<width,height>&format=tiff&compression=LZ77
    &interpolation=RSP_BilinearInterpolation&f=image
```

Enumerate the 24 captures with
`GET https://data4.actmapi.act.gov.au/arcgis/rest/services/ACT_IMAGERY_MGA2020?f=json`.

`format=tiff` returns a georeferenced GeoTIFF, so no sidecar world file is needed.

Limits and quirks:

* `maxImageWidth` 15000, `maxImageHeight` 4100 on every service.
* Beyond those pixel caps there is an effective **response-size ceiling of roughly 20 MB for
  GeoTIFF**. Requests over it return HTTP 500 deterministically, while the same window at half the
  linear size succeeds, and `format=png` tolerates larger windows than `format=tiff`. The binding
  constraint is response *bytes* rather than pixels — the sharpest captures compress least under
  LZ77 and hit it first. Keep GeoTIFF requests to ≤2000 px per side and mosaic the chunks; at
  3565 × 3641 px, 7 of the 24 services need this (`2004_05_urban_150mm`, `2019_02_urban_50mm`,
  `2019_06_urban_50mm`, `2019_10_full_50mm`, `2020_01_urban_50mm`, `2020_06_urban_75mm`,
  `2023_09_urban_75mm`), and all 7 succeed once chunked.
* `capabilities` is `Image,Metadata,Mensuration`, so per-capture footprints have to be inferred
  from the service `extent` rather than queried.

### 2.2 Hosted tile caches on tiles.arcgis.com — 2023-11 onwards

```
https://tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy/arcgis/rest/services/{service}/MapServer/tile/{z}/{y}/{x}
```

These are `TilesOnly` with `exportTilesAllowed=false` — fetch and stitch tiles rather than
requesting an arbitrary window.

* 256 px JPEG tiles, `BandsCount=3`.
* Custom LOD scheme in **EPSG:7855**, not Web Mercator — read `tileInfo.origin`,
  `tileInfo.lods[].resolution` and `tileInfo.rows` from `MapServer?f=json` and derive
  `col = (x - origin.x) / (res * 256)`, `row = (origin.y - y) / (res * 256)`.
* Dated captures expose levels 0–13; `ACT_Aerial_Imagery_Current` exposes 0–21. The finest level is
  0.0746 m in both cases.
* Tiles outside a capture's footprint return **HTTP 404**, which is how you detect the urban-only
  captures. Treat 404 as "no data", not as an error.
* `ACT_Aerial_Imagery_Current_3857` is a Web Mercator reprojection of the current capture only —
  convenient for web maps, but resampled. Prefer the 7855 services for analysis.

Discover these through the ArcGIS Online catalogue:

```
GET https://www.arcgis.com/sharing/rest/search
    ?q=orgid:E5n4f1VY84i0xSjy AND type:"Map Service" "Aerial Imagery"&num=100&f=json
```

### 2.3 Resolution — the 0.0746 m ceiling

The millimetres in a service name (`2019_10_full_50mm`, `2015_03_urban_200mm`) are the **ground
sample distance the aerial survey was flown at, not what the service delivers**. Every service —
ImageServer and tile cache alike — reports `pixelSizeX = 0.0746455354119` and publishes on that
single common grid.

Asking `exportImage` for a finer pixel size returns an upsampled image, not more detail. Requesting
a 20 m window from `2019_10_full_50mm` with `interpolation=RSP_NearestNeighbor` and measuring the
fraction of byte-identical horizontally adjacent pixels:

| Requested pixel size | Duplicate-pixel fraction | Implied source grid |
|---|---|---|
| 0.025 m | 0.676 | 0.077 m |
| 0.0373 m | 0.516 | 0.077 m |
| 0.050 m | 0.351 | 0.077 m |
| 0.0746 m | 0.031 | 0.077 m |

The implied source grid is ~0.077 m no matter what is requested, i.e. the 50 mm capture is served
at 0.0746 m like everything else. `2015_03_urban_200mm` implies ~0.093 m, slightly softer again.

**So 0.0746455354119 m/px is the maximum real resolution available from these endpoints**, and
because every capture shares that grid, a full time series comes out perfectly co-registered with
no resampling at all.

### 2.4 Coordinate reference system

The services are **EPSG:7855 (GDA2020 / MGA zone 55)**. Send `bboxSR` and `imageSR` explicitly so
the bbox is never interpreted against a different assumption.

Take care if any upstream code works in EPSG:28355 (GDA94 / MGA zone 55): GDA94 and GDA2020 differ
by roughly 1.8 m in eastern Australia, and `pyproj` returns identical numbers for
`EPSG:4326 → 7855` and `EPSG:4326 → 28355` because it selects a null datum transform for both. The
offset is real but invisible in that conversion, so it will not surface as an obvious error.

### 2.5 Capture catalogue

34 dated captures, all covering central Canberra. "Coverage" was established empirically by
requesting imagery at Civic, Tharwa and Namadgi — the `urban`/`full` token in the name is not
reliable (`2015_03_urban_200mm` covers the whole territory).

| Date | Service | Source GSD | Access | Coverage |
|---|---|---|---|---|
| 2004-05 | `2004_05_urban_150mm` | 150 mm | exportImage | urban |
| 2006-09 | `2006_09_urban_150mm` | 150 mm | exportImage | urban |
| 2009-03 | `2009_03_urban_100mm` | 100 mm | exportImage | urban |
| 2012-04 | `2012_04_full_100mm` | 100 mm | exportImage | whole ACT |
| 2014-04 | `2014_04_urban_100mm` | 100 mm | exportImage | urban |
| 2015-03 | `2015_03_urban_200mm` | 200 mm | exportImage | whole ACT |
| 2016-03 | `2016_03_urban_100mm` | 100 mm | exportImage | urban |
| 2017-05 | `2017_05_full_100mm` | 100 mm | exportImage | whole ACT |
| 2018-03 | `2018_03_urban_100mm` | 100 mm | exportImage | urban |
| 2019-02 | `2019_02_urban_50mm` | 50 mm | exportImage | urban |
| 2019-06 | `2019_06_urban_50mm` | 50 mm | exportImage | urban + Tharwa |
| 2019-10 | `2019_10_full_50mm` | 50 mm | exportImage | whole ACT |
| 2020-01 | `2020_01_urban_50mm` | 50 mm | exportImage | urban + Tharwa |
| 2020-04 | `2020_04_full_100mm` | 100 mm | exportImage | whole ACT |
| 2020-06 | `2020_06_urban_75mm` | 75 mm | exportImage | urban |
| 2020-11 | `2020_11_urban_75mm` | 75 mm | exportImage | urban |
| 2021-02 | `2021_02_full_75mm` | 75 mm | exportImage | whole ACT |
| 2021-04 | `2021_04_urban_100mm` | 100 mm | exportImage | urban |
| 2021-12 | `2021_12_full_75mm` | 75 mm | exportImage | whole ACT |
| 2022-02 | `2022_02_urban_75mm` | 75 mm | exportImage | urban |
| 2022-07 | `2022_07_urban_75mm` | 75 mm | exportImage | urban |
| 2022-12 | `2022_12_urban_75mm` | 75 mm | exportImage | urban |
| 2023-05 | `2023_05_urban_75mm` | 75 mm | exportImage | urban |
| 2023-09 | `2023_09_urban_75mm` | 75 mm | exportImage | urban |
| 2023-11 | `2023_11_full_75mm` | 75 mm | tiles | whole ACT |
| 2024-02 | `2024_02_urban_75mm` | 75 mm | tiles | urban |
| 2024-09 | `2024_09_urban_75mm` | 75 mm | tiles | urban |
| 2024-11 | `2024_11_full_75mm` | 75 mm | tiles | whole ACT |
| 2025-03 | `2025_03_urban_75mm` | 75 mm | tiles | urban |
| 2025-05 | `2025_05_urban_75mm` | 75 mm | tiles | urban |
| 2025-08 | `ACT_Aerial_Imagery_202508` | 75 mm | tiles | urban |
| 2025-12 | `ACT_Aerial_Imagery_202512` | 75 mm | tiles | whole ACT |
| 2026-03 | `ACT_Aerial_Imagery_202603` | 75 mm | tiles | urban |
| 2026-05 | `2026_05_urban_75mm` | 75 mm | tiles | urban |

`ACT_Aerial_Imagery_Current` is an undated alias for the newest capture and is excluded from the
series to avoid a duplicate. Note the inconsistent naming from 2025-08 on — some captures use the
`YYYY_MM_coverage_NNmm` convention and some use `ACT_Aerial_Imagery_YYYYMM`, so match on both.

### 2.6 Radiometry

The captures are **not radiometrically consistent** — they come from different contractors, seasons
and sensors, so band means vary widely (scene-mean red ranges from 95 to 167 across the series over
a fixed 6.9 ha test site). `2019_02_urban_50mm` is the clear outlier: it is the only capture where
blue exceeds both red and green (R 112 / G 113 / B 125), giving it a visible magenta-blue cast.
Anything doing change detection across captures needs relative normalisation first; the imagery is
reliable for geometry, not for comparing raw pixel values between dates.

## 3. ACT vector endpoints

Queryable on
`https://services1.arcgis.com/E5n4f1VY84i0xSjy/arcgis/rest/services/{service}/FeatureServer/0/query`,
which takes the usual envelope parameters:

| Layer | Service | Verified |
|---|---|---|
| ACT border (point-in-territory tests) | `ACTGOV_BORDER` | 1 feature at Canberra point |
| Cadastre / blocks | `ACTGOV_BLOCKS` | 2 features at Canberra point |
| Water bodies | `ACTGOV_WATER_BODY_POLY` | — |
| Roads | `ACTGOV_ROAD_CENTRELINES`, `ACTGOV_ROAD_EDGES` | — |
| Soil | `ACTGOV_Soil_Landscapes` | — |

ACT contours are published as vector *tile* services (`ACTGOV_Contours_2m` / `_4m` / `_6m` / `_8m`
on `tiles.arcgis.com`). They render but are not queryable, so for queryable elevation inside the
ACT use the NSW layers — `LPIMap/69` contours or `NSW_5M_Elevation` — both of which cover the
territory (section 4).

## 4. NSW endpoints

All verified working at a Canberra point in EPSG:3857.

| Endpoint | Notes |
|---|---|
| `public/NSW_Imagery/MapServer/export` | returns imagery inside the ACT (section 4.1) |
| `public/NSW_Imagery_Dates/MapServer/0` | `BestImageryDates` footprints |
| `public/NSW_5M_Elevation/ImageServer` | 5 m DEM, covers the ACT |
| `sixmaps/Cadastre/MapServer/0` | NSW cadastre; NSW only, so use `ACTGOV_BLOCKS` inside the ACT |
| `sixmaps/LPIMap/MapServer/69` (contours) | 7 features at the test point; covers the ACT |
| `sixmaps/LPIMap/MapServer/29, 22, 46` | roads, buildings, hydro |

List services by folder: `/arcgis/rest/services/public?f=json`.

### 4.1 NSW_Imagery is a single best-available mosaic

`NSW_Imagery` is one fused composite: `timeInfo: null`, `singleFusedMapCache: true`. It returns the
best available imagery for the requested scale — higher-resolution and more recent imagery wins as
you zoom in — as a single image per request, so the date comes from whatever it selects rather than
from a parameter.

Querying its `Footprint` layer (layer 0) over the ACT bounding box gives every block it holds there:

| Block start date | Block | Pixel size range |
|---|---|---|
| 2008-09-30 | `MICHELAGO_ADS40_SC` | 0–48.6 m |
| 2008-10-07 | `TANTANGARA_ADS40_SC` | 0–48.6 m |
| 2013-09-27 | `CANBERRA_ADS40_SC` | 0–48.6 m |
| 2013-10-25 | `BRINDABELLA_ADS40_SC` | 0–48.6 m |
| 2014-01-01 | `LANDSAT` | 0–300000 m |
| 2014-02-21 | `CANBERRA_SKM_Regional` | 0–2 m |
| 2014-02-25 | `CANBERRA_SKM_Regional` | 0–2 m |
| 2014-04-14 | `CANBERRA_SKM_Regional` | 0–2 m |

The most recent of those is April 2014, so NSW imagery over the ACT is ~2013–14 content. For dated
imagery over the ACT, use the ACT services in section 2.

### 4.2 Which to use over Canberra

| | ACT | NSW |
|---|---|---|
| Distinct dates available | 34 (2004 → 2026) | 1 composite (~2013–14 content) |
| Best resolution | 0.0746 m | ~0.5 m source, 2 m mosaic |
| Request a specific date | yes, one service per capture | — |
| Cadastre in the ACT | `ACTGOV_BLOCKS` | — |
| Contours / DEM in the ACT | vector tiles (render only) | `LPIMap/69`, `NSW_5M_Elevation` |

Use ACT for imagery and cadastre, NSW for elevation.

## 5. Scripts

* `Data/act_imagery_timeseries.py` — builds the catalogue from both ACT families and writes one
  tagged GeoTIFF per capture for a bounding box, handling the ImageServer chunking (with automatic
  chunk halving against the response-size ceiling in 2.1), the tile stitching (via GDAL's WMS/TMS
  driver) and the 404-means-no-data convention.

  ```
  python act_imagery_timeseries.py list  --bbox W S E N --wgs84
  python act_imagery_timeseries.py fetch --bbox W S E N --wgs84 --out DIR --native --png --preview
  ```

  `--native` fetches at each capture's published pixel size (0.0746 m, see 2.3) instead of `--res`;
  `--png` adds a full-resolution PNG plus `.wld` world file per capture; `--preview` adds a labelled
  contact sheet.

* `Data/wayback_imagery_timeseries.py` — the same idea against Esri's World Imagery Wayback archive,
  which is a third option over Canberra (~200 releases since 2014 at 30–60 cm). Lower resolution
  than ACT imagery but useful for cross-checking dates.

## 6. Licence and attribution

ACT imagery is **CC BY 4.0**, jointly attributed to the Australian Capital Territory and the survey
contractor, which varies by capture — Spookfish Australia (2019-10), MetroMap (2021-12), Aerometrix
(2023-05). The per-capture `licenseInfo` on the ArcGIS Online item is authoritative; ACTmapi's own
terms are at <https://www.actmapi.act.gov.au/terms.html>.

Note that `act_imagery_timeseries.py` writes a generic `LICENCE=CC BY 4.0 - Australian Capital
Territory (ACTmapi)` tag into every GeoTIFF rather than the per-capture co-licensor, because only 9
of the 24 `data4` image services are registered as ArcGIS Online items, so the contractor cannot be
looked up reliably. If you republish a specific capture, check its item page and credit the
contractor as well.

NSW imagery via SIX Maps carries third-party credits (AAM, Jacobs Group Ausimage, Landsat) listed in
the service's `serviceDescription`; check the Spatial Services terms before redistributing.
