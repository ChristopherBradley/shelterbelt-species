# Dated satellite imagery from Esri World Imagery Wayback

Everything below was probed live on **2026-09-24**. Wayback gains a release roughly every month and
capture lists differ from place to place, so re-run the checks in section 11 before relying on the
numbers here. The companion report for the ACT and NSW government services is
[IMAGERY_ENDPOINTS.md](IMAGERY_ENDPOINTS.md).

## 1. The short version

Esri keeps every past release of its World Imagery basemap in an archive called **Wayback**. It is
the closest thing to Google Earth's historical-imagery slider that can be downloaded
programmatically, and it works **anywhere in the world**. That matters for this project because rural
NSW properties have neither ACT aerial imagery nor dated NSW imagery.

* **196 releases**, 2014-02-20 to 2026-08-05, all public with no API key.
* **Releases are not captures.** Most releases re-serve imagery that is already in the archive. Over
  a given site only a handful of releases actually change the pixels, and several of those re-serve
  the same satellite capture at a different zoom. The script collapses them to distinct captures.
* **Resolution.** Zoom 19, about **0.24 m** per pixel on the ground, over Canberra; zoom 18, about
  0.49 m, over rural NSW. Nothing finer exists at any site tested. The real detail is the satellite's
  own resolution, **0.31 to 0.5 m** (section 3).
* **[wayback_imagery_timeseries.py](wayback_imagery_timeseries.py)** finds the distinct captures over a
  region and writes one dated GeoTIFF (and optionally a PNG) per capture.

| Test site | Area | Distinct captures | Date range | Finest zoom | Ground pixel |
|---|---|---|---|---|---|
| Acton, ANU campus | 260 m × 265 m | 12 | 2012-07-30 to 2025-09-13 | 19 | 0.24 m |
| Throsby / Mulligans Flat edge | 1 km × 1 km | 12, plus 1 undated | 2012-07-30 to 2025-09-15 | 19 | 0.24 m |
| Near Araluen, rural NSW | 545 m × 555 m | 5 | 2010-02-23 to 2023-10-02 | 18 | 0.49 m |

Google and Bing were also investigated and offer no compliant way to get dated imagery (section 8).

## 2. Endpoints

All four are plain HTTPS GETs with no authentication.

### 2.1 Release catalogue

```
GET https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json
```

A JSON object keyed by **release number**. Release numbers are not chronological, so sort by the
date in `itemTitle`:

```json
"10": {
  "itemTitle": "World Imagery (Wayback 2014-02-20)",
  "itemURL": "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/10/{level}/{row}/{col}",
  "metadataLayerUrl": "https://metadata.maptiles.arcgis.com/arcgis/rest/services/World_Imagery_Metadata_2014_r01/MapServer",
  "layerIdentifier": "WB_2014_R01"
}
```

Releases per year: 15 to 19 up to 2022, 12 a year from 2023, and 7 so far in 2026.

### 2.2 Tiles

```
https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{release}/{z}/{y}/{x}
```

* Standard Web Mercator (EPSG:3857) XYZ grid, 256 px JPEG tiles, three bands. `default028mm` uses
  the same grid as ordinary Google-compatible web map tiles.
* **HTTP 404 means "no tile at this zoom"**, not an error. Older releases often stop at zoom 17.
* The same layers are published as OGC WMTS at
  `.../World_Imagery/WMTS/1.0.0/WMTSCapabilities.xml`, with one layer per release named
  `WB_YYYY_RNN`. GDAL opens it directly, but see section 6.1 before using GDAL to download.

### 2.3 Tile map: which releases changed a tile

```
GET https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tilemap/{release}/{z}/{y}/{x}
```

This is what makes Wayback practical. Instead of downloading a tile from all 196 releases and
comparing them, ask the tile map which release the imagery actually comes from:

| Response | Meaning |
|---|---|
| `{"data":[1], "select":[52930], ...}` | Tile exists; its imagery was published in release 52930 |
| `{"data":[1], ...}` with no `select` | Tile exists and belongs to the release you asked about |
| `{"data":[0], ...}` | No tile at this zoom (sometimes with `"removed": true`) |

To list every version of a tile, start at the newest release, read `select`, then ask again from the
release immediately **before** that one, and repeat until `data` is 0. Each tile needs only as many
requests as it has versions plus one; the test sites had 3 to 12 versions per tile.

### 2.4 Capture metadata

```
GET {metadataLayerUrl}/{layer}/query
    ?geometry=<xmin,ymin,xmax,ymax>&geometryType=esriGeometryEnvelope&inSR=3857
    &spatialRel=esriSpatialRelIntersects&outFields=*&returnGeometry=false&f=json
```

Each release has its own metadata MapServer with 14 layers, named `1.9cm Resolution Metadata`
(layer 0) through `150m Resolution Metadata` (layer 13). Layer *i* describes roughly zoom 23 − *i*,
so zoom 19 is layer 4. Filter the returned polygons on `MinMapLevel <= z <= MaxMapLevel`.

| Field | Example | Meaning |
|---|---|---|
| `SRC_DATE` | `20250913` | Acquisition date of the satellite scene |
| `SRC_DESC` | `WV03` | Satellite: `WV02`/`WV03` WorldView, `GE01` GeoEye-1, `LG04` (presumably WorldView Legion), `Pleiades` |
| `SRC_RES` | `0.31` | Source resolution in metres |
| `SRC_ACC` | `8.47` | Stated source positional accuracy in metres |
| `NICE_NAME` | `Vivid Advanced` | Imagery product (`Metro`, `Vivid`, `Vivid Advanced`) |
| `NICE_DESC` | `Vantor` | Vendor (DigitalGlobe, then Maxar, then Vantor; CNES/Airbus DS for Pléiades) |
| `BlockName` | `Vivid_Advanced_Canberra_AU_24Q1` | Mosaic block the scene belongs to |

**`SRC_DATE` is the capture date; the release date is only when Esri published it**, typically 4 to
9 months later and up to 19 months for the oldest captures. Some releases return no metadata at all
for some places (section 4.2).

## 3. Resolution

A Web Mercator pixel at zoom *z* is 156 543.034 / 2^*z* metres nominal, and cos(latitude) times that
on the ground:

| Zoom | Nominal pixel | Ground pixel at Canberra (35.3° S) |
|---|---|---|
| 17 | 1.19 m | 0.98 m |
| 18 | 0.60 m | 0.49 m |
| 19 | 0.30 m | 0.24 m |

* **Zooms 20 to 23 are empty** at all three test sites. The tile map returns `data: [0]` for every
  sampled tile.
* **Canberra gets zoom 19; the rural Araluen site stops at zoom 18.** Expect ~0.5 m ground pixels
  over most rural NSW properties.
* **The ground pixel is not the detail.** Zoom 19 oversamples every satellite in the archive. The
  real detail is the coarser of the ground pixel and `SRC_RES`: WorldView-3 0.31 m, Legion 0.34 m,
  GeoEye-1 0.46 m, WorldView-2 and Pléiades 0.5 m. A capture only served at zoom 17 has about 1 m of
  detail whatever its source resolution.
* The Throsby outputs were reprojected to EPSG:7855 at 0.25 m, so their two zoom-17 captures are
  upsampled from ~1 m. The Acton outputs are native (section 5.2) and are not resampled at all.

## 4. Capture catalogues

### 4.1 Acton, ANU campus

Exported to `Data/Exports/wayback/acton/` in native EPSG:3857, lossless, with PNGs.

| Captured | Satellite | Product | Source res | Zoom | Ground pixel | Released |
|---|---|---|---|---|---|---|
| 2012-07-30 | WorldView-2 | VPP_Canberra_AS_V3 | 0.50 m | 17 | 0.98 m | 2014-02-20 |
| 2013-09-07 | Pléiades | | 0.50 m | 19 | 0.24 m | 2015-03-18 |
| 2016-10-21 | WorldView-2 | Metro | 0.50 m | 19 | 0.24 m | 2017-05-31 |
| 2017-03-27 | WorldView-3 | Metro | 0.31 m | 19 | 0.24 m | 2017-11-16 |
| 2018-01-20 | WorldView-3 | Metro | 0.31 m | 19 | 0.24 m | 2018-10-17 |
| 2019-09-14 | GeoEye-1 | Metro | 0.46 m | 19 | 0.24 m | 2020-03-23 |
| 2020-05-03 | WorldView-2 | Metro | 0.50 m | 19 | 0.24 m | 2020-10-14 |
| 2021-01-18 | WorldView-3 | Metro | 0.31 m | 19 | 0.24 m | 2022-03-16 |
| 2021-12-21 | WorldView-2 | Vivid Advanced | 0.50 m | 19 | 0.24 m | 2022-06-08 |
| 2023-01-12 | GeoEye-1 | Vivid Advanced | 0.46 m | 19 | 0.24 m | 2023-05-03 |
| 2023-10-19 | GeoEye-1 | Vivid Advanced | 0.46 m | 19 | 0.24 m | 2024-05-09 |
| 2025-09-13 | WorldView-3 | Vivid Advanced | 0.31 m | 19 | 0.24 m | 2026-04-30 |

28 releases changed the imagery here; they collapse to these 12 captures.

### 4.2 Throsby / Mulligans Flat edge

Exported to `Data/Exports/wayback/throsby_mulligans_flat_1km/`, reprojected to EPSG:7855 at 0.25 m.

The series is the same shape as Acton's, but **several capture dates differ although the sites are
only 10 km apart**: 2013-10-13 WorldView-2 instead of 2013-09-07 Pléiades, 2019-08-21 instead of
2019-09-14, 2020-05-02 instead of 2020-05-03, 2023-10-30 instead of 2023-10-19, and 2025-09-15
(Legion) instead of 2025-09-13 (WorldView-3). The basemap is a mosaic of scenes, so **always query
dates for your own region** rather than reusing another site's list.

The 2015-03-18 release served only 12% of this box at zoom 19 and has no metadata here. The script
fell back to zoom 17, where it looks identical to the 2012 capture; treat it as a duplicate.

### 4.3 Near Araluen, rural NSW

Discovery only, no export (`--bbox 149.8120 -35.6480 149.8180 -35.6430 --wgs84`).

| Captured | Satellite | Product | Finest zoom | Ground pixel |
|---|---|---|---|---|
| 2010-02-23 | WorldView-2 | | 17 | 0.97 m |
| 2013-10-13 | WorldView-2 | Australia | 17 | 0.97 m |
| 2015-02-16 | GeoEye-1 | Vivid - Australia | 18 | 0.49 m |
| 2018-03-26 | WorldView-2 | Vivid | 18 | 0.49 m |
| 2023-10-02 | WorldView-3 | Vivid | 18 | 0.49 m |

Five captures, about one every three years, and nothing since October 2023. That is typical of what
to expect for rural properties.

## 5. The script

### 5.1 Method

1. **Releases.** Load the catalogue (2.1) and sort by date.
2. **Discovery.** For each zoom from `--zoom` down to `--min-zoom`, sample up to 25 tiles spread over
   the region and walk each one back through the tile map (2.3). Record every release that changed a
   tile, with the finest zoom it was seen at.
3. **Metadata.** Query each release's metadata (2.4) over the region and take the most common
   `SRC_DATE`, plus satellite, source resolution and accuracy.
4. **De-duplication.** Releases with the same capture date and satellite are one capture; keep the
   finest zoom, then the latest release. Releases with no metadata are always kept.
5. **Export.** Download the capture's tiles eight at a time, georeference each with a small
   `.aux.xml`, mosaic them with `gdalbuildvrt` and crop to the region on the native pixel grid. If
   fewer than half the tiles exist at that zoom, drop a zoom and try again. With `--t-srs` the whole
   tiles are warped first and then cropped in the target CRS.

### 5.2 Usage

```
python Data/wayback_imagery_timeseries.py releases
python Data/wayback_imagery_timeseries.py versions --geojson ROI.geojson [--zoom 23 --min-zoom 14]
python Data/wayback_imagery_timeseries.py fetch --geojson ROI.geojson --out DIR \
    --zoom 19 --min-zoom 14 --lossless --png --preview
```

For the **highest resolution** keep the native CRS, as above: every pixel is exactly as Esri serves
it. Add `--t-srs EPSG:7855 --res 0.25` only if you need the files on the MGA grid, and accept one
bilinear resampling.

| Option | Effect |
|---|---|
| `--geojson FILE` / `--bbox W S E N` | Region. GeoJSON uses the envelope of all geometries. `--bbox` is EPSG:3857 unless `--epsg N` or `--wgs84` is given |
| `--zoom`, `--min-zoom` | Finest and coarsest zoom to search (defaults 19 and 17) |
| `--max-tiles` | Tiles sampled per zoom during discovery (default 25) |
| `--keep-duplicates` | Keep every release instead of one per capture |
| `--t-srs`, `--res` | Reproject and resample the output |
| `--min-coverage` | Fraction of tiles needed before falling back a zoom (default 0.5) |
| `--lossless` | DEFLATE GeoTIFFs instead of re-encoding as JPEG (no second generation of JPEG loss) |
| `--png` | Also write a full-resolution PNG with `.wld` world file and `.aux.xml` |
| `--preview` | 512 px thumbnails and a labelled contact sheet |

Timings: the Acton polygon took 85 s end to end; the 1 km Throsby square about 5 minutes, most of it
discovery. Discovery alone for the Araluen box took 43 s.

### 5.3 Outputs

```
DIR/
  tif/       GeoTIFFs only, so the folder can be dragged straight into QGIS
  png/       PNG + .wld + .png.aux.xml per capture (the two sidecars are the georeferencing; keep them together)
  preview/   thumbnails and contact_sheet.png
  manifest.json   one entry per capture: dates, satellite, resolutions, zoom, tile coverage, file names
  roi.geojson, fetch.log   (when saved alongside)
```

File names carry the dates and both resolutions:

```
cap20250913_rel20260430_z19_px24cm_src31cm.tif
 |          |           |   |      +-- satellite source resolution (the real detail)
 |          |           |   +--------- ground size of one output pixel
 |          |           +------------- Wayback zoom level the tiles came from
 |          +------------------------- Wayback release date
 +------------------------------------ satellite capture date ("capunknown" if Esri has no metadata)
```

Each GeoTIFF also carries its metadata as tags: `CAPTURE_DATE`, `CAPTURE_DATES_IN_ROI`,
`RELEASE_DATE`, `RELEASE_NUM`, `WAYBACK_LAYER`, `SOURCE`, `SOURCE_RES_M`, `SOURCE_ACCURACY_M`,
`ZOOM`, `TILE_COVERAGE`, `NOMINAL_PIXEL_M`, `GROUND_PIXEL_M`, `OUTPUT_PIXEL_M` (new runs only),
`TIFFTAG_DATETIME`, `ATTRIBUTION` and `RETRIEVED`. Read them with `gdalinfo` or in QGIS under
Layer Properties, Information.

Both sample folders are gitignored. Rebuild them with:

```
python Data/wayback_imagery_timeseries.py fetch --geojson Data/Exports/wayback/acton/roi.geojson \
    --out Data/Exports/wayback/acton --zoom 19 --min-zoom 14 --lossless --png --preview
python Data/wayback_imagery_timeseries.py fetch --bbox 695755 6105478 696755 6106478 --epsg 7855 \
    --out Data/Exports/wayback/throsby_mulligans_flat_1km --t-srs EPSG:7855 --res 0.25 --preview
```

## 6. What did not work, and the fixes

### 6.1 GDAL's WMTS driver is too slow, and races with its cache

Reading the WMTS capabilities (2.2) with `gdal_translate` works, but it fetches blocks one at a time:
**6 min 37 s** for a 1 km square at zoom 19. The script's own parallel download does the same
square in about 10 s.

Adding `<Cache/>` with `<MaxConnections>8</MaxConnections>` to speed it up produced a flood of

```
ERROR 1: GDALWMS: Unable to open downloaded block.
```

and silently incomplete rasters. Do not combine GDAL's WMS cache with parallel connections.

### 6.2 The tile map drops connections

`tilemap` intermittently closes the connection without a response (`RemoteDisconnected`). The first
full run crashed on it. Every request now retries with exponential backoff.

### 6.3 Vendor renames split one capture into two

The 2023-10-30 Throsby capture appeared twice because releases before 2026 credit Maxar and later
ones credit Vantor. De-duplication now keys on capture date and satellite only.

### 6.4 Partial releases

Some releases only cover part of a region at their finest zoom (2015-03-18 at Throsby: 12% at zoom
19). Without a fallback the output was 91% black. The script now drops a zoom when coverage is under
`--min-coverage`, and records the coverage in the manifest.

### 6.5 Cropping before reprojecting cuts the corners

Cropping in Web Mercator and then warping to EPSG:7855 left black wedges in the corners of every
output, about 4% of pixels, because the two grids are rotated relative to each other. The script now
warps whole tiles and crops in the target CRS.

## 7. Caveats for analysis

* **Not co-registered.** Every capture is a different satellite pass at a different viewing angle,
  so tall buildings lean differently from date to date and `SRC_ACC` ranges from 4 to 10 m. Register
  images to each other before any pixel-level change detection. The ACT aerial captures share one grid
  and are much better for this where they exist.
* **Not radiometric data.** Tiles are 8-bit RGB, pan-sharpened, colour-balanced into a basemap and
  JPEG-compressed. There is no near-infrared band, so no NDVI, and colour differences between dates
  are partly processing, not ground change.
* **Fewer dates than Google Earth.** Wayback records what went into Esri's basemap, not every
  satellite pass. Google Earth will usually show more dates for the same place.

## 8. Google and Bing

* **Google.** Google Earth's historical imagery has no API or export. The Map Tiles API serves only
  current imagery, and its terms forbid pre-fetching, storing or bulk-downloading tiles. The
  third-party [GEHistoricalImagery](https://github.com/Mbucari/GEHistoricalImagery) tool can download
  dated Google Earth imagery to GeoTIFF, but it uses Google Earth's private protocol, which is outside
  Google's terms. It was not used.
* **Bing / Microsoft.** Bing Maps imagery is retired for free accounts and ends for enterprise
  accounts on 2028-06-30. Its replacement, Azure Maps, serves current satellite tiles only and reports
  their capture date range in a `Data-Capture-Date-Range` response header. There is no historical
  archive.

## 9. Opening the results in QGIS

* Drag the files in `tif/` into QGIS. They are EPSG:3857 (Acton) or EPSG:7855 (Throsby); QGIS
  reprojects them on the fly.
* PNGs load georeferenced only if their `.wld` and `.png.aux.xml` sit next to them.
* To browse all releases interactively, add a WMTS connection with the capabilities URL from 2.2.
  GDAL reads it; this was not tested inside QGIS itself.

## 10. Licence and attribution

Credit **"Esri, Maxar/Vantor, Earthstar Geographics, and the GIS User Community"** (the script
writes this into every GeoTIFF). Use is governed by Esri's terms. Esri's sanctioned route for
offline use is the Wayback app's export tool, which needs an ArcGIS organisational account, is
limited to 150 000 tiles per export and is intended for use inside ArcGIS. The small research
extracts here fall outside that route, so check Esri's terms before redistributing any of the images.

## 11. Re-checking

```
# number of releases
curl -s https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json \
  | python3 -c "import json,sys; print(len(json.load(sys.stdin)))"

# which release supplies one zoom-19 tile at Throsby, as of the newest release (26334 = 2026-08-05)
curl -s https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tilemap/26334/19/316921/479366

# capture date and satellite at one point, zoom-19 metadata layer of the 2026-02-26 release
curl -s "https://metadata.maptiles.arcgis.com/arcgis/rest/services/World_Imagery_Metadata_2026_r02/MapServer/4/query?geometry=16603858,-4187007&geometryType=esriGeometryPoint&inSR=3857&outFields=SRC_DATE,SRC_RES,SRC_DESC&returnGeometry=false&f=json"

# full list of versions for a region, searching every zoom
python Data/wayback_imagery_timeseries.py versions --geojson Data/Exports/wayback/acton/roi.geojson --zoom 23 --min-zoom 14
```
