"""Store a default QGIS style for each layer inside the shared GeoPackages (table layer_styles), so they open coloured.

Outlines only: 2020 grey, 2025 white, removed orange, new blue. The two full crown layers draw from 1:15,000 inwards.
Usage: python crown_share_styles.py a.gpkg [b.gpkg ...]
"""
import sqlite3, sys

COL = {"crowns_2020": ("150,150,150,255", 0.26, 15000), "crowns_2025": ("255,255,255,255", 0.26, 15000),
       "removed_2020_2025": ("255,90,54,255", 0.6, 200000), "new_2020_2025": ("25,199,230,255", 0.6, 200000)}


def qml(c, w, scale):
    o = "".join(f'<Option type="QString" name="{k}" value="{v}"/>' for k, v in
                dict(style="no", color="0,0,0,0", outline_color=c, outline_style="solid", outline_width=w, outline_width_unit="MM").items())
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
            f'<qgis version="3.34.0" styleCategories="Symbology|Rendering" hasScaleBasedVisibilityFlag="1" minScale="{scale}" maxScale="0">'
            '<renderer-v2 type="singleSymbol" symbollevels="0" forceraster="0" enableorderby="0" referencescale="-1"><symbols>'
            '<symbol type="fill" name="0" alpha="1" clip_to_extent="1" force_rhr="0"><layer class="SimpleFill" enabled="1" locked="0" pass="0">'
            f'<Option type="Map">{o}</Option></layer></symbol></symbols><rotation/><sizescale/></renderer-v2></qgis>')


for p in sys.argv[1:]:
    con = sqlite3.connect(p)
    con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, f_table_catalog TEXT(256),
        f_table_schema TEXT(256), f_table_name TEXT(256), f_geometry_column TEXT(256), styleName TEXT(30), styleQML TEXT, styleSLD TEXT,
        useAsDefault BOOLEAN, description TEXT, owner TEXT(30), ui TEXT(30), update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    con.execute("DELETE FROM layer_styles")
    for l, a in COL.items():
        con.execute("INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column, styleName, styleQML, styleSLD, "
                    "useAsDefault, description, owner) VALUES ('', '', ?, 'geom', ?, ?, '', 1, 'Outline', '')", (l, l, qml(*a)))
    if not con.execute("SELECT 1 FROM gpkg_contents WHERE table_name = 'layer_styles'").fetchone():
        con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier) VALUES ('layer_styles', 'attributes', 'layer_styles')")
    con.commit(); con.close(); print("styled", p)
