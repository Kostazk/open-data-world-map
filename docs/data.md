# Where to get the data

The demo's data is included. The other two tools need downloads.

## Sea ice (`sea_ice.edges(folder)`)

NSIDC Sea Ice Index, version 4 (G02135), median ice edges 1981–2010, doi:10.7265/a98x-0f50. From https://noaadata.apps.nsidc.org/NOAA/G02135/ take `north/monthly/shapefiles/shp_median/` for March and September, and `south/monthly/shapefiles/shp_median/` for February and September. Unzip each into a folder of its own name:

```
folder/median_extent_N_03_1981-2010_polyline_v4.0/
folder/median_extent_N_09_1981-2010_polyline_v4.0/
folder/median_extent_S_02_1981-2010_polyline_v4.0/
folder/median_extent_S_09_1981-2010_polyline_v4.0/
```

## Currents (`currents.flow_lines(folder)`)

Three files in one folder:

- `aviso_geostrophic.dods`: NOAA CoastWatch ERDDAP, dataset `erdTAgeomday_LonPM180`, as `.dods`, with `u_current` and `v_current` each queried as `[0:7:200][0][(-65):2:(70)][(-180):2:(179.75)]` (45 MB)
- `godas_ucur_5m.ascii` and `godas_vcur_5m.ascii`: NOAA PSL, https://psl.noaa.gov/thredds/dodsC/Datasets/godas/Derived/ucur.mon.ltm.1991-2020.nc and `vcur.mon.ltm.1991-2020.nc`, as OPeNDAP ASCII, all months at the 5 m level
