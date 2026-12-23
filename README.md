# Open-data world map

A world wall map built from open data, in two editions: Antique and Midnight Soundings. Zoom around both at https://open-data-world-map.pages.dev

## Download

| Edition | Size | File |
|---|---|---|
| Antique | 7,200 × 5,117 px | [JPG, 14 MB](https://open-data-world-map.pages.dev/dl/open_data_world_map_antique.jpg?v=23) |
| Midnight Soundings | 7,200 × 5,117 px | [JPG, 16 MB](https://open-data-world-map.pages.dev/dl/open_data_world_map_midnight_soundings.jpg?v=23) |

For a larger file, message [u/Kostaz](https://www.reddit.com/user/Kostaz) on Reddit and say what you'd like to do with it.

## Code

`mapkit/` holds the reusable tools behind the map. They make maps, but not this one.

**Want the full code?** I'll gladly share it for genuine non-commercial projects, such as study, teaching, research or a map for your own wall. Message [u/Kostaz](https://www.reddit.com/user/Kostaz) on Reddit with a line or two on what you'd like to do. You'll get everything that builds the Antique edition, with a guide. It isn't public because I don't want the map sold.

| File | What it does |
|---|---|
| `projections.py` | Six world projections, forward and inverse, including Winkel Tripel and Equal Earth |
| `labels.py` | Finds each name a free place, then reads the finished PDF back and checks every letter |
| `waterlines.py` | Engraved-style lines along the coasts, broken round the lettering |
| `currents.py` | Traces ocean currents through measured mean flow |
| `sea_ice.py` | Reads NSIDC's median sea-ice edges as longitude and latitude |

Try the demo, a small world map from Natural Earth data (tested with Python 3.14):

```
pip install -r requirements.txt
python examples/demo.py
python -m unittest discover tests
```

![The demo: a plain world map with city names and engraved coast lines](docs/demo.png)

[How the map was made](docs/how-it-was-made.md) · [Where to get the data](docs/data.md)

The code was written by AI coding assistants, with me directing and reviewing.

## Licence

The map images and the code are free for non-commercial use only.

**Map images:** © Kostazk. The map images are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): print, share and adapt them with credit, but don't sell them or prints of them. Please credit "Open-data world map, © Kostazk".

**Code:** © Kostazk, [PolyForm Noncommercial 1.0.0](LICENSE.md). Use it, change it and share it for any non-commercial purpose.

The source data below keeps its own terms, as do the demo's Natural Earth data (public domain) and Alegreya font (SIL Open Font License, `examples/font/OFL.txt`).

## Sources

- **Base map:** Tom Patterson, Equal Earth political wall map, "Countries of the World", v1.4 (2025), with land colours and relief from his Equal Earth physical map (public domain), www.equal-earth.com, re-projected to the Winkel Tripel projection
- **Polar relief:** Natural Earth 1:10m Shaded Relief, by Tom Patterson (public domain)
- **Sea floor:** ETOPO 2022 Global Relief Model, 1 arc-minute; NOAA National Centers for Environmental Information (2022), doi:10.25921/fd45-gt74 (public domain)
- **Added names, disputed-area lines, polar and inset geography:** Natural Earth (public domain)
- **Additional towns:** GeoNames, www.geonames.org (CC BY 4.0)
- **Canals:** Natural Earth (public domain); the Grand, Erie and Kiel canals © OpenStreetMap contributors, www.openstreetmap.org/copyright (ODbL)
- **Sea-ice limits:** median ice edges 1981–2010, Sea Ice Index, version 4 (G02135), National Snow and Ice Data Center, doi:10.7265/a98x-0f50
- **Ocean currents:** lines traced through the mean surface current, from AVISO geostrophic currents (satellite altimetry, 1992–2009; NOAA CoastWatch ERDDAP, erdTAgeomday) and, near the equator, NOAA NCEP GODAS (1991–2020; NOAA PSL)
- **Undersea feature names:** IHO-IOC GEBCO Gazetteer of Undersea Feature Names, www.gebco.net
- **City populations:** United Nations, DESA, Population Division (2025), World Urbanization Prospects: The 2025 Revision (CC BY 3.0 IGO)
- **Biomes:** RESOLVE Ecoregions 2017; E. Dinerstein and others, An ecoregion-based approach to protecting half the terrestrial realm, BioScience 67 (2017), 534–545 (CC BY 4.0)
- **Plate boundaries:** P. Bird, An updated digital model of plate boundaries, Geochemistry, Geophysics, Geosystems 4 (2003), 1027; digital plates by Hugo Ahlenius, Nordpil (ODC-By). Earthquakes: U.S. Geological Survey, ANSS Comprehensive Catalog. Volcanoes: NOAA National Centers for Environmental Information, Volcano Location Database (public domain)
- **Type:** Alegreya, by Huerta Tipográfica; IM FELL Great Primer, by Igino Marini; Jacques Francois Shadow, by Cyreal; Castoro Titling, by Tiro Typeworks; and Source Sans 3 (SIL Open Font License); Patterson’s city and town names in his own Myriad Pro Condensed

Midnight Soundings draws its land and seabed relief, and its polar sea depths, from ETOPO 2022.
