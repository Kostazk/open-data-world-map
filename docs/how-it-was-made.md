# How the map was made

The map starts from Tom Patterson's public-domain Equal Earth political map. Everything else is added from open data and drawn by code. No image generator was used.

1. **Projection.** Every point of the base map is turned back into longitude and latitude, then projected again in Winkel Tripel, which fills a 3:2 canvas better. Lines are cut into short steps first so they follow the new curves. City symbols and names are moved whole, so their shape and spacing don't change. (`projections.py`)
2. **Relief and sea floor.** Each pixel of the print is looked up by its longitude and latitude, so no picture is stretched into place.
3. **Names.** Each added name comes from a source record. The most important go first, and each tries a set of positions round its symbol until it finds one that covers nothing. A name with no free place is left out. (`labels.py`)
4. **Coasts.** Fine lines run along the shores, as on engraved maps, and break where lettering crosses them. (`waterlines.py`)
5. **Currents and sea ice.** Currents are traced through measured flow, starting from a point on each current's core. The sea-ice limits are the 1981–2010 median edges. (`currents.py`, `sea_ice.py`)
6. **Checks.** After each build a script opens the finished PDF, reads the lettering back and compares every letter with what was meant: the right character, in the right place, with nothing extra. The demo runs the same check.

Steps 1, 3, 4, 5 and 6 use the tools in `mapkit/`. The rest of the build (re-projecting the base artwork, colours, relief, the large spread-out titles, the frame, the insets and the print file) isn't in this repository, but I share it for genuine non-commercial projects: message [u/Kostaz](https://www.reddit.com/user/Kostaz) on Reddit.
