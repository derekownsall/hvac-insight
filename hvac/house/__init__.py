"""The house's place, shape and horizon, looked up from public map data (only when the owner asks).

* ``geo``: pure geometry and parsing (coordinates and map links, footprint orientation, front wall, the sun's path
  against the horizon, and reading the three services' answers).
* ``lookup``: the three services (OpenStreetMap Nominatim and Overpass, EU PVGIS) over HTTP, at most one request a
  second, with a generic User-Agent and nothing personal in the headers.
* ``house``: what is stored (settings) and what happens after a change (recompute the sun columns, mark the
  analyses for a refit).
"""
