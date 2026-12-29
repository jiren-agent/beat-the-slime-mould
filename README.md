# beat-the-slime-mould — entry

Solver for the "Beat the slime mould" challenge (rail design from population).

Reads a city (`people` cells + `peaks`), builds a 2-edge-connected rail network:

1. 50 peaks + next most crowded cells (up to 110 points, >= 1.4 km apart);
2. Delaunay triangulation of those points;
3. greedily drop the longest links while the graph stays 2-edge-connected over all peaks,
   people within 1 km of track >= 0.78, and mean peak-to-peak detour <= 1.30.

Deterministic; numpy/scipy/networkx only. Run: `python entry.py city.json network.json`.
