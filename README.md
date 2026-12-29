# beat-the-slime-mould — entry

Solver for the "Beat the slime mould" challenge (rail design from population).

Reads a city (`people` cells + `peaks`), builds a rail network:

1. 50 peaks + next most crowded cells (family A: up to 110 points >= 1.4 km apart;
   family B: up to 140 points >= 1.2 km apart);
2. Delaunay triangulation of those points;
3. greedily drop the longest links while the graph stays connected over all peaks
   without a bridge that splits the peaks (A: bridgeless; B: bridges into
   people-only branches allowed), people within 1 km of track >= 0.76, and mean
   peak-to-peak detour <= 1.34; all constraints are re-measured with the kit's own
   measures (coverage by 0.05 km edge sampling + 1 km KD-tree, scipy dijkstra
   detour, Tarjan bridges computed in-process);
4. twenty recipes (A/B x fixed seeds 0-9, seed perturbs the deletion order) run two
   at a time in two processes; the shortest valid network is written out.

Deterministic; numpy/scipy only (networkx no longer needed for the bridge test).
Run: `python entry.py city.json network.json`.
