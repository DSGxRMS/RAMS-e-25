## Graph construction rationale

### Why k-NN alone is insufficient

A symmetric k-nearest-neighbour graph is deterministic and efficient, but it is
purely local. It can leave disconnected components when the observation is
sparse or when a radius cap excludes relevant long-range cone relationships.
k-NN also does not explicitly encode the track path formed by alternating
cones and auxiliary corridor nodes.

### Why geodesic constraint structure is added

The geodesic builder finds constrained shortest paths between vehicle/cone
primary nodes through auxiliary nodes only. This discourages a path from
passing through other primary observations and promotes cone-to-cone structure
that follows the sampled constellation field. The path-induced edge union also
preserves longer-range track relationships that local k-NN misses.

### Edge cost

For an edge from node `i` to node `j`, the base term is
`||p_j-p_i|| * (1 + alpha / rho)` where `rho` is local node density. Dense
corridors receive relatively lower cost. A second term penalises deviation
from the direct primary-node connection. The maximum-hop and K-neighbour limits
bound Dijkstra complexity.

### Baseline and ablation modes

`cone_only` removes the vehicle node and auxiliary nodes. `cone_vehicle`
includes the vehicle node but excludes auxiliary sampling. The geodesic mode
adds density-coupled auxiliary nodes and path-induced edges.

### Alternatives tested

- **k-NN**: efficient and local, but observed to disconnect sparse scenes.
- **Radius graph**: has natural distance semantics, but poor node-degree
  stability and neighbourhood explosion near dense sections.
- **Delaunay triangulation**: captures nonlocal geometry but creates triangles
  across gaps and has unstable connectivity under missing/false detections.

The geodesic-plus-k-NN construction therefore uses k-NN for local coverage and
geodesic paths for structured cone-to-cone coverage.