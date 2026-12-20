# ADR 20261219: Local Corridor Knot Lifts, Tutte Planar Fallback, and Incremental $\mathbb{Z}_2$ TDA Persistence

## Status

Accepted

## Context

Two topological invariant regressions existed across `pure_math::knot_theory` and `pure_math::statistics::tda`:

1. **Knot diagram lifts and Reidemeister edits**:
   - `insert_rii_bigon_oriented` dropped outgoing segment waypoints and placed bigon crossings at fixed offsets, while `execute_riii_slide` reflected triangle vertices without respecting local clearance or trimming intruding exterior waypoints.
   - `compute_segment_z_tiers` and `build_cycle_knots` (introduced in [ADR 20261127](20261127-catmull-rom-lifts-and-ibig-bareiss-solvers.md)) elevated non-crossing 2D polyline overlaps onto flat $z \ge 0.58$ bridges, turning accidental 2D overlaps into spurious 3D over-crossings that corrupted Alexander/Jones polynomials and Gauss linking numbers on R-II trefoils, R-II Hopf links, and R-III torus knots.
   - `ClosedLink3D::from_braid_closure` checked `strand_spacing.is_finite()` without rejecting `strand_spacing <= 0.0`.
2. **TDA workspace persistence and metric/size bounds**:
   - `TdaFiltrationWorkspace::compute_persistence_into` paired intervals using a LIFO stack of Betti-number deltas (`update_births_and_deaths` / `flush_essential_births`) rather than incremental $\mathbb{Z}_2$ boundary pivots ([ADR 0035](0035-z2-boundary-reduction-persistent-homology.md) and [ADR 20261123](20261123-incremental-vietoris-rips-filtration.md)), swapping non-LIFO $H_1$ intervals and fusing simultaneous birth-death transitions on coarse grids.
   - `validate_distance_matrix` omitted zero-diagonal and symmetry checks, while `PointCloud3D::new` and `takens_delay_embedding_3d` omitted the `MAX_TDA_POINTS = 250` bound enforced on 2D and $N$-D clouds.

## Decision

1. **Local Corridor Routing, Tutte Planar Fallback, and Flat `z = 0` Lifts (`knot_theory/`)**:
   - Split segment waypoints at arc-length midpoints and route Reidemeister II bigons inside local clearance corridors; scale Reidemeister III reflections inside the triangle's local clearance disk and trim intruding exterior waypoints.
   - Replace $z$-tier bridge elevation in `diagram_lift/lift_tiers.rs` with a 2D overlap detector and Tutte barycentric planar embedding fallback on 2-subdivided, triangulated connected components (handling self-loops, multi-edges, and disconnected components cleanly).
   - Lift segment interiors at `z = 0.0` with collinear guard knots flanking the `+-Z_BRIDGE` crossing collars in `diagram_lift/lift_spline.rs`.
   - Reject `strand_spacing <= 0.0` with `KnotError::InvalidParameters` in `ClosedLink3D::from_braid_closure`.
2. **Exact Zero-Allocation Incremental $\mathbb{Z}_2$ Persistence (`statistics/tda/`)**:
   - Replace `component_births` and `hole_births` in `TdaFiltrationWorkspace` with `tree_edge_words` (spanning-forest bitset) and `row_death_diam` (recorded whenever `reduce_incremental_triangle` assigns a new pivot row).
   - Split `compute_persistence_into` into `workspace_persistence.rs` (keeping all files under the 500-line ceiling), delete the unused LIFO helpers in `persistence.rs`, and map exact $H_0$/$H_1$ intervals onto `radii` with zero heap allocations.
3. **Metric Symmetry, `MAX_TDA_POINTS` Enforcement, and Reusable Takens Buffer**:
   - Enforce `|d[i][i]| <= 1e-12` and `|d[i][j] - d[j][i]| <= 1e-12` in `validate_distance_matrix`.
   - Enforce `MAX_TDA_POINTS` (250) in `PointCloud3D::new` and `takens_delay_embedding_3d`.
   - Embed the 1600-point Lorenz scalar trace into a preallocated `takens_buf: Vec<Point3D>` in `VrChaosState` before farthest-point landmarking in `gui_workbench_pure_math`.

## Consequences

- **Positive**: Preserves exact Alexander, Jones, and linking invariants across all 341 3-strand braids and Reidemeister I/II/III 3D lift roundtrips; guarantees exact Elder-Rule $H_0$/$H_1$ persistence with zero heap allocation under `VerifiedAllocator`; keeps all certified public API signatures unchanged.
- **Negative / Trade-offs**: Diagrams with deliberate 2D overlaps trigger an $O(V)$ iterative Tutte relaxation during `lift_to_3d_link`, which is skipped entirely when the input 2D layout is already crossing-free.
