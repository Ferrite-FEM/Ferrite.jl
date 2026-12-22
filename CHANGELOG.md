# Ferrite changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

 - `addcellset!` has a new keyword argument `condition` (`:all`, `:any` or `:center`) for
   selecting cells based on all nodes, any node, or the physical cell center, respectively.
   The `:center` condition makes complementary predicates partition the grid. The existing
   `all` keyword argument is unchanged. ([#1463])
 - `FacetValues` now support triangles and quadrilaterals embedded in 3D, i.e. with a
   geometric interpolation such as `Lagrange{RefTriangle, 1}()^3`. ([#1573])
 - `write_solution`, `write_cellset`, `write_facetset`, and `write_nodeset` now support
   `prefix` and `suffix` keyword arguments to customize exported data names. ([#1308],
   [#1570])
 - New cell type `QuadraticWedge` (18 nodes) with geometric interpolation
   `Lagrange{RefPrism, 2}()`, including VTK export. Gmsh "Prism 18" elements can be
   imported as `QuadraticWedge` with FerriteGmsh (see
   [FerriteGmsh.jl#61](https://github.com/Ferrite-FEM/FerriteGmsh.jl/pull/61)). ([#1538])
 - New `AffineConstraint(entries, b)` constructor for an equation `∑ a[j] u[j] = b`
   between dofs without a designated constrained dof. `close!` picks the dof to eliminate,
   skipping already constrained dofs and preferring dofs that appear in few other
   constraints (to avoid fill-in); `prefer = dof` biases the choice. Useful for e.g. mean
   value constraints combined with periodic boundary conditions. Note that the coefficients
   are on opposite sides of the equation in the two forms: `AffineConstraint(1, [2 => 2.0],
   1.0)` (`u[1] = 2u[2] + 1`) corresponds to `AffineConstraint([1 => 1.0, 2 => -2.0], 1.0)`.
   ([#1541])
 - New function `interfaceskeleton(topology, grid)` returning the *interfaces* of the
   grid (the interior facets, i.e. the subset of `facetskeleton` shared between two
   cells) as a `Vector` of facet pairs `(facet_here, facet_there)`. Like the facet
   skeleton the result is cached in the topology. `InterfaceIterator` now iterates this
   materialized skeleton, and gains methods taking an explicit subset of it,
   `InterfaceIterator(grid_or_dh, set)`, analogous to passing a cellset to
   `CellIterator`. ([#1522])
 - `create_coloring` can now also color boundary facets and interfaces, for
   multithreading assembly loops over facets (`FacetIterator`) and interfaces
   (`InterfaceIterator`, e.g. interface terms in DG methods). The kind of loop is
   determined by the element type of the set passed: cells (`Int`, e.g. a cellset, as
   before), facets (`FacetIndex`, e.g. a facetset), or interfaces
   (`NTuple{2, FacetIndex}`, e.g. `interfaceskeleton` or a subset of it). The returned
   colors partition the set such that concurrent assembly of the items within one color
   is safe. ([#1559])
 - New methods `create_coloring(dh::DofHandler, [ch::ConstraintHandler], set)` for exact
   coloring based on the dofs that the items write to: two items conflict if and only if
   they write to a common dof. This typically results in fewer colors than the
   (conservative, node based) grid coloring, e.g. for discontinuous fields (a single color
   for cells) or fields with dofs only on facets or edges (e.g. `Nedelec`). Passing a
   `ConstraintHandler` accounts for condensation of affine constraints during assembly
   (`apply_assemble!`), e.g. for periodic boundary conditions, where items writing to a
   common master dof conflict even when far apart in the mesh. The new type
   `AssemblyConflicts`, constructed from a grid or a `DofHandler` (and optionally a
   `ConstraintHandler`), holds the conflicts between cells and can be passed to
   `create_coloring` to color multiple sets (e.g. both the cells and the interfaces)
   without recomputing them. See the updated
   [multithreaded assembly how-to](https://ferrite-fem.github.io/Ferrite.jl/dev/howto/threaded_assembly/)
   for usage. ([#1559])
 - New function `task_local_copy` for duplicating data structures such that they can be
   used concurrently from multiple tasks, e.g. for multithreaded assembly. Only data that
   is modified during assembly (internal buffers) is duplicated, while e.g. the global
   matrix and vector of assemblers and the grid and `DofHandler` of caches are shared.
   Methods are defined for `CellValues`, `MultiFieldCellValues`, `FacetValues`,
   `InterfaceValues`, `PointValues`, `CellCache`, `FacetCache`, `InterfaceCache`, the
   assemblers returned by `start_assemble` (including atomic assemblers), and dense
   arrays. See the [howto on multithreaded
   assembly](https://ferrite-fem.github.io/Ferrite.jl/dev/howto/threaded_assembly/) for
   example usage. ([#1070])
 - `ProjectedDirichlet` now supports zero-valued conditions for 3D H(curl) interpolations
   (e.g. `Nedelec{RefTetrahedron, 1}`), by passing `Returns(zero(Vec{3}))` as the
   function. ([#1232])
 - New functions `interface_dof_range(ic, field)` and `ndofs_per_interface(ic)` for
   interface terms in the stacked dof layout of `interfacedofs(ic)`. `interface_dof_range`
   returns an `InterfaceDofRange` with the positions of a field's dofs in the stacked
   local matrix (`r.here`/`r.there` for the two sides), also across `SubDofHandler`s, and
   can be passed directly to `function_value` etc. Both also accept a `DofHandler` with a
   single `SubDofHandler`, for use outside the interface loop. ([#1433], [#1556])
 - `L2Projector` gains a `solver` keyword argument, with the (public, but not exported)
   options `Ferrite.L2SolverCG` and `Ferrite.L2SolverCholesky`. The new default,
   `L2SolverCG`, stores only the mass matrix and solves the projection with
   Jacobi-preconditioned conjugate gradients, instead of storing a Cholesky
   factorization. This uses much less memory for large 3D meshes (e.g. 16 MB
   instead of 1 GB for 69k quadratic tetrahedron dofs) and makes `close!` much faster, at
   the cost of an iterative solve in each `project` call. Projected values therefore
   change at the level of the solver tolerance (`reltol = 1e-10` by default). The previous
   behavior is available with `solver = Ferrite.L2SolverCholesky()`, which can be faster
   when the same projector is used for many `project` calls. The tolerances of
   `L2SolverCG` can be overridden per call with the `reltol` and `maxiter` keyword
   arguments of `project`. ([#1554])
 - `FacetValues` now supports multiple fields sharing quadrature rule and geometric
   interpolation, in the same way as `CellValues`, e.g.
   `FacetValues(fqr, (u = ipu, p = ipp))` with shape function queries on `fv.u` and
   `fv.p`. The type parameters of `FacetValues` have changed (internal, but may affect
   code dispatching on them). ([#1472])
 - `InterfaceValues` now supports multiple fields, e.g.
   `InterfaceValues(fqr, (u = ipu, p = ipp))`. The shape and function evaluation functions,
   e.g. `shape_value_jump(iv.u, qp, i)` and
   `function_value_average(iv.p, qp, ue, interface_dof_range(ic, :p))`, are called on
   `iv.u` and `iv.p`, and geometric quantities such as `getnormal` on `iv`. ([#1561])
 - Hessians in `CellValues` (`update_hessians = true`) are now supported for embedded
   elements, i.e. curves in 2D and 3D and surfaces in 3D.
   ([#1558])
 - `CellValues`, `FacetValues` and `InterfaceValues` can now be constructed without any
   function interpolations, by passing an empty `NamedTuple`, e.g.
   `CellValues(qr, (;), ip_geo)`. Such values only evaluate the geometric mapping, for
   when only geometric quantities (`getdetJdV`, `spatial_coordinate`, `getnormal`) are
   needed. Previously, this errored. ([#1579])
 - New functions `spatial_volume(cv)`, `spatial_centroid(cv, x)` and
   `spatial_area_vector(fv)` computing the volume (area for facets), the centroid, and the
   area vector ∫ n dΓ of the cell or facet that the values were last reinitialized for. The
   results are computed by quadrature, and are exact if the quadrature rule integrates the
   geometric mapping exactly, see the docstrings for sufficient rules. ([#1580])

### Deprecated

 - `Base.copy` for `CellValues`, `MultiFieldCellValues`, `FacetValues`,
   `InterfaceValues`, `FunctionValues`, `GeometryMapping`, interpolations, and
   quadrature rules has been deprecated in favor of `task_local_copy`. Note that, unlike
   the previous `copy` methods, `task_local_copy` also duplicates the quadrature rule.
   ([#1070])
 - `dof_range(ic::InterfaceCache, field)` is deprecated in favor of
   `interface_dof_range(ic, field)`; the old tuple return value is `(r.here, r.there)`.
   ([#1433], [#1556])
 - The `InterfaceValues` methods of `function_value`, `function_gradient` etc. that take
   two separate dof ranges are deprecated: pass the `InterfaceDofRange` from
   `interface_dof_range(ic, field)` instead. ([#1433], [#1556])
 - The positional `suffix` argument of `write_solution` (for both `VTKGridFile` and
   `VTKHDFGridFile`) is deprecated in favor of the `suffix` keyword argument, i.e.
   `write_solution(vtk, dh, u, "_x")` should be replaced with
   `write_solution(vtk, dh, u; suffix = "_x")`. ([#1308], [#1570], [#1574])

### Changed

 - `Lagrange` (and thus `DiscontinuousLagrange`) interpolations of order 3 and higher now
   use Gauss–Lobatto–Legendre (GLL) based nodes instead of equispaced nodes:
   tensor-product GLL nodes for `Lagrange{RefQuadrilateral, 3}` and
   `Lagrange{RefHexahedron, 3}`, and the GLL-warped nodes of Basix (`gll_warped`) for
   `Lagrange{RefTriangle, 3/4/5}` and `Lagrange{RefTetrahedron, 3/4}`. The nodes on each
   edge are the 1D GLL points for all reference shapes, so mixed grids remain conforming.
   The dof numbering is unchanged, but the shape functions, and hence nodal values, differ.
   ([#1385], [#1523])
 - `CellValues` now supports multiple fields sharing quadrature rule and geometric
   interpolation by passing a `NamedTuple` of interpolations, e.g.
   `CellValues(qr, (u = ipu, p = ipp))`. This merges `MultiFieldCellValues` into
   `CellValues`; `MultiFieldCellValues` remains as an alias for this case and behaves as
   before. The type parameters of `CellValues` have changed (internal, but may affect
   code dispatching on them). ([#1469])

### Fixes

 - Untangle the tangled `AffineConstraints` in `close!` ([#1327])
 - Untangling of `AffineConstraint`s in `close!` no longer scales quadratically with the
   number of tangled constraints (substitution in topological order instead of a global
   sparse solve). Untangled coefficients are sorted by dof.
 - Symmetric CSC assembly now rejects incompatible row/column dof lists and
   lower-triangle storage before modifying the system. Constraint application also
   rejects unsupported lower-triangle CSC storage.
 - Constraint matrices correctly account for affine constraints with prescribed masters.
 - CSC and CSR assembly correctly accumulate repeated interface dofs.
 - Fixed the single-argument `InterfaceValues(facetvalues)` constructor.
 - L2 projection supports complex scalar and tensor data.
 - `ArrayOfVectorViews` validates offsets before constructing unchecked views.
 - `write_cell_data` supports cell-wise `SymmetricTensor` data. ([#768], [#1374], [#1375])
 - Sparsity patterns created with `keep_constrained = false` now include the entries that
   local condensation (e.g. `apply_assemble!`) writes to for affine constraints whose
   master dofs are in other cells, e.g. periodic boundary conditions. Previously this
   resulted in a `SparsityError`. ([#1470], [#1546])
 - The default left-hand-side quadrature rule of `L2Projector` for `Lagrange`
   interpolations on prisms and pyramids now has enough points to make the mass matrix
   positive definite. Previously, `close!` could throw a `PosDefException` for e.g.
   `Wedge` grids. ([#1554])
 - The warning about adding a `Dirichlet` constraint to a nodeset with sub-/super-parametric
   approximations is now only shown once per session instead of for every constraint.
   ([#1487])

### Performance

 - `InterfaceIterator` caches topology lookups, avoiding quadratic traversal for grids
   with abstract cell storage. Recreate the iterator after changing the grid or topology.
 - L2 right-hand-side assembly avoids temporary row-slice allocations.
 - Creating sparsity patterns and matrices with affine constraints (e.g. periodic boundary
   conditions), i.e. `allocate_matrix(dh, ch)`, `add_sparsity_entries!(sp, dh, ch)` and
   `add_constraint_entries!`, is faster. ([#1547])
 - Creating sparsity patterns and matrices with `algebraic_couplings`, i.e.
   `allocate_matrix(dh; algebraic_couplings)` and `add_sparsity_entries!`, is faster and
   uses less memory. ([#1548])
 - Creating VTK files (`VTKGridFile` and `VTKHDFGridFile`) is faster and allocates less
   memory. ([#1107], [#1549])
 - `project` with an `L2Projector` is faster (2–5× for typical meshes) and allocates
   much less memory. ([#1553])

### Documentation

 - The boundary conditions topic guide has a new section on Robin boundary conditions,
   covering the weak form and how to assemble the contributions. ([#762], [#774], [#1534])
 - The tutorials, how-tos and gallery examples now extract the element values without
   allocating, using a preallocated element vector and `ue .= @view u[celldofs(cell)]`.
   ([#341], [#1540])

## [v1.7.0] - 2026-08-31

### Added
 - Added mesh-free [`AlgebraicVariable`s](https://ferrite-fem.github.io/Ferrite.jl/dev/topics/algebraic_variables/)
   and coupling descriptors for small global unknowns such as Lagrange multipliers and
   homogenized quantities. See the documentation for details. ([#1422])
 - `ExclusiveTopology` now supports grids with mixed reference dimensions (e.g. a 3D grid
   containing both `Hexahedron` and `Quadrilateral` cells). Mixed-dimensional connections
   are stored in `vertex_vertex_neighbor`, `edge_edge_neighbor`, and `face_face_neighbor`
   according to the shared entity, and can be queried with `VertexIndex`, `EdgeIndex`,
   `FaceIndex`, and (per cell) `FacetIndex`. The bulk operations `facetskeleton` and
   `get_facet_facet_neighborhood` remain unsupported for such grids, since they assume a
   common facet dimension across the whole grid. ([#843])
 - Experimental CUDA GPU support for assembly using type-stable, non-allocating element
   routines. ([#1291])
 - Atomic assembly (`start_assemble(K, f; atomic = true)`) now supports `Float16` and
   `Complex` of `Float16`/`Float32`/`Float64` as value types, in addition to `Float32`
   and `Float64`. ([#1474])
 - `apply!` and `apply_zero!` now work for a `BlockMatrix`, including condensation of affine
   constraints. Previously constraints could only be applied to a blocked system with
   `apply_assemble!`. Blocks in either of the sparse formats Ferrite supports (`SparseMatrixCSC`
   and `SparseMatrixCSR`) work, and so does any custom format implementing the internal
   interface documented in the devdocs on assembly -- that interface is now phrased in terms of
   explicit constraint data and index offsets, so the same methods serve a matrix on its own and
   as a block of a blocked matrix, and the BlockArrays extension contains no format specific
   code. As part of this, `apply!` and `apply_zero!` dispatch on `AbstractMatrix` rather than
   `AbstractSparseMatrix`. ([#1489])
 - `apply!` on a `SparseMatrixCSR` now supports affine constraints, which previously threw
   `"condensation of ::SparseMatrixCSR{...} matrix not supported"`. ([#1489])

### Fixes
 - Atomic assembly support for BlockAssembler. ([#1452])
 - `apply_assemble!` now respects the assembler's atomic mode when non-local affine
   constraints write directly to the global matrix and vector. ([#1465])
 - Assembling into a `BlockMatrix` is no longer orders of magnitude slower than assembling
   into an unblocked matrix. The `BlockAssembler` cached the cell dofs as `BlockIndex{1}`,
   which is not a concrete type, so the scatter loop was type unstable and allocated ~8
   times per matrix entry. It now splits the cell dofs into their blocks and scatters each
   block through `Ferrite._assemble_inner!`, i.e. the same routine the CSC and CSR
   assemblers use, and assembles without allocating. ([#1489])
 - `add_interface_entries!` (and thereby `interface_coupling` builds) no longer errors for
   grids where some cells are not covered by any `SubDofHandler`: an uncovered cell has no
   dofs and contributes no interface entries, but the covered side of such an interface
   still gets its same-side entries. ([#1490])
 - `add_sparsity_entries!` (and thereby `allocate_matrix`) now guarantees that passing
   `interface_coupling` adds the requested interface entries: the `topology` keyword
   argument is now optional and, when not passed, constructed from the grid (previously
   `interface_coupling` without `topology` was silently ignored). Passing an existing
   topology is still recommended for performance reasons, in particular since one is
   typically needed for `InterfaceIterator` in the assembly loop anyway. Calls that pass
   both keyword arguments behave exactly as before. ([#1468])

### Performance
 - `create_coloring` is significantly faster: the incidence matrix construction and the
   zone coloring of the workstream algorithm are now multithreaded, and remaining serial
   parts use flat arrays instead of `Dict`/`Set` based bookkeeping. Representative
   speedups for 200k-400k cell grids: 3-10x serial, and another 2-3x with 8 threads. The
   resulting coloring is independent of the number of threads, and unchanged for cellsets
   that iterate in ascending order. For unordered cellsets (e.g. `Set`) the coloring is
   now deterministic and may differ from previous releases. ([#1475])
 - Creating a sparsity pattern, and allocating a matrix from it, is now significantly faster:
   typically 3-8x for builds without interface entries (the more so when `coupling` and/or
   `keep_constrained = false` are used) and 10-25x for builds with `interface_coupling`
   (e.g. DG), at roughly half the peak memory use. This applies to all entry points
   (`allocate_matrix`, `add_sparsity_entries!`, ...) and the resulting patterns and
   matrices are unchanged. ([#1397], [#1490])
 - Building a `SparsityPattern` and instantiating a `SparseMatrixCSC` or `SparseMatrixCSR`
   from it is now multithreaded. ([#1481])
 - Faster `ExclusiveTopology` construction (about 1.5x for hexahedral and 1.7x for
   tetrahedral grids), `vertex_star_stencils` (roughly 30x), and `getneighborhood` with an
   `EdgeIndex` (roughly 4x). ([#1466])

### Internal changes
 - `SparsityPattern` has been rewritten: all rows are now stored in a single contiguous
   buffer and filled by an exact-counting fast path with lazily sorted rows (also for builds
   on patterns with pre-existing entries, which are kept and deduplicated). The internal
   `FastSparsityPattern` (from [#1302]) and the internal `Ferrite.PoolAllocator` module have
   been removed. ([#1397])
 - The documented contract of `Ferrite.eachrow(sp[, row])` for `AbstractSparsityPattern` now
   states that column indices are iterated in sorted order. ([#1397])

### Documentation
 - New tutorial: Stress-driven computational homogenization, where the macroscopic
   strain is an unknown algebraic variable and the prescribed average stress acts as
   the load, including a blocked-matrix Schur complement solve of the coupled system.
   ([#1396])
 - The Stokes flow tutorial now also implements the boundary mean value constraint by
   retaining the Lagrange multiplier as an algebraic variable, as an alternative to
   eliminating it with an `AffineConstraint`. ([#1422])

## [v1.6.0] - 2026-08-02

### Added
 - `PointEvalHandler` can assign points slightly outside the grid to a nearby cell with
   the new keyword argument `extrapolation_tolerance`, such that evaluation extrapolates
   from that cell. ([#1238])
 - The point search of `PointEvalHandler` can be restricted to a subdomain with the new
   keyword argument `cellset`. This is required for correct results when evaluating fields
   that are only defined on a subdomain, or that are discontinuous across subdomain
   interfaces. In addition, `evaluate_at_points` now warns when points are assigned to
   cells where the evaluated field is not defined. ([#1181])
 - `PointEvalHandler` now supports grids with `Wedge` and `Pyramid` cells; previously the
   point search threw a `MethodError` for these cell types. ([#1434])
 - Adaptive mesh refinement (AMR) for quadrilateral and hexahedral (linear) grids via a `p4est`-style
   forest of octrees (`ForestBWG`), constructed from any conforming `Quadrilateral`/`Hexahedron`
   `Grid` (structured or unstructured, including rotated neighboring cells). Marked cells can be
   refined (`refine!`), coarsened (`coarsen!`, `refine_and_coarsen!`) or refined uniformly
   (`refine_all!`); `balanceforest!` restores the 2:1 balance across faces, edges and
   corners (also across tree boundaries) that materialization requires. `creategrid` then
   materializes the forest into a `NonConformingGrid`, reconstructing the cell- and facet-sets
   of the base grid and recording the hanging-node constraints, which are applied by
   adding a `ConformityConstraint` per field to the `ConstraintHandler` (multiple fields and
   `InterfaceValues` on hanging interfaces via `facetskeleton` are supported). The
   feature is experimental: the API may change in minor releases without following semantic
   versioning. See the new AMR topic guide, the adaptive heat equation tutorial and the adaptive
   linear elasticity gallery example. ([#780])
 - New quadrature rule type `:polyquad` for `RefTetrahedron` supporting orders 1 to 10, with
   positive weights and points strictly inside the reference tetrahedron (Witherden and
   Vincent, 2015). This is the same family of rules already used for `RefPrism` and
   `RefPyramid`, and extends tetrahedral quadrature beyond the previous maximum order 5 of
   the Keast rules. ([#1389])
 - New interpolations `Lagrange{RefTetrahedron, 3}`, `Lagrange{RefTetrahedron, 4}` and
   `Lagrange{RefHexahedron, 3}`. ([#1343])
 - Dof distribution now supports interpolations with multiple nodal dofs on faces shared
   between cells (e.g. `Lagrange{RefTetrahedron, 4}`) by taking the relative orientation
   (rotation and flip) of the face into account. The interpolation has to follow a specific
   tensor product ordering of the dofs, as described in the devdocs. ([#1343])
 - `start_assemble(K, f; atomic = true)` returns an assembler that accumulates into `K`
   and `f` using atomic additions (supported for `SparseMatrixCSC`, `Symmetric`-wrapped
   `SparseMatrixCSC`, and `SparseMatrixCSR`, with eltypes `Float32`/`Float64`). This
   makes it safe to assemble from multiple concurrent tasks without partitioning the
   cells into independent sets ("grid coloring"), at the cost of some accumulation
   overhead and non-deterministic (but correct up to summation order) results. See the
   updated [howto on multi-threaded
   assembly](https://ferrite-fem.github.io/Ferrite.jl/stable/howto/threaded_assembly/).
   ([#1417])
 - `VTKHDFGridFile` for exporting to the HDF5-based VTKHDF file format via the
   new package extension for [VTKHDF.jl](https://github.com/Ferrite-FEM/VTKHDF.jl).
   A whole simulation can be stored in a single file, with the grid written
   only once for time series on a fixed mesh. ([#1381])

### Changed
 - `interface_coupling` in `allocate_matrix`/`add_sparsity_entries!`/`add_interface_entries!`
   is now self-sufficient for interface assembly: `interface_coupling[i, j] = true` creates
   entries for *every* (test dof of field `i`, trial dof of field `j`) pair within the union
   of the dofs of the two cells sharing an interface. Previously, pairs where either dof was
   shared between the two cells (continuous interpolations), as well as pairs where both
   dofs belong to the same cell, were left to the cell `coupling` to provide, so assembling
   interface terms with nonzero values at shared dofs (e.g. flux-type couplings of
   continuous fields) could hit missing sparsity pattern entries when a restricted cell
   `coupling` was used. Patterns built with full cell coupling (the default,
   `coupling = nothing`) are unchanged; the additional entries appear only for `topology`
   builds that combine a restricted cell `coupling` with `interface_coupling`. ([#1432])
 - The compat bound for OrderedCollections.jl has been widened to allow version 2.
   ([#1355])

### Documentation
 - Code blocks in the documentation now have line numbers, and individual lines can be
   selected and linked to, similar to code on GitHub. ([#1415])
 - The figures for the documentation are now programmatically generated and made to have a
   consistent look. ([#1382], [#1421])
 - New tutorial: Elastodynamics and modal analysis of a cantilever beam (mass matrix,
   generalized eigenvalue problem, Rayleigh damping, Newmark time integration). ([#1387])
 - Add adaptive mesh refinement tutorials (heat equation and linear elasticity) and a developer
   documentation page describing the `p4est` implementation. ([#780])
 - New tutorial on Darcy flow using H(div)-conforming Raviart-Thomas elements ([#1388])
 - Tutorials and howtos now zero the local matrix and vector outside of the element routine
   to better reflect recommended practice. ([#1376], [#1423], [#1438])
 - Fix bugs in the linear shell tutorial ([#1380]) and in the incompressible
   hyperelasticity gallery example ([#1379]), and update the topology optimization gallery
   example ([#1035]).

### Fixes
 - `PointValues` can now be reinitialized with the current cell, enabling evaluation of
   interpolations with non-identity mappings such as Nedelec and Raviart-Thomas elements.
   ([#1420])
 - `FacetIterator` now works with `AbstractVector{FacetIndex}` and `AbstractSet{FacetIndex}` inputs as documented, instead of requiring an `OrderedSet` ([#1384])
 - `ProjectedDirichlet` now updates the correct dofs when the constrained field is not the first
   field in the `DofHandler`; previously the dof lookup ignored the field offset in the cell dof
   vector (typically causing a `KeyError` during `update!`) ([#1393])
 - The error thrown when assembling into a matrix entry that is missing from the sparsity
   pattern now reports the row that is actually missing, rather than an unrelated row that
   happened to be stored in the same column ([#1414])
 - Asymmetric `interface_coupling` masks in `allocate_matrix`/`add_interface_entries!` now
   follow the same convention as the cell `coupling`: `interface_coupling[i, j] = true`
   creates entries in the blocks (rows of field `i`) × (columns of field `j`) for both
   orientations of every interface. Previously `interface_coupling[i, j] = true` created
   entries in both the `(i, j)` and the transposed `(j, i)` block, and the result could
   depend on the (internal) orientation of the interface. Symmetric masks, for which the
   two conventions coincide, are not affected. In addition, interface entries are no
   longer computed twice for interfaces where both cells belong to the same
   `SubDofHandler`. ([#1428])
 - Fix bug applying the transpose operation in condensation of `AffineConstraints`. This bug gave
   silently wrong results when used on non-symmetric system matrices, but did not affect system matrices
   that were symmetric ([#1426])
 - `PointIterator` now works for grids with mixed cell types; previously the constructor
   threw an error. ([#1434])
 - `show` of a `PointEvalHandler` for which no points were found no longer throws.
   ([#1434])

### Performance
 - The point search in `PointEvalHandler` no longer searches candidate cells more than once
   per point, and the node-to-cell map is now built in a single pass over the cells.
   ([#1434])

## [v1.5.0] - 2026-07-13

### Fixes
 - Make default `edgedof_indices` and `facedof_indices` implementation work for externally defined interpolations ([#1365])

### Added
 - Support generating embedded 2D-grids by passing coordinates `x::Vec{3}` with 2D reference shapes. Note: New calculation of node position leads to slight floating point precision differences in node positions. ([#1367])

### Documentation
- Landau example in code gallery now shows how to use DifferentiationInterface and HyperHessians as a backend. (#1345)

## [v1.4.1] - 2026-06-17

### Fixes
 - Make `shape_symmetric_gradient` work for `PointValues` ([#1325])
 - Make the internal function `getlowerorder` work for `VectorizedInterpolation` ([#1335])

### Documentation
 - The quasi-incompressible hyperelasticity example now uses `MultiCellValues`. (#1346)

### Performance
 - Distributing DoFs got a small performance gain by `sizehint`ing dictionaries, avoiding
   excessive rehashing (#1342)
 - Small performance improvement to `SparseMatrixCSR` and `SparseMatrixCSR` assembly by avoiding
   some reduction operations. (#1341)

### Documentation
 - Update Navier-Stokes example to the new OrdinaryDiffEq v7 release (#1350)

## [v1.4.0] - 2026-04-20

### Added
 - Add `MultiFieldCellValues` as a `FEValues` object optimized for problems with multiple
   fields. ([#872])
 - Embedded elements now return mixed tensors
   ([https://github.com/Ferrite-FEM/Tensors.jl/pull/236]) instead of static arrays.
   ([#1286])
 - `facedof_indices` and `edgedof_indices` are now generated by default. ([#1293])
 - Widen interfaces to allow more vector types ([#1252])
 - Assembly of rectangular matrices. ([#1279])

### Fixes
- The result of grid coloring is now not dependent on iteration order of dictionaries and
  sets. This may change the coloring obtained from `create_coloring` compared to previous
  Ferrite versions. ([#1295])

### Performance
 - Simplify `InterfaceIterator`. ([#1281])
 - The default `allocate_matrix` call has been optimized using specialized code paths.
   ([#1302])
 - Remove redundant views in `InterfaceValues`. ([#1306])
 - Optimize `apply!` call on constraint handler. ([#1310])

### Documentation
 - Fix typos in the tutorials. ([#865], [#1268], [#1271], [#1278], [#1298], [#1313])
 - Replace incorrect `threadid` calls with recommended threading approach in Landau example
   ([#1294])

### CI
 - Add typo checker to CI. ([#865])
 - Add changelog check to CI. ([#1321])
 - Update actions. ([#1314], [#1315])

## [v1.3.0] - 2026-01-09

### Added
 - New function `Ferrite.write_facetset` for exporting facet sets to VTK. ([#1132], [#1259])

### Documentation
 - Fix errors in incompressible elasticity tutorial. ([#1251])
 - Add utility for downloading meshes (and other assets) for tutorials. ([#1037])

## [v1.2.0] - 2025-11-14

### Added
 - Support for directly assembling to `SparseMatrixCSR` (from `SparseMatricesCSR.jl`). ([#864])
 - Enhance `generate_grid` to support outputting line meshes embedded in two and three
   spatial dimensions. ([#1122], [#1214])

### Fixes
 - Fix L2 projection of tensor fields on discontinuous interpolations. ([#1197], [#1198])
 - Fix VTK output of tensor data in embedded domains. ([#1212], [#1213])
 - Fix VTK nodal output for discontinuous output. ([#1194])
 - Fix `facetskeleton` for mixed grids. ([#1223])
 - Fix normal vector computation for boundary integration in embedded domains. ([#1226],
   [#1235])
 - Relax vector input type from `Vector` to `AbstractVector` in `evaluate_at_points!`.
   ([#1183])

### Documentation updates
 - Extended assembly docs with information on how to support direct assembly into new matrix
   types. ([#864])
 - Add a list of research papers where Ferrite was used for simulations. Please add
   your paper! ([#1221])
 - Add section on global and local DoF numbering. ([#1089])
 - Fix some typos and grammar ([#1210], [#1224], [#1228])

## [v1.1.0] - 2025-05-01

### Added
 - New vector interpolations for H(div) and H(curl) spaces (`Nedelec`, `RaviartThomas`,
   `BrezziDouglasMarini`). ([#1045],[#1162])
 - New boundary condition type, `ProjectedDirichlet`, for H(div) and H(curl) interpolations. ([#1151])
   It can be added to a constraint handler the same way as for a regular `Dirichlet`.
 - Support for exporting discontinuous fields to VTK. ([#867])
   This happens automatically when a DofHandler with a discontinuous field is used
   to construct the `VTKGridFile`, but can be requested with the `write_discontinuous`
   keyword argument.

### Fixes
 - `addboundaryfacetset` has been fixed for mixed grids. ([#1176])
 -  `evaluate_at_grid_nodes` now respects the precision of the input dof vector. ([#1044])

### Removed
 - The deprecated third type parameter for interpolations has been removed. ([#1083])
   Old code which tries to use three parameters will now throw the somewhat cryptic error:
   ```
   julia> Lagrange{2, RefCube, 1}()
   ERROR: too many parameters for type
   ```

### Documentation updates
 - A comparison between different assembly strategies have been added to the docs. ([#1063])
 - The affine constraints docs have been extended. ([#1146])

### Other
 - Ferrite now uses [Runic.jl](https://github.com/fredrikekre/Runic.jl) for code formatting.
   ([#1096])
 - Ferrite now supports `ForwardDiff` v1. ([#1178])

## [v1.0.0] - 2024-09-30

Ferrite version 1.0 is a relatively large release, with a lot of new features, improvements,
deprecations and some removals. These changes are made to make the code base more consistent
and more suitable for future improvements. With this 1.0 release we are aiming for long time
stability, and there is no breaking release 2.0 on the horizon.

Unfortunately this means that code written for Ferrite version 0.3 will have to be updated.
All changes, with upgrade paths, are listed in the sections below. Since these sections
include a lot of other information as well (new features, internal changes, ...) there is
also a dedicated section about upgrading code from Ferrite 0.3 to 1.0 (see below) which
include the most common changes that are required. In addition, in all cases where possible,
you will be presented with a descriptive error message telling you what needs to change.

Deprecations for 1.0 will be removed during the 1.x release series. When upgrading old code
it is therefore recommended to use Ferrite 1.0 as a first stepping stone since this release
contain descriptive deprecation error messages that might not exist in e.g. Ferrite version
1.2.

### Upgrading code from Ferrite 0.3 to 1.0

This section give a short overview of the most common required changes. More details and
motivation are included in the following sections (with links to issues/pull request for
more discussion).

- **Interpolations**: remove the first parameter (the reference dimension) and use new
  reference shapes.

  Examples:
  ```diff
  # Linear Lagrange interpolation for a line
  - Lagrange{1, RefCube, 1}()
  + Lagrange{RefLine, 1}()

  # Linear Lagrange interpolation for a quadrilateral
  - Lagrange{2, RefCube, 1}()
  + Lagrange{RefQuadrilateral, 1}()

  # Quadratic Lagrange interpolation for a triangle
  - Lagrange{2, RefTetrahedron, 2}()
  + Lagrange{RefTriangle, 2}()
  ```

  For vector valued problems it is now required to explicitly vectorize the interpolation
  using the new `VectorizedInterpolation`. This is required when passing the interpolation
  to `CellValues` and when adding fields to the `DofHandler` using `add!`. In both of these
  places the interpolation was implicitly vectorized in Ferrite 0.3.

  Examples:
  ```julia
  # Linear Lagrange interpolation for a vector problem on the triangle (vector dimension
  # same as the reference dimension)
  ip_scalar = Lagrange{RefTriangle, 1}()
  ip_vector = ip_scalar^2 # or VectorizedInterpolation{2}(ip_scalar)
  ```

- **Quadrature**: remove the first parameter (the reference dimension) and use new reference
  shapes.

  Examples:
  ```diff
  # Quadrature for a line
  - QuadratureRule{1, RefCube}(quadrature_order)
  + QuadratureRule{RefLine}(quadrature_order)

  # Quadrature for a quadrilateral
  - QuadratureRule{2, RefCube}(quadrature_order)
  + QuadratureRule{RefQuadrilateral}(quadrature_order)

  # Quadrature for a tetrahedron
  - QuadratureRule{3, RefTetrahedron}(quadrature_order)
  + QuadratureRule{RefTetrahedron}(quadrature_order)
  ```

- **Quadrature for face integration (FacetValues)**: replace `QuadratureRule{dim-1,
  reference_shape}(quadrature_order)` with
  `FacetQuadratureRule{reference_shape}(quadrature_order)`.

  Examples:
  ```diff
  # Quadrature for the facets of a quadrilateral
  - QuadratureRule{1, RefCube}(quadrature_order)
  + FacetQuadratureRule{RefQuadrilateral}(quadrature_order)

  # Quadrature for the facets of a triangle
  - QuadratureRule{1, RefTetrahedron}(quadrature_order)
  + FacetQuadratureRule{RefTriangle}(quadrature_order)

  # Quadrature for the facets of a hexhedron
  - QuadratureRule{2, RefCube}(quadrature_order)
  + FacetQuadratureRule{RefHexahedron}(quadrature_order)
  ```

- **CellValues**: replace usage of `CellScalarValues` *and* `CellVectorValues` with
  `CellValues`. For vector valued problems the interpolation passed to `CellValues` should
  be vectorized to a `VectorizedInterpolation` (see above).

  Examples:
  ```diff
  # CellValues for a scalar problem with triangle elements
  - qr = QuadratureRule{2, RefTetrahedron}(quadrature_order)
  - ip = Lagrange{2, RefTetrahedron, 1}()
  - cv = CellScalarValues(qr, ip)
  + qr = QuadratureRule{RefTriangle}(quadrature_order)
  + ip = Lagrange{RefTriangle, 1}()
  + cv = CellValues(qr, ip)

  # CellValues for a vector problem with hexahedronal elements
  - qr = QuadratureRule{3, RefCube}(quadrature_order)
  - ip = Lagrange{3, RefCube, 1}()
  - cv = CellVectorValues(qr, ip)
  + qr = QuadratureRule{RefHexahedron}(quadrature_order)
  + ip = Lagrange{RefHexahedron, 1}() ^ 3
  + cv = CellValues(qr, ip)
  ```

  If you use `CellScalarValues` or `CellVectorValues` in method signature you must replace
  them with `CellValues`. Note that the type parameters are different.

  Examples:
  ```diff
  - function do_something(cvs::CellScalarValues, cvv::CellVectorValues)
  + function do_something(cvs::CellValues, cvv::CellValues)
  ```

  The default geometric interpolation have changed from the function interpolation to always
  use linear Lagrange interpolation. If you use linear elements in the grid, and a higher
  order interpolation for the function you can now rely on the new default:
  ```diff
  qr = QuadratureRule(...)
  - ip_function = Lagrange{2, RefTetrahedron, 2}()
  - ip_geometry = Lagrange{2, RefTetrahedron, 1}()
  - cv = CellScalarValues(qr, ip_function, ip_geometry)
  + ip_function = Lagrange{RefTriangle, 2}()
  + cv = CellValues(qr, ip_function)
  ```
  and if you have quadratic (or higher order) elements in the grid you must now pass the
  corresponding interpolation to the constructor:
  ```diff
  qr = QuadratureRule(...)
  - ip_function = Lagrange{2, RefTetrahedron, 2}()
  - cv = CellScalarValues(qr, ip_function)
  + ip_function = Lagrange{RefTriangle, 2}()
  + ip_geometry = Lagrange{RefTriangle, 1}()
  + cv = CellValues(qr, ip_function, ip_geometry)
  ```

- **FacetValues**: replace usage of `FaceScalarValues` *and* `FaceVectorValues` with
  `FacetValues`. For vector valued problems the interpolation passed to `FacetValues` should
  be vectorized to a `VectorizedInterpolation` (see above). The input quadrature rule should
  be a `FacetQuadratureRule` instead of a `QuadratureRule`.

  Examples:
  ```diff
  # FacetValues for a scalar problem with triangle elements
  - qr = QuadratureRule{1, RefTetrahedron}(quadrature_order)
  - ip = Lagrange{2, RefTetrahedron, 1}()
  - cv = FaceScalarValues(qr, ip)
  + qr = FacetQuadratureRule{RefTriangle}(quadrature_order)
  + ip = Lagrange{RefTriangle, 1}()
  + cv = FacetValues(qr, ip)

  # FaceValues for a vector problem with hexahedronal elements
  - qr = QuadratureRule{2, RefCube}(quadrature_order)
  - ip = Lagrange{3, RefCube, 1}()
  - cv = FaceVectorValues(qr, ip)
  + qr = FacetQuadratureRule{RefHexahedron}(quadrature_order)
  + ip = Lagrange{RefHexahedron, 1}() ^ 3
  + cv = FacetValues(qr, ip)
  ```

- **DofHandler construction**: it is now required to pass the interpolation explicitly when
  adding new fields using `add!` (previously it was optional, defaulting to the default
  interpolation of the elements in the grid). For vector-valued fields the interpolation
  should be vectorized, instead of passing the number of components to `add!` as an integer.

  Examples:
  ```diff
  dh = DofHandler(grid) # grid with triangles

  # Vector field :u
  - add!(dh, :u, 2)
  + add!(dh, :u, Lagrange{RefTriangle, 1}()^2)

  # Scalar field :p
  - add!(dh, :u, 1)
  + add!(dh, :u, Lagrange{RefTriangle, 1}())
  ```

- **Boundary conditions**: The entity enclosing a cell was previously called `face`, but is now
  denoted a `facet`. When applying boundary conditions, rename  `getfaceset` to `getfacetset` and
  `addfaceset!` is now `addfacetset!`. These sets are now described by `FacetIndex` instead of `FaceIndex`.
  When looping over the `facets` of a cell, change `nfaces` to `nfacets`.

  Examples:
  ```diff
  # Dirichlet boundary conditions
  - addfaceset!(grid, "dbc", x -> x[1] ≈ 1.0)
  + addfacetset!(grid, "dbc", x -> x[1] ≈ 1.0)

  - dbc = Dirichlet(:u, getfaceset(grid, "dbc"), Returns(0.0))
  + dbc = Dirichlet(:u, getfacetset(grid, "dbc"), Returns(0.0))

  # Neumann boundary conditions
  - for facet in 1:nfaces(cell)
  -     if (cellid(cell), facet) ∈ getfaceset(grid, "Neumann Boundary")
  + for facet in 1:nfacets(cell)
  +     if (cellid(cell), facet) ∈ getfacetset(grid, "Neumann Boundary")
            # ...
  ```

- **VTK Export**: The VTK export has been changed [#692].
  ```diff
  - vtk_grid(name, dh) do vtk
  -     vtk_point_data(vtk, dh, a)
  -     vtk_point_data(vtk, nodal_data, "my node data")
  -     vtk_point_data(vtk, proj, projected_data, "my projected data")
  -     vtk_cell_data(vtk, proj, projected_data, "my projected data")
  + VTKGridFile(name, dh) do vtk
  +     write_solution(vtk, dh, a)
  +     write_node_data(vtk, nodal_data, "my node data")
  +     write_projection(vtk, proj, projected_data, "my projected data")
  +     write_cell_data(vtk, cell_data, "my projected data")
  end
  ```
  When using a `paraview_collection` collection for e.g. multiple timesteps
  the `VTKGridFile` object can be used instead of the previous type returned
  from `vtk_grid`.

- **Sparsity pattern and global matrix construction**: since there is now explicit support
  for working with the sparsity pattern before instantiating a matrix the function
  `create_sparsity_pattern` has been removed. To recover the old functionality that return a
  sparse matrix from the DofHandler directly use `allocate_matrix` instead.

  Examples:
  ```diff
  # Create sparse matrix from DofHandler
  - K = create_sparsity_pattern(dh)
  + K = allocate_matrix(dh)

  # Create condensed sparse matrix from DofHandler + ConstraintHandler
  - K = create_sparsity_pattern(dh, ch)
  + K = allocate_matrix(dh, ch)
  ```

### Added

- `InterfaceValues` for computing jumps and averages over interfaces. ([#743])

- `InterfaceIterator` and `InterfaceCache` for iterating over interfaces. ([#747])

- `FacetQuadratureRule` implementation for `RefPrism` and `RefPyramid`. ([#779])

- The `DofHandler` now support selectively adding fields on sub-domains (rather than the
  full domain). This new functionality is included with the new `SubDofHandler` struct,
  which, as the name suggest, is a `DofHandler` for a subdomain. ([#624], [#667], [#735])

- New reference shape structs `RefLine`, `RefTriangle`, `RefQuadrilateral`,
  `RefTetrahedron`, `RefHexahedron`, and `RefPrism` have been added. These encode the
  reference dimension, and will thus replace the old reference shapes for which it was
  necessary to always pair with an explicit dimension (i.e. `RefLine` replaces `(RefCube,
  1)`, `RefTriangle` replaces `(RefTetrahedron, 2)`, etc.). For writing "dimension
  independent code" it is possible to use `Ferrite.RefHypercube{dim}` and
  `Ferrite.RefSimplex{dim}`. ([#679])

- New methods for adding entitysets that are located on the boundary of the grid:
  `addboundaryfacetset!` and `addboundaryvertexset!`. These work
  similar to `addfacetset!` and `addvertexset!`, but filters out all
  instances not on the boundary (this can be used to avoid accidental inclusion of internal
  entities in sets used for boundary conditions, for example). ([#606])

- New interpolation `VectorizedInterpolation` which vectorizes scalar interpolations for
  vector-valued problems. A `VectorizedInterpolation` is created from a (scalar)
  interpolation `ip` using either `ip ^ dim` or `VectorizedInterpolation{dim}(ip)`. For
  convenience, the method `VectorizedInterpolation(ip)` vectorizes the interpolation to the
  reference dimension of the interpolation. ([#694], [#736])

- New (scalar) interpolation `Lagrange{RefQuadrilateral, 3}()`, i.e. third order Lagrange
  interpolation for 2D quadrilaterals. ([#701], [#731])

- `CellValues` now support embedded elements. Specifically you can now embed elements with
  reference dimension 1 into spatial dimension 2 or 3, and elements with reference dimension
  2 in to spatial dimension 3. ([#651])

- `CellValues` now support (vector) interpolations with dimension different from the spatial
  dimension. ([#651])

- `FacetQuadratureRule` have been added and should be used for `FacetValues`. A
  `FacetQuadratureRule` for integration of the facets of e.g. a triangle can be constructed by
  `FacetQuadratureRule{RefTriangle}(order)` (similar to how `QuadratureRule` is constructed).
  ([#716])

- New functions `Ferrite.reference_shape_value(::Interpolation, ξ::Vec, i::Int)` and
  `Ferrite.reference_shape_gradient(::Interpolation, ξ::Vec, i::Int)` for evaluating the
  value/gradient of the `i`th shape function of an interpolation in local reference
  coordinate `ξ`. These methods are public but not exported. (Note that these methods return
  the value/gradient wrt. the reference coordinate `ξ`, whereas the corresponding methods
  for `CellValues` etc return the value/gradient wrt the spatial coordinate `x`.) ([#721])

- `FacetIterator` and `FacetCache` have been added. These work similarly to `CellIterator` and
  `CellCache` but are used to iterate over (boundary) face sets instead. These simplify
  boundary integrals in general, and in particular Neumann boundary conditions are more
  convenient to implement now that you can loop directly over the face set instead of
  checking all faces of a cell inside the element routine. ([#495])

- The `ConstraintHandler` now support adding Dirichlet boundary conditions on discontinuous
  interpolations. ([#729])

- `collect_periodic_faces` now have a keyword argument `tol` that can be used to relax the
  default tolerance when necessary. ([#749])

- VTK export now work with `QuadraticHexahedron` elements. ([#714])

- The function `bounding_box(::AbstractGrid)` has been added. It computes the bounding box for
  a given grid (based on its node coordinates), and returns the minimum and maximum vertices
  of the bounding box. ([#880])

- Support for working with sparsity patterns has been added. This means that Ferrite exposes
  the intermediate "state" between the DofHandler and the instantiated matrix as the new
  struct `SparsityPattern`. This make it possible to insert custom equations or couplings in
  the pattern before instantiating the matrix. The function `create_sparsity_pattern` have
  been removed. The new function `allocate_matrix` is instead used to instantiate the
  matrix. Refer to the documentation for more details. ([#888])

  **To upgrade**: if you want to recover the old functionality and don't need to work with
  the pattern, replace any usage of `create_sparsity_pattern` with `allocate_matrix`.

- A new function, `geometric_interpolation`, is exported, which gives the geometric interpolation
  for each cell type. This is equivalent to the deprecated `Ferrite.default_interpolation` function.
  ([#953])

- CellValues and FacetValues can now store and map second order gradients (Hessians). The number
  of gradients computed in CellValues/FacetValues is specified using the keyword arguments
  `update_gradients::Bool` (default true) and `update_hessians::Bool` (default false) in the
  constructors, i.e. `CellValues(...; update_hessians=true)`. ([#953])

- `L2Projector` supports projecting on grids with mixed celltypes. ([#949])

### Changed

- It is now possible to create sparsity patterns with interface couplings, see the new
  function `add_interface_entries!` and the rework of sparsity pattern construction.
  ([#710])

- The `AbstractCell` interface has been reworked. This change should not affect user code,
  but may in some cases be relevant for code parsing external mesh files. In particular, the
  generic `Cell` struct have been removed in favor of concrete cell implementations (`Line`,
  `Triangle`, ...). ([#679], [#712])

  **To upgrade** replace any usage of `Cell{...}(...)` with calls to the concrete
  implementations.

- The default geometric mapping in `CellValues` and `FacetValues` have changed. The new
  default is to always use `Lagrange{refshape, 1}()`, i.e. linear Lagrange polynomials, for
  the geometric interpolation. Previously, the function interpolation was (re) used also for
  the geometry interpolation. ([#695])

  **To upgrade**, if you relied on the previous default, simply pass the function
  interpolation also as the third argument (the geometric interpolation).

- All interpolations are now categorized as either scalar or vector interpolations. All
  (previously) existing interpolations are scalar. (Scalar) interpolations must now be
  explicitly vectorized, using the new `VectorizedInterpolation`, when used for vector
  problems. (Previously implicit vectorization happened in the `CellValues` constructor, and
  when adding fields to the `DofHandler`). ([#694])

- It is now required to explicitly pass the interpolation to the `DofHandler` when adding a
  new field using `add!`. For vector fields the interpolation should be vectorized, instead
  of passing number of components as an integer. ([#694])

  **To upgrade** don't pass the dimension as an integer, and pass the interpolation
  explicitly. See more details in [Upgrading code from Ferrite 0.3 to
  1.0](#upgrading-code-from-ferrite-03-to-10).

- `Interpolation`s should now be constructed using the new reference shapes. Since the new
  reference shapes encode the reference dimension the first type parameter of interpolations
  have been removed. ([#711])
  **To upgrade** replace e.g. `Lagrange{1, RefCube, 1}()` with `Lagrange{RefLine, 1}()`, and
  `Lagrange{2, RefTetrahedron, 1}()` with `Lagrange{RefTriangle, 1}()`, etc.

- `QuadratureRule`s should now be constructed using the new reference shapes. Since the new
  reference shapes encode the reference dimension the first type parameter of
  `QuadratureRule` have been removed. ([#711], [#716])
  **To upgrade** replace e.g. `QuadratureRule{1, RefCube}(order)` with
  `QuadratureRule{RefLine}(order)`, and `QuadratureRule{2, RefTetrahedron}(1)` with
  `Lagrange{RefTriangle}(order)`, etc.

- `CellScalarValues` and `CellVectorValues` have been merged into `CellValues`,
  `FaceScalarValues` and `FaceVectorValues` have been merged into `FacetValues`, and
  `PointScalarValues` and `PointVectorValues` have been merged into `PointValues`. The
  differentiation between scalar and vector have thus been moved to the interpolation (see
  above). Note that previously `CellValues`, `FaceValues`, and `PointValues` where abstract
  types, but they are now concrete implementations with *different type parameters*, except
  `FaceValues` which is now `FacetValues` ([#708])
  **To upgrade**, for scalar problems, it is enough to replace `CellScalarValues` with
  `CellValues`, `FaceScalarValues` with `FacetValues` and `PointScalarValues` with
  `PointValues`, respectively. For vector problems, make sure to vectorize the interpolation
  (see above) and then replace `CellVectorValues` with `CellValues`, `FaceVectorValues` with
  `FacetValues`, and `PointVectorValues` with `PointValues`.

- The quadrature rule passed to `FacetValues` should now be of type `FacetQuadratureRule`
  rather than of type `QuadratureRule`. ([#716])
  **To upgrade** replace the quadrature rule passed to `FacetValues` with a
  `FacetQuadratureRule`.

- Checking if a face `(ele_id, local_face_id) ∈ faceset` has been previously implemented
  by type piracy. In order to be invariant to the underlying `Set` datatype as well as
  omitting type piracy, ([#835]) implemented `isequal` and `hash` for `BoundaryIndex` datatypes.

- **VTK export**: Ferrite no longer extends `WriteVTK.vtk_grid` and associated functions,
  instead the new type `VTKGridFile` should be used instead. New methods exists for writing to
  a `VTKGridFile`, e.g. `write_solution`, `write_cell_data`, `write_node_data`, and `write_projection`.
  See [#692].

- **Definitions**: Previously, `face` and `edge` referred to codimension 1 relative reference shape.
  In Ferrite v1, `volume`, `face`, `edge`, and `vertex` refer to 3, 2, 1, and 0 dimensional entities,
  and `facet` replaces the old definition of `face`. No direct replacement for `edges` exits.
  See [#914] and [#914].
  The main implications of this change are
  * `FaceIndex` -> `FacetIndex` (`FaceIndex` still exists, but has a different meaning)
  * `FaceValues` -> `FacetValues`
  * `nfaces` -> `nfacets` (`nfaces` is now an internal method with different meaning)
  * `addfaceset!` -> `addfacetset`
  * `getfaceset` -> `getfacetset`

  Furthermore, subtypes of `Interpolation` should now define `vertexdof_indices`, `edgedof_indices`,
  `facedof_indices`, `volumedof_indices` (and similar) according to these definitions.

- `Ferrite.getdim` has been changed into `Ferrite.getrefdim` for getting the dimension of the reference shape
  and `Ferrite.getspatialdim` to get the spatial dimension (of the grid). ([#943])

- `Ferrite.getfielddim(::AbstractDofHandler, args...)` has been renamed to `Ferrite.n_components`.
  ([#943])

- The constructor for `ExclusiveTopology` only accept an `AbstractGrid` as input,
  removing the alternative of providing a `Vector{<:AbstractCell}`, as knowing the
  spatial dimension is required for correct code paths.
  Furthermore, it uses a new internal data structure, `ArrayOfVectorViews`, to store the neighborhood
  information more efficiently The datatype for the neighborhood has thus changed to a view of a vector,
  instead of the now removed `EntityNeighborhood` container. This also applies to `vertex_star_stencils`.
  ([#974]).

- `project(::L2Projector, data, qr_rhs)` now expects data to be indexed by the cellid, as opposed to
  the index in the vector of cellids passed to the `L2Projector`. The data may be passed as an
  `AbstractDict{Int, <:AbstractVector}`, as an alternative to `AbstractArray{<:AbstractVector}`.
  ([#949])

### Deprecated

- The rarely (if ever) used methods of `function_value`, `function_gradient`,
  `function_divergence`, and `function_curl` taking *vectorized dof values* as in put have
  been deprecated. ([#698])

- The function `reshape_to_nodes` have been deprecated in favor of `evaluate_at_grid_nodes`.
  ([#703])

- `start_assemble([n::Int])` has been deprecated in favor of calling `Ferrite.COOAssembler()` directly ([#916], [#1058]).

- `start_assemble(f, K)` have been deprecated in favor of the "canonical" `start_assemble(K,
  f)`. ([#707])

- `assemble!(assembler, dofs, fe, Ke)` have been deprecated in favor of the "canonical"
  `assemble!(assembler, dofs, Ke, fe)`. ([#1059])

- `end_assemble` have been deprecated in favor of `finish_assemble`. ([#754])

- `get_point_values` have been deprecated in favor of `evaluate_at_points`. ([#754])

- `transform!` have been deprecated in favor of `transform_coordinates!`. ([#754])

- `Ferrite.default_interpolation` has been deprecated in favor of `geometric_interpolation`. ([#953])

### Removed

- `MixedDofHandler` + `FieldHandler` have been removed in favor of `DofHandler` +
  `SubDofHandler`. Note that the syntax has changed, and note that `SubDofHandler` is much
  more capable compared to `FieldHandler`. Previously it was often required to pass both the
  `MixedDofHandler` and the `FieldHandler` to e.g. the assembly routine, but now it is
  enough to pass the `SubDofHandler` since it can be used for e.g. DoF queries etc.
  ([#624], [#667], [#735])

- Some old methods to construct the `L2Projector` have been removed after being deprecated
  for several releases. ([#697])

- The option `project_to_nodes` have been removed from `project(::L2Projector, ...)`. The
  returned values are now always ordered according to the projectors internal `DofHandler`.
  ([#699])

- The function `compute_vertex_values` have been removed. ([#700])

- The names `getweights`, `getpoints`, `getcellsets`, `getnodesets`, `getfacesets`,
  `getedgesets`, and `getvertexsets` have been removed from the list of exported names. (For
  now you can still use them by prefixing `Ferrite.`, e.g. `Ferrite.getweights`.) ([#754])

- The `onboundary` function (and the associated `boundary_matrix` property of the `Grid`
  datastructure) have been removed ([#924]). Instead of first checking
  `onboundary` and then check whether a facet belong to a specific facetset, check the
  facetset directly. For example:
  ```diff
  - if onboundary(cell, local_face_id) && (cell_id, local_face_id) in getfacesets(grid, "traction_boundary")
  + if (cell_id, local_face_id) in getfacesets(grid, "traction_boundary")
       # integrate the "traction_boundary" boundary
    end
  ```

### Fixed

- Benchmarks now work with master branch. ([#751], [#855])

- Topology construction have been generalized to, in particular, fix construction for 1D and
  for wedge elements. ([#641], [#670], [#684])

### Other improvements

- Documentation:
  - The documentation is now structured according to the Diataxis framework. There is now
    also clear separation between tutorials (for teaching) and code gallery (for showing
    off). ([#737], [#756])
  - New section in the developer documentation that describes the (new) reference shapes and
    their numbering scheme. ([#688])

- Performance:
  - `Ferrite.transform!(grid, f)` (for transforming the node coordinates in the `grid`
    according to a function `f`) is now faster and allocates less. ([#675])
  - Slight performance improvement in construction of `PointEvalHandler` (faster reverse
    coordinate lookup). ([#719])
  - Various performance improvements to topology construction. ([#753], [#759])

- Internal improvements:
  - The dof distribution interface have been updated to support higher order elements
    (future work). ([#627], [#732], [#733])
  - The `AbstractGrid` and `AbstractDofHandler` interfaces are now used more consistently
    internally. This will help with the implementation of distributed grids and DofHandlers.
    ([#655])
  - VTK export now uses the (geometric) interpolation directly when evaluating the finite
    element field instead of trying to work backwards how DoFs map to nodes. ([#703])
  - Improved bounds checking in `assemble!`. ([#706])
  - Internal methods `Ferrite.value` and `Ferrite.derivative` for computing the
    value/gradient of *all* shape functions have been removed. ([#720])
  - `Ferrite.create_incidence_matrix` now work with any `AbstractGrid` (not just `Grid`).
    ([#726])

## [v0.3.14] - 2023-04-03
### Added
 - Support reordering dofs of a `MixedDofHandler` by the built-in orderings `FieldWise` and
   `ComponentWise`. This includes support for reordering dofs of fields on subdomains.
   ([#645])
 - Support specifying the coupling between fields in a `MixedDofHandler` when creating the
   sparsity pattern. ([#650])
 - Support Metis dof reordering with coupling information for `MixedDofHandler`. ([#650])
 - Pretty printing for `MixedDofHandler` and `L2Projector`. ([#465])
### Other improvements
 - The `MixedDofHandler` have gone through a performance review (see [#629]) and
   now performs the same as `DofHandler`. This was part of the push to merge the two DoF
   handlers. Since `MixedDofHandler` is strictly more flexible, and now equally performant,
   it will replace `DofHandler` in the next breaking release. ([#637], [#639], [#642],
   [#643], [#656], [#660])
### Internal changes
Changes listed here should not affect regular usage, but listed here in case you have been
poking into Ferrite internals:
 - `Ferrite.ndim(dh, fieldname)` has been removed, use `Ferrite.getfielddim(dh, fieldname)`
   instead. ([#658])
 - `Ferrite.nfields(dh)` has been removed, use `length(Ferrite.getfieldnames(dh))` instead.
   ([#444], [#653])
 - `getfielddims(::FieldHandler)` and `getfieldinterpolations(::FieldHandler)` have been
   removed ([#647], [#659])

## [v0.3.13] - 2023-03-23
### Added
 - Support for classical trilinear and triquadratic wedge elements. ([#581])
 - Symmetric quadrature rules up to order 10 for prismatic elements. ([#581])
 - Finer granulation of dof distribution, allowing to distribute different amounts of dofs
   per entity. ([#581])
### Fixed
 - Dof distribution for embedded elements. ([#581])
 - Improve numerical accuracy in shape function evaluation for the
   `Lagrange{2,Tetrahedron,(3|4|5)}` interpolations. ([#582],
   [#633])
### Other improvements
 - Documentation:
    - New "Developer documentation" section in the manual for documenting Ferrite.jl
      internals and developer tools. ([#611])
    - Fix a bug in constraint computation in Stoke's flow example. ([#614])
 - Performance:
    - Benchmarking infrastructure to help tracking performance changes. ([#388])
    - Performance improvements for various accessor functions for `MixedDofHandler`.
      ([#621])
### Internal changes
 - To clarify the dof management `vertices(ip)`, `edges(ip)` and `faces(ip)` has been
   deprecated in favor of `vertexdof_indices(ip)`, `edgedof_indices(ip)` and
   `facedof_indices(ip)`. ([#581])
 - Duplicate grid representation has been removed from the `MixedDofHandler`. ([#577])

## [v0.3.12] - 2023-02-28
### Added
 - Added a basic `show` method for assemblers. ([#598])
### Fixed
 - Fix an issue in constraint application of `Symmetric`-wrapped sparse matrices (i.e.
   obtained from `create_symmatric_sparsity_pattern`). In particular, `apply!(K::Symmetric,
   f, ch)` would incorrectly modify `f` if any of the constraints were inhomogeneous.
   ([#592])
 - Properly disable the Metis extension on Julia 1.9 instead of causing precompilation
   errors. ([#588])
 - Fix adding Dirichlet boundary conditions on nodes when using MixedDofHandler.
   ([#593], [#594])
 - Fix accidentally slow implementation of `show` for `Grid`s. ([#599])
 - Fixes to topology functionality. ([#453], [#518],
   [#455])
 - Fix grid coloring for cell sets with 0 or 1 cells. ([#600])
### Other improvements
 - Documentation improvements:
    - Simplifications and clarifications to hyperelasticity example. ([#591])
    - Remove duplicate docstring entry for `vtk_point_data`. ([#602])
    - Update documentation about initial conditions. ([#601], [#604])

## [v0.3.11] - 2023-01-17
### Added
 - [Metis.jl](https://github.com/JuliaSparse/Metis.jl) extension for fill-reducing DoF
   permutation. This uses Julias new package extension mechanism (requires Julia 1.10) to
   support a new DoF renumbering order `DofOrder.Ext{Metis}()` that can be passed to
   `renumber!` to renumber DoFs using the Metis.jl library. ([#393], [#549])
 - [BlockArrays.jl](https://github.com/JuliaArrays/BlockArrays.jl) extension for creating a
   globally blocked system matrix. `create_sparsity_pattern(BlockMatrix, dh, ch; kwargs...)`
   return a matrix that is blocked by field (requires DoFs to be (re)numbered by field, i.e.
   `renumber!(dh, DofOrder.FieldWise())`). For custom blocking it is possible to pass an
   uninitialized `BlockMatrix` with the correct block sizes (see `BlockArrays.jl` docs).
   This functionality is useful for e.g. special solvers where individual blocks need to be
   extracted. Requires Julia version 1.9 or above. ([#567])
 - New function `apply_analytical!` for setting the values of the degrees of freedom for a
   specific field according to a spatial function `f(x)`. ([#532])
 - New cache struct `CellCache` to be used when iterating over the cells in a grid or DoF
   handler. `CellCache` caches nodes, coordinates, and DoFs, for the cell. The cache `cc`
   can be re-initialized for a new cell index `ci` by calling `reinit!(cc, ci)`. This can be
   used as an alternative to `CellIterator` when more control over which element to loop
   over is needed. See documentation for `CellCache` for more information. ([#546])
 - It is now possible to create the sparsity pattern without constrained entries (they will
   be zeroed out later anyway) by passing `keep_constrained=false` to
   `create_sparsity_pattern`. This naturally only works together with local condensation of
   constraints since there won't be space allocated in the global matrix for the full (i.e.
   "non-condensed") element matrix. Creating the matrix without constrained entries reduces
   the memory footprint, but unless a significant amount of DoFs are constrained (e.g. high
   mesh resolution at a boundary) the savings are negligible. ([#539])
### Changed
 - `ConstraintHandler`: `update!` is now called implicitly in `close!`. This was easy to
   miss, and somewhat of a strange requirement when solving problems without time stepping.
   ([#459])
 - The function for computing the inhomogeneity in a `Dirichlet` constraint can now be
   specified as either `f(x)` or `f(x, t)`, where `x` is the spatial coordinate and `t` the
   time. ([#459])
 - The elements of a `CellIterator` are now `CellCache` instead of the iterator itself,
   which was confusing in some cases. This change does not affect typical user code.
   ([#546])
### Deprecated
 - Adding fields to a DoF handler with `push!(dh, ...)` has been deprecated in favor of
   `add!(dh, ...)`. This is to make it consistent with how constraints are added to a
   constraint handler. ([#578])
### Fixed
 - Fix `shape_value` for the linear, discontinuous Lagrange interpolation. ([#553])
 - Fix `reference_coordinate` dispatch for discontinuous Lagrange interpolations. ([#559])
 - Fix `show(::Grid)` for custom cell types. ([#570])
 - Fix `apply_zero!(Δa, ch)` when using inhomogeneous affine constraints ([#575])
### Other improvements
 - Internal changes defining a new global matrix/vector "interface". These changes make it
   easy to enable more array types (e.g. `BlockMatrix` support added in this release) and
   solvers in the future. ([#562], [#571])
 - Performance improvements:
    - Reduced time and memory allocations for global sparse matrix creation (Julia >= 1.10).
      ([#563])
 - Documentation improvements:
    - Added an overview of the Examples section. ([#531])
    - Added an example showing topology optimization. ([#531])
    - Various typo fixes. ([#574])
    - Fix broken links. ([#583])

## [v0.3.10] - 2022-12-11
### Added
 - New functions `apply_local!` and `apply_assemble!` for applying constraints locally on
   the element level before assembling to the global system. ([#528])
 - New functionality to renumber DoFs by fields or by components. This is useful when you
   need the global matrix to be blocked. ([#378], [#545])
 - Functionality to renumber DoFs in DofHandler and ConstraintHandler simultaneously:
   `renumber!(dh::DofHandler, ch::ConstraintHandler, order)`. Previously renumbering had to
   be done *before* creating the ConstraintHandler since otherwise DoF numbers would be
   inconsistent. However, this was inconvenient in cases where the constraints impact the
   new DoF order permutation. ([#542])
 - The coupling between fields can now be specified when creating the global matrix with
   `create_sparsity_pattern` by passing a `Matrix{Bool}`. For example, in a problem with
   unknowns `(u, p)` and corresponding test functions `(v, q)`, if there is no coupling
   between `p` and `q` it is unnecessary to allocate entries in the global matrix
   corresponding to these DoFs. This can now be communicated to `create_sparsity_pattern` by
   passing the coupling matrix `[true true; true false]` in the keyword argument `coupling`.
   ([#544])
### Changed
 - Runtime and allocations for application of boundary conditions in `apply!` and
   `apply_zero!` have been improved. As a result, the `strategy` keyword argument is
   obsolete and thus ignored. ([#489])
 - The internal representation of `Dirichlet` boundary conditions and `AffineConstraint`s in
   the `ConstraintHandler` have been unified. As a result, conflicting constraints on DoFs
   are handled more consistently: the constraint added last to the `ConstraintHandler` now
   always override any previous constraints. Conflicting constraints could previously cause
   problems when a DoF where prescribed by both `Dirichlet` and `AffineConstraint`. ([#529])
 - Entries in local matrix/vector are now ignored in the assembly procedure. This allows,
   for example, using a dense local matrix `[a b; c d]` even if no entries exist in the
   global matrix for the `d` block, i.e. in `[A B; C D]` the `D` block is zero, and these
   global entries might not exist in the sparse matrix. (Such sparsity patterns can now be
   created by `create_sparsity_pattern`, see [#544].) ([#543])
### Fixed
 - Fix affine constraints with prescribed DoFs in the right-hand-side. In particular, DoFs
   that are prescribed by just an inhomogeneity are now handled correctly, and nested affine
   constraints now give an error instead of silently giving the wrong result.
   ([#530], [#535])
 - Fixed internal inconsistency in edge ordering for 2nd order RefTetrahedron and RefCube.
   ([#520], [#523])
### Other improvements
 - Performance improvements:
    - Reduced time and memory allocations in DoF distribution for `MixedDofHandler`.
      ([#533])
    - Reduced time and memory allocations reductions in `getcoordinates!`. ([#536])
    - Reduced time and memory allocations in affine constraint condensation.
      ([#537], [#541], [#550])
 - Documentation improvements:
    - Use `:static` scheduling for threaded `for`-loop ([#534])
    - Remove use of `@inbounds` ([#547])
 - Unification of `create_sparsity_pattern` methods to remove code duplication between
   `DofHandler` and `MixedDofHandler`. ([#538], [#540])

## [v0.3.9] - 2022-10-19
### Added
 - New higher order function interpolations for triangles (`Lagrange{2,RefTetrahedron,3}`,
   `Lagrange{2,RefTetrahedron,4}`, and `Lagrange{2,RefTetrahedron,5}`). ([#482], [#512])
 - New Gaussian quadrature formula for triangles up to order 15. ([#514])
 - Add debug mode for working with Ferrite internals. ([#524])
### Changed
 - The default components to constrain in `Dirichlet` and `PeriodicDirichlet` have changed
   from component 1 to all components of the field. For scalar problems this has no effect.
   ([#506], [#509])

## [v0.3.8] - 2022-10-05
### Added
 - Ferrite.jl now has a logo! ([#464])
 - New keyword argument `search_nneighbors::Int` in `PointEvalHandler` for specifying how
   many neighboring elements to consider in the kNN search. The default is still 3 (usually
   sufficient). ([#466])
 - The IJV-assembler now support assembling non-square matrices. ([#471])
 - Periodic boundary conditions have been reworked and generalized. It now supports
   arbitrary relations between the mirror and image boundaries (e.g. not only translations
   in x/y/z direction). ([#478], [#481], [#496], [#501])
### Fixed
 - Fix `PointEvalHandler` when the first point is missing. ([#466])
 - Fix the ordering of nodes on the face for `(Quadratic)Tetrahedron` cells. ([#475])
### Other improvements
 - Many improvements to the documentation. ([#467], [#473], [#487], [#494], [#500])
 - Improved error messages in `reinit!` when number of geometric base functions and number
   of element coordinates mismatch. ([#469])
 - Remove some unnecessary function parametrizations. ([#503])
 - Remove some unnecessary allocations in grid coloring. ([#505])
 - More efficient way of creating the sparsity pattern when using `AffineConstraints` and/or
   `PeriodicDirichlet`. ([#436])

## [v0.3.7] - 2022-07-05
### Fixed
- Fix tests for newer version of WriteVTK (no functional change). ([#462])
### Other improvements
 - Various improvements to the heat equation example and the hyperelasticity example in the
   documentation. ([#460], [#461])

## [v0.3.6] - 2022-06-30
### Fixed
- Fix a bug with `L2Projection` of mixed grid. ([#456])
### Other improvements
 - Expanded manual section of Dirichlet BCs. ([#458])

## [v0.3.5] - 2022-05-30
### Added
- Functionality for querying information about the grid topology (e.g. neighboring cells,
  boundaries, ...). ([#363])
### Fixed
- Fix application of boundary conditions when combining RHSData and affine constraints.
  ([#431])

## [v0.3.4] - 2022-02-25
### Added
- Affine (linear) constraints between degrees-of-freedom. ([#401])
- Periodic Dirichlet boundary conditions. ([#418])
- Evaluation of arbitrary quantities in FE space. ([#425])
### Changed
- Interpolation(s) and the quadrature rule are now stored as part of the `CellValues`
  structs (`cv.func_interp`, `cv.geo_interp`, and `cv.qr`). ([#428])

## [v0.3.3] - 2022-02-04
### Changed
- Verify user input in various functions to eliminate possible out-of-bounds accesses.
  ([#407], [#411])

## [v0.3.2] - 2022-01-18
### Added
- Support for new interpolation types: `DiscontinuousLagrange`, `BubbleEnrichedLagrange`,
  and `CrouzeixRaviart`. ([#352], [#392])
### Changed
- Julia version 1.0 is no longer supported for Ferrite versions >= 0.3.2.
  Use Julia version >= 1.6. ([#385])
- Quadrature data for L2 projection can now be given as a matrix of size "number of
  elements" x "number of quadrature points per element". ([#386])
- Projected values from L2 projection can now be exported directly to VTK. ([#390])
- Grid coloring can now act on a subset of cells. ([#402])
- Various functions related to cell values now use traits to make it easier to extend and
  reuse functionality in external code. ([#404])
### Fixed
- Exporting tensors to VTK now use correct names for the components. ([#406])


<!-- Links generated by Changelog.jl -->

[v0.3.2]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.2
[v0.3.3]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.3
[v0.3.4]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.4
[v0.3.5]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.5
[v0.3.6]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.6
[v0.3.7]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.7
[v0.3.8]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.8
[v0.3.9]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.9
[v0.3.10]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.10
[v0.3.11]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.11
[v0.3.12]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.12
[v0.3.13]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.13
[v0.3.14]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v0.3.14
[v1.0.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.0.0
[v1.1.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.1.0
[v1.2.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.2.0
[v1.3.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.3.0
[v1.4.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.4.0
[v1.4.1]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.4.1
[v1.5.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.5.0
[v1.6.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.6.0
[v1.7.0]: https://github.com/Ferrite-FEM/Ferrite.jl/releases/tag/v1.7.0
[#341]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/341
[#352]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/352
[#363]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/363
[#378]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/378
[#385]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/385
[#386]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/386
[#388]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/388
[#390]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/390
[#392]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/392
[#393]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/393
[#401]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/401
[#402]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/402
[#404]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/404
[#406]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/406
[#407]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/407
[#411]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/411
[#418]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/418
[#425]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/425
[#428]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/428
[#431]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/431
[#436]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/436
[#444]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/444
[#453]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/453
[#455]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/455
[#456]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/456
[#458]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/458
[#459]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/459
[#460]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/460
[#461]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/461
[#462]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/462
[#464]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/464
[#465]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/465
[#466]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/466
[#467]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/467
[#469]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/469
[#471]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/471
[#473]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/473
[#475]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/475
[#478]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/478
[#481]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/481
[#482]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/482
[#487]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/487
[#489]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/489
[#494]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/494
[#495]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/495
[#496]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/496
[#500]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/500
[#501]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/501
[#503]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/503
[#505]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/505
[#506]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/506
[#509]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/509
[#512]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/512
[#514]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/514
[#518]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/518
[#520]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/520
[#523]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/523
[#524]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/524
[#528]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/528
[#529]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/529
[#530]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/530
[#531]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/531
[#532]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/532
[#533]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/533
[#534]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/534
[#535]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/535
[#536]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/536
[#537]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/537
[#538]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/538
[#539]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/539
[#540]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/540
[#541]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/541
[#542]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/542
[#543]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/543
[#544]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/544
[#545]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/545
[#546]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/546
[#547]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/547
[#549]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/549
[#550]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/550
[#553]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/553
[#559]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/559
[#562]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/562
[#563]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/563
[#567]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/567
[#570]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/570
[#571]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/571
[#574]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/574
[#575]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/575
[#577]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/577
[#578]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/578
[#581]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/581
[#582]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/582
[#583]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/583
[#588]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/588
[#591]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/591
[#592]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/592
[#593]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/593
[#594]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/594
[#598]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/598
[#599]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/599
[#600]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/600
[#601]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/601
[#602]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/602
[#604]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/604
[#606]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/606
[#611]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/611
[#614]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/614
[#621]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/621
[#624]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/624
[#627]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/627
[#629]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/629
[#633]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/633
[#637]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/637
[#639]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/639
[#641]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/641
[#642]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/642
[#643]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/643
[#645]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/645
[#647]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/647
[#650]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/650
[#651]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/651
[#653]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/653
[#655]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/655
[#656]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/656
[#658]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/658
[#659]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/659
[#660]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/660
[#667]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/667
[#670]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/670
[#675]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/675
[#679]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/679
[#684]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/684
[#688]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/688
[#692]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/692
[#694]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/694
[#695]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/695
[#697]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/697
[#698]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/698
[#699]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/699
[#700]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/700
[#701]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/701
[#703]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/703
[#706]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/706
[#707]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/707
[#708]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/708
[#710]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/710
[#711]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/711
[#712]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/712
[#714]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/714
[#716]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/716
[#719]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/719
[#720]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/720
[#721]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/721
[#726]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/726
[#729]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/729
[#731]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/731
[#732]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/732
[#733]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/733
[#735]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/735
[#736]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/736
[#737]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/737
[#743]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/743
[#747]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/747
[#749]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/749
[#751]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/751
[#753]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/753
[#754]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/754
[#756]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/756
[#759]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/759
[#762]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/762
[#768]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/768
[#774]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/774
[#779]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/779
[#780]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/780
[#835]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/835
[#843]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/843
[#855]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/855
[#864]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/864
[#865]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/865
[#867]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/867
[#872]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/872
[#880]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/880
[#888]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/888
[#914]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/914
[#916]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/916
[#924]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/924
[#943]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/943
[#949]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/949
[#953]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/953
[#974]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/974
[#1035]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1035
[#1037]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1037
[#1044]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1044
[#1045]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1045
[#1058]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1058
[#1059]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1059
[#1063]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1063
[#1070]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1070
[#1083]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1083
[#1089]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1089
[#1096]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1096
[#1107]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1107
[#1122]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1122
[#1132]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1132
[#1146]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1146
[#1151]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1151
[#1162]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1162
[#1176]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1176
[#1178]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1178
[#1181]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1181
[#1183]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1183
[#1194]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1194
[#1197]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1197
[#1198]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1198
[#1210]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1210
[#1212]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1212
[#1213]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1213
[#1214]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1214
[#1221]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1221
[#1223]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1223
[#1224]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1224
[#1226]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1226
[#1228]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1228
[#1232]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1232
[#1235]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1235
[#1238]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1238
[#1251]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1251
[#1252]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1252
[#1259]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1259
[#1268]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1268
[#1271]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1271
[#1278]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1278
[#1279]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1279
[#1281]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1281
[#1286]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1286
[#1291]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1291
[#1293]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1293
[#1294]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1294
[#1295]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1295
[#1298]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1298
[#1302]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1302
[#1306]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1306
[#1310]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1310
[#1313]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1313
[#1314]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1314
[#1315]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1315
[#1321]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1321
[#1325]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1325
[#1335]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1335
[#1343]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1343
[#1355]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1355
[#1365]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1365
[#1367]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1367
[#1374]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1374
[#1375]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1375
[#1376]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1376
[#1379]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1379
[#1380]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1380
[#1381]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1381
[#1382]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1382
[#1384]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1384
[#1385]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1385
[#1396]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1396
[#1387]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1387
[#1388]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1388
[#1389]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1389
[#1393]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1393
[#1397]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1397
[#1414]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1414
[#1415]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1415
[#1417]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1417
[#1420]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1420
[#1421]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1421
[#1422]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1422
[#1423]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1423
[#1426]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1426
[#1428]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1428
[#1432]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1432
[#1433]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1433
[#1434]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1434
[#1438]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1438
[#1452]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1452
[#1465]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1465
[#1466]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1466
[#1468]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1468
[#1470]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1470
[#1474]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1474
[#1475]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1475
[#1487]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1487
[#1481]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1481
[#1522]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1522
[#1523]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1523
[#1534]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1534
[#1538]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1538
[#1540]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1540
[#1546]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1546
[#1547]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1547
[#1548]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1548
[#1549]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1549
[#1553]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1553
[#1554]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1554
[#1558]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1558
[#1559]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1559
[#1541]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1541
[#1489]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1489
[#1490]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1490
[#1556]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1556
[#1469]: https://github.com/Ferrite-FEM/Ferrite.jl/pull/1469
[#1472]: https://github.com/Ferrite-FEM/Ferrite.jl/pull/1472
[#1561]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1561
[#1579]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1579
[#1580]: https://github.com/Ferrite-FEM/Ferrite.jl/issues/1580
