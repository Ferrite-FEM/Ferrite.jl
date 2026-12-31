# Sets

_check_setname(dict, name) = haskey(dict, name) && throw(ArgumentError("there already exists a set with the name: $name"))
_warn_emptyset(set, name) = length(set) == 0 && @warn("no entities added to the set with name: $name")

"""
    addcellset!(grid::AbstractGrid, name::String, cellid::AbstractVecOrSet{Int})
    addcellset!(grid::AbstractGrid, name::String, f::Function; condition::Symbol = :all)

Adds a cellset to the grid with key `name`.
Cellsets are typically used to define subdomains of the problem, e.g. two materials in the computational domain.
The `DofHandler` can construct different fields which live not on the whole domain, but rather on a cellset.

When a function `f(x)` is given, the cell is added to the set depending on `condition`:

 - `condition = :all`: `f(x)` must return `true` for all nodal coordinates, `x`, in the cell.
 - `condition = :any`: `f(x)` must return `true` for at least one nodal coordinate, `x`, in the cell.
 - `condition = :center`: `f(x)` must return `true` for the physical coordinate, `x`, corresponding to the center of the reference element.

!!! tip
    `condition = :center` makes complementary predicates (e.g. `norm(x) ≤ 1`
    and `norm(x) > 1`) partition the grid. Using `:any` or `:all` can cause
    cells to be either in both or none of the sets, respectively.

The keyword `all` is kept for backwards compatibility: `all = true` is equivalent to
`condition = :all` and `all = false` to `condition = :any`. If `condition` is given it takes
precedence over `all`.

```julia
addcellset!(grid, "left", Set((1, 3))) #add cells with id 1 and 3 to cellset left
addcellset!(grid, "right", x -> norm(x[1]) < 2.0) #add cell to cellset right, if x[1] of each cell's node is smaller than 2.0
addcellset!(grid, "inner", x -> norm(x) < 2.0; condition = :center) #add cell to cellset inner, if the cell center is inside the circle
```
"""
function addcellset!(grid::AbstractGrid, name::String, cellid::AbstractVecOrSet{Int})
    return _addset!(grid, name, cellid, getcellsets(grid))
end

function addcellset!(grid::AbstractGrid, name::String, f::Function; all::Bool = true, condition::Symbol = all ? :all : :any)
    return _addset!(grid, name, create_cellset(grid, f; condition), getcellsets(grid))
end

"""
    addnodeset!(grid::AbstractGrid, name::String, nodeid::AbstractVecOrSet{Int})
    addnodeset!(grid::AbstractGrid, name::String, f::Function)

Adds a `nodeset::OrderedSet{Int}` to the `grid`'s `nodesets` with key `name`. Has the same interface as `addcellset`.
However, instead of mapping a cell id to the `String` key, a set of node ids is returned.
"""
addnodeset!(grid::AbstractGrid, name::String, nodeid::AbstractVecOrSet{Int}) =
    _addset!(grid, name, nodeid, getnodesets(grid))

addnodeset!(grid::AbstractGrid, name::String, f::Function) =
    _addset!(grid, name, create_nodeset(grid, f), getnodesets(grid))

"""
    addfacetset!(grid::AbstractGrid, name::String, faceid::AbstractVecOrSet{FacetIndex})
    addfacetset!(grid::AbstractGrid, name::String, f::Function; condition::Symbol = :all)

Adds a facetset to the grid with key `name`.
A facetset maps a `String` key to a `OrderedSet` of tuples corresponding to `(global_cell_id, local_facet_id)`.
Facetsets can be used to initialize `Dirichlet` boundary conditions for the `ConstraintHandler`.

When a function `f(x)` is given, the facet is added to the set depending on `condition`:

 - `condition = :all`: `f(x)` must return `true` for all vertex coordinates, `x`, of the facet.
 - `condition = :any`: `f(x)` must return `true` for at least one vertex coordinate, `x`, of the facet.
 - `condition = :center`: `f(x)` must return `true` for the physical coordinate, `x`, corresponding to the center of the reference facet.

The keyword `all` is kept for backwards compatibility: `all = true` is equivalent to
`condition = :all` and `all = false` to `condition = :any`. If `condition` is given it takes
precedence over `all`.

```julia
addfacetset!(grid, "right", Set((FacetIndex(2, 2), FacetIndex(4, 2)))) #see grid manual example for reference
addfacetset!(grid, "clamped", x -> norm(x[1]) ≈ 0.0) #see incompressible elasticity example for reference
addfacetset!(grid, "load", x -> x[2] ≈ 1.0 && x[1] < 0.5; condition = :center) #add facets at x[2] = 1 whose center has x[1] < 0.5
```
"""
addfacetset!(grid::AbstractGrid, name::String, set::AbstractVecOrSet{FacetIndex}) =
    _addset!(grid, name, set, getfacetsets(grid))

addfacetset!(grid::AbstractGrid, name::String, f::Function; all::Bool = true, condition::Symbol = all ? :all : :any) =
    _addset!(grid, name, create_facetset(grid, f; condition), getfacetsets(grid))

"""
    addvertexset!(grid::AbstractGrid, name::String, faceid::AbstractVecOrSet{FaceIndex})
    addvertexset!(grid::AbstractGrid, name::String, f::Function)

Adds a vertexset to the grid with key `name`.
A vertexset maps a `String` key to a `OrderedSet` of tuples corresponding to `(global_cell_id, local_vertex_id)`.
Vertexsets can be used to initialize `Dirichlet` boundary conditions for the `ConstraintHandler`.

```julia
addvertexset!(grid, "right", Set((VertexIndex(2, 2), VertexIndex(4, 2))))
addvertexset!(grid, "clamped", x -> norm(x[1]) ≈ 0.0)
```
"""
addvertexset!(grid::AbstractGrid, name::String, set::AbstractVecOrSet{VertexIndex}) =
    _addset!(grid, name, set, getvertexsets(grid))

addvertexset!(grid::AbstractGrid, name::String, f::Function) =
    _addset!(grid, name, create_vertexset(grid, f; all = true), getvertexsets(grid))

function _addset!(grid::AbstractGrid, name::String, _set::AbstractVecOrSet, dict::Dict)
    _check_setname(dict, name)
    set = convert_to_orderedset(_set)
    _warn_emptyset(set, name)
    dict[name] = set
    return grid
end

"""
addboundaryvertexset!(grid::AbstractGrid, topology::ExclusiveTopology, name::String, f::Function; all::Bool=true)

Adds a boundary vertexset to the grid with key `name`.
A vertexset maps a `String` key to an `OrderedSet` of tuples corresponding to `(global_cell_id,
local_vertex_id)`. `all=true` implies that `f(x)` must return `true` for all nodal
coordinates `x` on the facet if the facet should be added to the set, otherwise it suffices
that `f(x)` returns `true` for one node.
"""
function addboundaryvertexset!(grid::AbstractGrid, top::ExclusiveTopology, name::String, f::Function; kwargs...)
    set = create_boundaryvertexset(grid, top, f; kwargs...)
    return _addset!(grid, name, set, getvertexsets(grid))
end

"""
addboundaryfacetset!(grid::AbstractGrid, topology::ExclusiveTopology, name::String, f::Function; all::Bool=true)

Adds a boundary facetset to the grid with key `name`.
A facetset maps a `String` key to a `OrderedSet` of tuples corresponding to `(global_cell_id,
local_facet_id)`. Facetsets are used to initialize `Dirichlet` structs, that are needed to
specify the boundary for the `ConstraintHandler`. `all=true` implies that `f(x)` must return
`true` for all nodal coordinates `x` on the facet if the facet should be added to the set,
otherwise it suffices that `f(x)` returns `true` for one node.
"""
function addboundaryfacetset!(grid::AbstractGrid, top::ExclusiveTopology, name::String, f::Function; kwargs...)
    set = create_boundaryfacetset(grid, top, f; kwargs...)
    return _addset!(grid, name, set, getfacetsets(grid))
end

function _create_set(f::Function, grid::AbstractGrid, ::Type{BI}; all = true) where {BI <: BoundaryIndex}
    set = OrderedSet{BI}()
    # Since we loop over the cells in order the resulting set will be sorted
    # lexicographically based on the (cell_idx, entity_idx) tuple
    for (cell_idx, cell) in enumerate(getcells(grid))
        for (entity_idx, entity) in enumerate(boundaryfunction(BI)(cell))
            pass = all
            for node_idx in entity
                v = f(get_node_coordinate(grid, node_idx))
                all ? (!v && (pass = false; break)) : (v && (pass = true; break))
            end
            pass && push!(set, BI(cell_idx, entity_idx))
        end
    end
    return set
end

# Given a boundary index, for example EdgeIndex(2, 1), add this to `set`, as well as any other `EdgeIndex` in the grid
# pointing to the same edge (i.e. indices belong to neighboring cells)
function push_entity_instances!(set::OrderedSet{BI}, grid::AbstractGrid, top::ExclusiveTopology, entity::BI) where {BI <: BoundaryIndex}
    push!(set, entity) # Add the given entity
    cell = getcells(grid, entity[1])
    verts = boundaryfunction(BI)(cell)[entity[2]]
    for cell_idx in top.vertex_to_cell[verts[1]] # Since all vertices should be shared, the first one can be used here
        cell_entities = boundaryfunction(BI)(getcells(grid, cell_idx))
        for (entity_idx, cell_entity) in pairs(cell_entities)
            if all(x -> x in verts, cell_entity)
                push!(set, BI(cell_idx, entity_idx))
            end
        end
    end
    return set
end

# Create a `OrderedSet{BI}` whose entities are a subset of facets which do not have neighbors, i.e. that are on the boundary.
# Note that this may include entities from cells incident to the facet, e.g.
# ____  consider the case of a vertex boundary set, with f(x) only true on the right side. Then also the VertexIndex
# |\ |  belong to the lower left cell, in its lower right corner, is on the boundary, so this should be added too.
# |_\|  That is done by the `push_entity_instances!` function.
function _create_boundaryset(f::Function, grid::AbstractGrid, top::ExclusiveTopology, ::Type{BI}; all = true) where {BI <: BoundaryIndex}
    # Function barrier as get_facet_facet_neighborhood is not always type stable
    function _makeset(ff_nh)
        set = OrderedSet{BI}()
        for (ff_nh_idx, neighborhood) in pairs(ff_nh)
            # ff_nh_idx::CartesianIndex into AbstractMatrix{AbstractVector{BI}}
            isempty(neighborhood) || continue # Skip any facets with neighbors (not on boundary)
            cell_idx = ff_nh_idx[1]
            facet_nr = ff_nh_idx[2]
            cell = getcells(grid, cell_idx)
            # `ff_nh::AbstractMatrix`, indexed by (cell_idx, facet_nr). For mixed grids,
            # `facet_nr` can then become too large and should be skipped as the facet doesn't exist.
            facet_nr > length(facets(cell)) && continue
            facet_nodes = facets(cell)[facet_nr]
            for (subentity_idx, subentity_nodes) in pairs(boundaryfunction(BI)(cell))
                if Base.all(n -> n in facet_nodes, subentity_nodes)
                    pass = all
                    for node_idx in subentity_nodes
                        v = f(get_node_coordinate(grid, node_idx))
                        all ? (!v && (pass = false; break)) : (v && (pass = true; break))
                    end
                    pass && push_entity_instances!(set, grid, top, BI(cell_idx, subentity_idx))
                end
            end
        end
        return set
    end
    return _makeset(get_facet_facet_neighborhood(top, grid))::OrderedSet{BI}
end

function create_cellset(grid::AbstractGrid{dim}, f::Function; all::Bool = true, condition::Symbol = all ? :all : :any) where {dim}
    condition in (:all, :any, :center) ||
        throw(ArgumentError("unsupported cellset condition `:$condition`, expected `:all`, `:any` or `:center`"))

    cells = OrderedSet{Int}()
    T = get_coordinate_eltype(grid)
    # Only used for `condition = :center`. Allocated once and resized per cell, since the
    # number of nodes can differ between cells in a mixed grid.
    cell_coordinates = Vector{Vec{dim, T}}()

    # Since we loop over the cells in order the resulting set will be sorted
    for (i, cell) in enumerate(getcells(grid))
        if condition === :center
            resize!(cell_coordinates, nnodes(cell))
            getcoordinates!(cell_coordinates, grid, cell)
            interpolation = geometric_interpolation(cell)
            ξ = cellcenter(getrefshape(interpolation), T)
            x = spatial_coordinate(interpolation, ξ, cell_coordinates)
            f(x) && push!(cells, i)
        else
            pass = condition === :all
            for node_idx in get_node_ids(cell)
                v = f(get_node_coordinate(grid, node_idx))
                condition === :all ? (!v && (pass = false; break)) : (v && (pass = true; break))
            end
            pass && push!(cells, i)
        end
    end
    return cells
end

function create_nodeset(grid::AbstractGrid, f::Function)
    nodes = OrderedSet{Int}()
    for (i, n) in pairs(getnodes(grid))
        f(get_node_coordinate(n)) && push!(nodes, i)
    end
    return nodes
end
create_vertexset(grid::AbstractGrid, f::Function; kwargs...) = _create_set(f, grid, VertexIndex; kwargs...)
create_edgeset(grid::AbstractGrid, f::Function; kwargs...) = _create_set(f, grid, EdgeIndex; kwargs...)
create_faceset(grid::AbstractGrid, f::Function; kwargs...) = _create_set(f, grid, FaceIndex; kwargs...)

function create_facetset(grid::AbstractGrid, f::Function; all::Bool = true, condition::Symbol = all ? :all : :any)
    condition in (:all, :any, :center) ||
        throw(ArgumentError("unsupported facetset condition `:$condition`, expected `:all`, `:any` or `:center`"))
    condition === :center && return _create_facetset_from_centers(f, grid)
    return _create_set(f, grid, FacetIndex; all = condition === :all)
end

function _create_facetset_from_centers(f::Function, grid::AbstractGrid{dim}) where {dim}
    set = OrderedSet{FacetIndex}()
    T = get_coordinate_eltype(grid)
    # Resized per cell, since the number of nodes can differ between cells in a mixed grid
    cell_coordinates = Vector{Vec{dim, T}}()
    # Since we loop over the cells in order the resulting set will be sorted
    for (cell_idx, cell) in enumerate(getcells(grid))
        resize!(cell_coordinates, nnodes(cell))
        getcoordinates!(cell_coordinates, grid, cell)
        interpolation = geometric_interpolation(cell)
        for facet_idx in 1:nfacets(cell)
            ξ = facetcenter(getrefshape(interpolation), T, facet_idx)
            x = spatial_coordinate(interpolation, ξ, cell_coordinates)
            f(x) && push!(set, FacetIndex(cell_idx, facet_idx))
        end
    end
    return set
end

# Center of the reference facet, in the coordinates of the reference cell
function facetcenter(::Type{refshape}, ::Type{T}, facet::Int) where {T, refdim, refshape <: AbstractRefShape{refdim}}
    ξ = if refdim < 3
        zero(Vec{1, T})
    elseif length(reference_facets(refshape)[facet]) == 3
        cellcenter(RefTriangle, T)
    else
        cellcenter(RefQuadrilateral, T)
    end
    return facet_to_element_transformation(ξ, refshape, facet)
end

create_boundaryvertexset(grid::AbstractGrid, top::ExclusiveTopology, f::Function; kwargs...) = _create_boundaryset(f, grid, top, VertexIndex; kwargs...)
create_boundaryedgeset(grid::AbstractGrid, top::ExclusiveTopology, f::Function; kwargs...) = _create_boundaryset(f, grid, top, EdgeIndex; kwargs...)
create_boundaryfaceset(grid::AbstractGrid, top::ExclusiveTopology, f::Function; kwargs...) = _create_boundaryset(f, grid, top, FaceIndex; kwargs...)
create_boundaryfacetset(grid::AbstractGrid, top::ExclusiveTopology, f::Function; kwargs...) = _create_boundaryset(f, grid, top, FacetIndex; kwargs...)

"""
    bounding_box(grid::AbstractGrid)

Computes the axis-aligned bounding box for a given grid, based on its node coordinates.
Returns the minimum and maximum vertex coordinates of the bounding box.
"""
function bounding_box(grid::AbstractGrid{dim}) where {dim}
    T = get_coordinate_eltype(grid)
    min_vertex = Vec{dim}(i -> typemax(T))
    max_vertex = Vec{dim}(i -> typemin(T))
    for node in getnodes(grid)
        x = get_node_coordinate(node)
        _max_tmp = max_vertex # avoid type instability
        _min_tmp = min_vertex
        max_vertex = Vec{dim}(i -> max(x[i], _max_tmp[i]))
        min_vertex = Vec{dim}(i -> min(x[i], _min_tmp[i]))
    end
    return min_vertex, max_vertex
end
