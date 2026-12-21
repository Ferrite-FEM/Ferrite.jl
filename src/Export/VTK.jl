"""
    VTKGridFile(filename::AbstractString, grid::AbstractGrid; kwargs...)
    VTKGridFile(filename::AbstractString, dh::DofHandler; kwargs...)

Create a `VTKGridFile` that contains an unstructured VTK grid.
The keyword arguments are forwarded to `WriteVTK.vtk_grid`, see
[Data Formatting Options](https://juliavtk.github.io/WriteVTK.jl/stable/grids/syntax/#Data-formatting-options)

This file handler can be used to to write data with

* [`write_solution`](@ref)
* [`write_cell_data`](@ref)
* [`write_projection`](@ref)
* [`write_node_data`](@ref).
* [`Ferrite.write_cellset`](@ref)
* [`Ferrite.write_nodeset`](@ref)
* [`Ferrite.write_facetset`](@ref)
* [`Ferrite.write_constraints`](@ref)

It is necessary to call `close(::VTKGridFile)` to save the data after writing
to the file handler. Using the supported `do`-block does this automatically:
```julia
VTKGridFile(filename, grid) do vtk
    write_solution(vtk, dh, u)
    write_cell_data(vtk, celldata)
end
```
"""
struct VTKGridFile{VTK <: WriteVTK.DatasetFile}
    vtk::VTK
    cellnodes::Union{Vector{UnitRange{Int}}, Nothing}
    node_mapping::Union{Vector{Int}, Nothing}
end
function VTKGridFile(filename::String, dh::DofHandler; kwargs...)
    for sdh in dh.subdofhandlers
        for ip in sdh.field_interpolations
            if !isa(conformity(ip), H1Conformity)
                return VTKGridFile(filename, get_grid(dh); write_discontinuous = true, kwargs...)
            end
        end
    end
    return VTKGridFile(filename, get_grid(dh); kwargs...)
end
function VTKGridFile(filename::String, grid::AbstractGrid; write_discontinuous = false, kwargs...)
    vtk, cellnodes, node_mapping = create_vtk_grid(filename, grid, write_discontinuous; kwargs...)
    return VTKGridFile(vtk, cellnodes, node_mapping)
end
# Makes it possible to use the `do`-block syntax
function VTKGridFile(f::Function, args...; kwargs...)
    vtk = VTKGridFile(args...; kwargs...)
    try
        f(vtk)
    finally
        close(vtk)
    end
    return vtk
end

write_discontinuous(vtk::VTKGridFile) = vtk.cellnodes !== nothing

function Base.close(vtk::VTKGridFile)
    WriteVTK.vtk_save(vtk.vtk)
    return vtk
end

function Base.show(io::IO, ::MIME"text/plain", vtk::VTKGridFile)
    open_str = isopen(vtk.vtk) ? "open" : "closed"
    filename = vtk.vtk.path
    print(io, "VTKGridFile for the $open_str file \"$(filename)\".")
    return
end

function WriteVTK.collection_add_timestep(pvd::WriteVTK.CollectionFile, datfile::VTKGridFile, time::Real)
    return WriteVTK.collection_add_timestep(pvd, datfile.vtk, time)
end
function Base.setindex!(pvd::WriteVTK.CollectionFile, datfile::VTKGridFile, time::Real)
    return WriteVTK.collection_add_timestep(pvd, datfile, time)
end

cell_to_vtkcell(::Type{Line}) = VTKCellTypes.VTK_LINE
cell_to_vtkcell(::Type{QuadraticLine}) = VTKCellTypes.VTK_QUADRATIC_EDGE

cell_to_vtkcell(::Type{Quadrilateral}) = VTKCellTypes.VTK_QUAD
cell_to_vtkcell(::Type{QuadraticQuadrilateral}) = VTKCellTypes.VTK_BIQUADRATIC_QUAD
cell_to_vtkcell(::Type{Triangle}) = VTKCellTypes.VTK_TRIANGLE
cell_to_vtkcell(::Type{QuadraticTriangle}) = VTKCellTypes.VTK_QUADRATIC_TRIANGLE
cell_to_vtkcell(::Type{SerendipityQuadraticQuadrilateral}) = VTKCellTypes.VTK_QUADRATIC_QUAD

cell_to_vtkcell(::Type{Hexahedron}) = VTKCellTypes.VTK_HEXAHEDRON
cell_to_vtkcell(::Type{SerendipityQuadraticHexahedron}) = VTKCellTypes.VTK_QUADRATIC_HEXAHEDRON
cell_to_vtkcell(::Type{QuadraticHexahedron}) = VTKCellTypes.VTK_TRIQUADRATIC_HEXAHEDRON
cell_to_vtkcell(::Type{Tetrahedron}) = VTKCellTypes.VTK_TETRA
cell_to_vtkcell(::Type{QuadraticTetrahedron}) = VTKCellTypes.VTK_QUADRATIC_TETRA
cell_to_vtkcell(::Type{Wedge}) = VTKCellTypes.VTK_WEDGE
cell_to_vtkcell(::Type{QuadraticWedge}) = VTKCellTypes.VTK_BIQUADRATIC_QUADRATIC_WEDGE
cell_to_vtkcell(::Type{Pyramid}) = VTKCellTypes.VTK_PYRAMID

# Permutations from the Ferrite node order to the VTK node order, for the cells where they differ
const VTK_PYRAMID_ORDER = [1, 2, 4, 3, 5]
const VTK_QUADRATIC_WEDGE_ORDER = [
    1, 2, 3, 4, 5, 6, # vertices
    7, 10, 8, 13, 15, 14, 9, 11, 12, # edges
    16, 18, 17, # faces
]
const VTK_QUADRATIC_HEXAHEDRON_ORDER = [
    1, 2, 3, 4, 5, 6, 7, 8, # vertices
    9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, # edges
    25, 23, 22, 24, 21, 26, # faces
    27, # interior
]
# The permutation for `cell`, or `nothing` if the node orders are the same. This is internal to
# Ferrite; cell types defined outside of Ferrite give their VTK node order by overloading
# `nodes_to_vtkorder` instead.
vtk_node_order(::AbstractCell) = nothing
vtk_node_order(::Pyramid) = VTK_PYRAMID_ORDER
vtk_node_order(::QuadraticWedge) = VTK_QUADRATIC_WEDGE_ORDER
vtk_node_order(::QuadraticHexahedron) = VTK_QUADRATIC_HEXAHEDRON_ORDER

# The node numbers of `cell` in VTK order. Downstream packages overload this to give the VTK
# node order of their own cell types.
# TODO: Deprecate in favor of `nodes_to_vtkorder!` once downstream packages have moved to it
# (which requires them to bump their Ferrite compat).
function nodes_to_vtkorder(cell::AbstractCell)
    nodes = collect(get_node_ids(cell))
    order = vtk_node_order(cell)
    return order === nothing ? nodes : nodes[order]
end

# The cell types defined in Ferrite, which append their nodes without allocating
const FerriteCell = Union{
    Line, QuadraticLine,
    Triangle, QuadraticTriangle, Quadrilateral, QuadraticQuadrilateral, SerendipityQuadraticQuadrilateral,
    Tetrahedron, QuadraticTetrahedron, Hexahedron, QuadraticHexahedron, SerendipityQuadraticHexahedron,
    Wedge, QuadraticWedge, Pyramid,
}

# Append the node numbers of `cell`, in VTK order, to `connectivity`. Other cell types fall back
# to `nodes_to_vtkorder`.
function nodes_to_vtkorder!(connectivity::Vector{Int}, cell::FerriteCell)
    nodes = get_node_ids(cell)
    order = vtk_node_order(cell)
    @assert order === nothing || length(order) == length(nodes)
    for i in eachindex(nodes)
        push!(connectivity, order === nothing ? nodes[i] : nodes[order[i]])
    end
    return connectivity
end
nodes_to_vtkorder!(connectivity::Vector{Int}, cell::AbstractCell) = append!(connectivity, nodes_to_vtkorder(cell))

const VTKMeshCell = WriteVTK.MeshCell{VTKCellTypes.VTKCellType, SubArray{Int, 1, Vector{Int}, Tuple{UnitRange{Int}}, true}}

# Append the node numbers of `cell`, in VTK order, to `connectivity`, and the VTK cell, which
# refers to a view of these node numbers, to `vtk_cells`.
function push_vtk_cell!(vtk_cells::Vector{VTKMeshCell}, connectivity::Vector{Int}, cell::AbstractCell)
    offset = length(connectivity)
    nodes_to_vtkorder!(connectivity, cell)
    vtk_nodes = view(connectivity, (offset + 1):length(connectivity))
    push!(vtk_cells, WriteVTK.MeshCell(cell_to_vtkcell(typeof(cell)), vtk_nodes))
    return
end

# Create the WriteVTK cells for `cells`. The node numbers of all cells, in VTK order, are
# stored in a single vector and each cell refers to a view of it. This gives a concrete element
# type, also for mixed cell types, without allocating a vector for each cell.
function create_vtk_cells(cells)
    # The type assert keeps the sum concrete for mixed cell types
    connectivity = sizehint!(Int[], sum(cell -> nnodes(cell)::Int, cells))
    vtk_cells = sizehint!(VTKMeshCell[], length(cells))
    for cell in cells
        push_vtk_cell!(vtk_cells, connectivity, cell) # function barrier
    end
    return vtk_cells
end

function create_vtk_griddata(grid::AbstractGrid{sdim}) where {sdim}
    cls = create_vtk_cells(getcells(grid))
    T = get_coordinate_eltype(grid)
    nodes_flat = reinterpret(T, getnodes(grid))
    coords = reshape(nodes_flat, (sdim, getnnodes(grid)))
    return coords, cls
end


function create_vtk_grid(filename::AbstractString, grid::AbstractGrid, write_discontinuous; kwargs...)
    if write_discontinuous
        coords, cls, cellnodes, node_mapping = create_discontinuous_vtk_griddata(grid)
    else
        coords, cls = create_vtk_griddata(grid)
        cellnodes = node_mapping = nothing
    end
    return WriteVTK.vtk_grid(filename, coords, cls; kwargs...), cellnodes, node_mapping
end

function toparaview!(v, x::Vec{D}) where {D}
    v[1:D] .= x
    return v
end
function toparaview!(v, x::SecondOrderTensor)
    tovoigt!(v, x)
    return v
end

toparaview!(data::AbstractVector, val::Number) = (data[1] = val)

function _vtk_write_node_data(
        vtk::WriteVTK.DatasetFile,
        nodedata::Vector{S},
        name::AbstractString
    ) where {O, D, T, M, S <: Union{Tensor{O, D, T, M}, SymmetricTensor{O, D, T, M}}}
    noutputs = S <: Vec{2} ? 3 : M # Pad 2D Vec to 3D
    npoints = length(nodedata)
    out = zeros(T, noutputs, npoints)
    for i in 1:npoints
        toparaview!(@view(out[:, i]), nodedata[i])
    end
    return WriteVTK.vtk_point_data(vtk, out, name; component_names = component_names(S))
end
function _vtk_write_node_data(vtk::WriteVTK.DatasetFile, nodedata::Vector{<:Real}, name::AbstractString)
    return WriteVTK.vtk_point_data(vtk, nodedata, name)
end
function _vtk_write_node_data(vtk::WriteVTK.DatasetFile, nodedata::Matrix{<:Real}, name::AbstractString; component_names = nothing)
    return WriteVTK.vtk_point_data(vtk, nodedata, name; component_names = component_names)
end

function component_names(::Type{S}) where {S}
    names =
        S <: Vec{1} ? ["x"] :
        S <: Vec ? ["x", "y", "z"] : # Pad 2D Vec to 3D
        S <: Tensor{2, 1} ? ["xx"] :
        S <: SymmetricTensor{2, 1} ? ["xx"] :
        S <: Tensor{2, 2} ? ["xx", "yy", "xy", "yx"] :
        S <: SymmetricTensor{2, 2} ? ["xx", "yy", "xy"] :
        S <: Tensor{2, 3} ? ["xx", "yy", "zz", "yz", "xz", "xy", "zy", "zx", "yx"] :
        S <: SymmetricTensor{2, 3} ? ["xx", "yy", "zz", "yz", "xz", "xy"] :
        nothing
    return names
end

"""
    write_solution(vtk::VTKGridFile, dh::AbstractDofHandler, u::AbstractVector; prefix = "", suffix = "")

Save the interpolated values of the degree of freedom vector `u` at the grid nodes to `vtk`.
Each field in `dh` is saved separately with the field name prepended by `prefix` and appended by `suffix`.

`u` can also contain tensorial values, but each entry in `u` must correspond to a
degree of freedom in `dh`, see [`write_node_data`](@ref write_node_data) for details.
Use `write_node_data` directly when exporting values that are already
sorted by the nodes in the grid.
"""
function write_solution(vtk::VTKGridFile, dh::AbstractDofHandler, u::AbstractVector; prefix = "", suffix = "")
    fieldnames = getfieldnames(dh)  # all primary fields
    for name in fieldnames
        if write_discontinuous(vtk)
            data = evaluate_at_discontinuous_vtkgrid_nodes(dh, u, name, vtk.cellnodes)
        else
            data = _evaluate_at_grid_nodes(dh, u, name, #=vtk=# Val(true))
        end
        _vtk_write_node_data(vtk.vtk, data, string(prefix, name, suffix))
    end
    return vtk
end

"""
    write_projection(vtk::VTKGridFile, proj::L2Projector, vals::Vector, name::AbstractString)

Project `vals` to the grid nodes with `proj` and save to `vtk`.
"""
function write_projection(vtk::VTKGridFile, proj::L2Projector, vals, name)
    if write_discontinuous(vtk)
        data = evaluate_at_discontinuous_vtkgrid_nodes(proj.dh, vals, only(getfieldnames(proj.dh)), vtk.cellnodes)
    else
        data = _evaluate_at_grid_nodes(proj, vals, #=vtk=# Val(true))::Matrix
        @assert size(data, 2) == getnnodes(get_grid(proj.dh))
    end

    _vtk_write_node_data(vtk.vtk, data, name; component_names = component_names(eltype(vals)))
    return vtk
end

"""
    write_cell_data(vtk::VTKGridFile, celldata::AbstractVector, name::String)

Write the `celldata` that is ordered by the cells in the grid to the vtk file.

When `celldata` contains `Tensors.Vec`s or second order tensors, each component is exported
in the same way as for [`write_node_data`](@ref).
"""
function write_cell_data(vtk::VTKGridFile, celldata, name)
    WriteVTK.vtk_cell_data(vtk.vtk, celldata, name)
    return vtk
end
function write_cell_data(vtk::VTKGridFile, celldata::AbstractVector{S}, name) where {O, D, T, M, S <: Union{Tensor{O, D, T, M}, SymmetricTensor{O, D, T, M}}}
    noutputs = S <: Vec{2} ? 3 : M # Pad 2D Vec to 3D
    npoints = length(celldata)
    out = zeros(T, noutputs, npoints)
    for i in 1:npoints
        toparaview!(@view(out[:, i]), celldata[i])
    end
    WriteVTK.vtk_cell_data(vtk.vtk, out, name; component_names = component_names(eltype(celldata)))
    return vtk
end

"""
    write_node_data(vtk::VTKGridFile, nodedata::Vector{Real}, name)
    write_node_data(vtk::VTKGridFile, nodedata::Vector{<:AbstractTensor}, name)

Write the `nodedata` that is ordered by the nodes in the grid to `vtk`.

When `nodedata` contains `Tensors.Vec`s, each component is exported.
Two-dimensional vectors are padded with zeros.

When `nodedata` contains second order tensors, the index order,
`[11, 22, 33, 23, 13, 12, 32, 31, 21]`, follows the default Voigt order in Tensors.jl.
"""
function write_node_data(vtk::VTKGridFile, nodedata, name)
    if write_discontinuous(vtk)
        data = _map_to_discontinuous_nodes(vtk.node_mapping, nodedata)
        _vtk_write_node_data(vtk.vtk, data, name)
    else
        _vtk_write_node_data(vtk.vtk, nodedata, name)
    end
    return vtk
end

"""
    write_nodeset(vtk::VTKGridFile, grid::AbstractGrid, nodeset::String; prefix = "", suffix = "")

Write a value of 1 for nodes belonging to `nodeset` and 0 for all other nodes.

The `prefix` and `suffix` keyword arguments can be used to add text before and
after the exported data name, respectively.
"""
function write_nodeset(vtk, grid::AbstractGrid, nodeset::String; prefix = "", suffix = "")
    z = zeros(getnnodes(grid))
    z[collect(getnodeset(grid, nodeset))] .= 1.0
    write_node_data(vtk, z, string(prefix, nodeset, suffix))
    return vtk
end

"""
    write_facetset(vtk::VTKGridFile, grid::AbstractGrid, facetsetname::String; prefix = "", suffix = "")
    write_facetset(vtk::VTKGridFile, grid::AbstractGrid, facetset::AbstractVecOrSet{FacetIndex}, facetsetname::String; prefix = "", suffix = "")

Write a value of 1 for nodes belonging to the facets in `facetset` and 0 for all
other nodes.
The `prefix` and `suffix` keyword arguments can be used to add text before and
after the exported data name, respectively.
"""
function write_facetset(vtk, grid::AbstractGrid, facetset::AbstractVecOrSet{FacetIndex}, facetsetname::String; prefix = "", suffix = "")
    z = zeros(getnnodes(grid))
    for (cellid, lfi) in facetset
        cell = getcells(grid, cellid)
        gip = geometric_interpolation(cell)
        facetnodes = facetdof_indices(gip)[lfi]
        for facetnode in facetnodes
            i = get_node_ids(cell)[facetnode]
            z[i] = 1.0
        end
    end
    write_node_data(vtk, z, string(prefix, facetsetname, suffix))
    return vtk
end
write_facetset(vtk, grid::AbstractGrid, facetsetname::String; kwargs...) = write_facetset(vtk, grid, getfacetset(grid, facetsetname), facetsetname; kwargs...)

"""
    write_cellset(vtk::VTKGridFile, grid::AbstractGrid; prefix = "", suffix = "")
    write_cellset(vtk::VTKGridFile, grid::AbstractGrid, cellset::String; prefix = "", suffix = "")
    write_cellset(vtk::VTKGridFile, grid::AbstractGrid, cellsets::Union{AbstractVector{String}, AbstractSet{String}}; prefix = "", suffix = "")

Write cell data for each `cellset` in `cellsets`: 1 if the cell is in `cellset` and 0 otherwise.
If `cellset` or `cellsets` are not provided, default to all cell sets in the grid.
The data name is the name of the cellset, prepended by `prefix` and appended by `suffix`.
"""
function write_cellset(vtk, grid::AbstractGrid, cellsets = keys(getcellsets(grid)); prefix = "", suffix = "")
    z = zeros(getncells(grid))
    for cellset in cellsets
        fill!(z, 0)
        z[collect(getcellset(grid, cellset))] .= 1.0
        write_cell_data(vtk, z, string(prefix, cellset, suffix))
    end
    return vtk
end
write_cellset(vtk, grid::AbstractGrid, cellset::String; kwargs...) = write_cellset(vtk, grid, [cellset]; kwargs...)

"""
    write_constraints(vtk::VTKGridFile, ch::ConstraintHandler)

Saves the dirichlet boundary conditions to a vtkfile.
Values will have a 1 where bcs are active and 0 otherwise
"""
function write_constraints(vtk, ch::ConstraintHandler)
    unique_fields = []
    for dbc in ch.dbcs
        push!(unique_fields, dbc.field_name)
    end
    unique!(unique_fields)

    for field in unique_fields
        nd = n_components(ch.dh, field)
        data = zeros(Float64, nd, getnnodes(get_grid(ch.dh)))
        for dbc in ch.dbcs
            dbc.field_name != field && continue
            if eltype(dbc.facets) <: BoundaryIndex
                # Mark every node of the entity, including edge/face interior nodes
                # of higher-order cells: `boundaryfunction` only returns the corner
                # nodes, so use the geometric interpolation's entity dof indices
                # (as in `write_facetset`) and map them through the cell's nodes.
                entitydofs = eltype(dbc.facets) <: FacetIndex ? facetdof_indices :
                    boundarydof_indices(eltype(dbc.facets))
                for (cellidx, facetidx) in dbc.facets
                    cell = getcells(get_grid(ch.dh), cellidx)
                    for facetnode in entitydofs(geometric_interpolation(cell))[facetidx]
                        nodeid = get_node_ids(cell)[facetnode]
                        for component in dbc.components
                            data[component, nodeid] = 1
                        end
                    end
                end
            else
                for nodeidx in dbc.facets
                    for component in dbc.components
                        data[component, nodeidx] = 1
                    end
                end
            end
        end
        write_node_data(vtk, data, string(field, "_bc"))
    end
    return vtk
end

"""
    write_cell_colors(vtk::VTKGridFile, grid::AbstractGrid, cell_colors, name = "coloring")

Write cell colors (see [`create_coloring`](@ref)) to a VTK file for visualization.

In case of coloring a subset, the cells which are not part of the subset are represented as color 0.
"""
function write_cell_colors(vtk, grid::AbstractGrid, cell_colors::AbstractVector{<:AbstractVector{<:Integer}}, name = "coloring")
    color_vector = zeros(Int, getncells(grid))
    for (i, cells_color) in enumerate(cell_colors)
        for cell in cells_color
            color_vector[cell] = i
        end
    end
    write_cell_data(vtk, color_vector, name)
    return vtk
end

# A discontinuous vtk grid data duplicates nodes such that each vtk node only belongs to
# a single cell. `cellnodes[i]` give the indices of these nodes for cell `i`.
function create_discontinuous_vtk_griddata(grid::Grid{dim, C, T}) where {dim, C, T}
    cellnodes = Vector{UnitRange{Int}}(undef, getncells(grid))
    ncoords = sum(nnodes, getcells(grid))
    coords = zeros(T, dim, ncoords)
    node_mapping = zeros(Int, ncoords)
    icoord = 0
    for cell in CellIterator(grid)
        cell_coords = getcoordinates(cell)
        n = length(cell_coords)
        cellnodes[cellid(cell)] = (1:n) .+ icoord
        for (x, node_idx) in zip(cell_coords, getnodes(cell))
            icoord += 1
            coords[:, icoord] = x
            node_mapping[icoord] = node_idx
        end
    end
    # The cells with nodes renumbered to the duplicated vtk nodes
    vtk_cells = map(getcells(grid), cellnodes) do cell, nodes
        return typeof(cell)(ntuple(i -> first(nodes) + i - 1, length(cell.nodes)))
    end
    cls = create_vtk_cells(vtk_cells)
    return coords, cls, cellnodes, node_mapping
end

function evaluate_at_discontinuous_vtkgrid_nodes(dh::DofHandler{sdim}, u::Vector{T}, fieldname::Symbol, cellnodes) where {sdim, T}
    # Make sure the field exists
    fieldname ∈ getfieldnames(dh) || error("Field $fieldname not found.")
    # Figure out the return type (scalar or vector)
    field_idx = find_field(dh, fieldname)
    ip = getfieldinterpolation(dh, field_idx)

    get_vtk_dim(::ScalarInterpolation, ::AbstractVector{<:Number}) = 1
    get_vtk_dim(::ScalarInterpolation, ::AbstractVector{<:Vec{dim}}) where {dim} = dim == 2 ? 3 : dim
    get_vtk_dim(::VectorInterpolation{vdim}, ::AbstractVector{<:Number}) where {vdim} = vdim == 2 ? 3 : vdim

    get_vtk_dim(::ScalarInterpolation, ::AbstractVector{<:SymmetricTensor{order, dim, T, M}}) where {order, dim, T, M} = M
    get_vtk_dim(::ScalarInterpolation, ::AbstractVector{<:Tensor{order, dim, T, M}}) where {order, dim, T, M} = M

    vtk_dim = get_vtk_dim(ip, u)
    n_vtk_nodes = maximum(maximum, cellnodes)
    data = fill(NaN * zero(eltype(T)), vtk_dim, n_vtk_nodes)
    # Loop over the subdofhandlers
    for sdh in dh.subdofhandlers
        # Check if this sdh contains this field, otherwise continue to the next
        field_idx = _find_field(sdh, fieldname)
        field_idx === nothing && continue

        # Set up CellValues with the local node coords as quadrature points
        CT = getcelltype(sdh)
        ip = getfieldinterpolation(sdh, field_idx)
        ip_geo = geometric_interpolation(CT)
        local_node_coords = reference_coordinates(ip_geo)
        qr = QuadratureRule{getrefshape(ip)}(zeros(length(local_node_coords)), local_node_coords)
        cv = CellValues(qr, ip, ip_geo^sdim; update_gradients = false, update_hessians = false, update_detJdV = false)
        drange = dof_range(sdh, field_idx)
        # Function barrier
        _evaluate_at_discontinuous_vtkgrid_nodes!(data, sdh, u, cv, drange, cellnodes)
    end
    return data
end

function _evaluate_at_discontinuous_vtkgrid_nodes!(
        data::Matrix, sdh::SubDofHandler,
        u::Vector{T}, cv::CellValues, drange::UnitRange, cellnodes
    ) where {T}
    ue = zeros(T, length(drange))
    for cell in CellIterator(sdh)
        reinit!(cv, cell)
        @assert getnquadpoints(cv) == length(cell.nodes)
        for (i, I) in pairs(drange)
            ue[i] = u[cell.dofs[I]]
        end
        for (qp, nodeid) in pairs(cellnodes[cellid(cell)])
            val = function_value(cv, qp, ue)
            dataview = @view data[:, nodeid]
            fill!(dataview, 0) # purge the NaN
            toparaview!(dataview, val)
        end
    end
    return data
end

function _map_to_discontinuous_nodes(node_mapping::Vector{Int}, nodedata::AbstractVector)
    return map(i -> nodedata[i], node_mapping)
end
function _map_to_discontinuous_nodes(node_mapping::Vector{Int}, nodedata::AbstractMatrix)
    data = similar(nodedata, size(nodedata, 1), length(node_mapping))
    for (i, n) in enumerate(node_mapping)
        for j in 1:size(data, 1)
            data[j, i] = nodedata[j, n]
        end
    end
    return data
end
