#################################
# FESpace and ProductFESpace    #
#################################

"""
    AbstractFESpace

Supertype of [`FESpace`](@ref) and [`ProductFESpace`](@ref).
"""
abstract type AbstractFESpace end

"""
    FESpace(ip::Interpolation, name::Symbol)

A finite element space for the field called `name`, approximated by the interpolation `ip`.
An `FESpace` ties the name of a field to its interpolation, so the two do not have to be
passed around separately. It can be used in place of the field name (and interpolation) in
e.g. [`add!`](@ref add!(::Union{DofHandler, SubDofHandler}, ::FESpace)), [`CellValues`](@ref),
[`FacetValues`](@ref), [`InterfaceValues`](@ref), [`Dirichlet`](@ref),
[`ProjectedDirichlet`](@ref), [`PeriodicDirichlet`](@ref), [`dof_range`](@ref),
[`apply_analytical!`](@ref), [`evaluate_at_grid_nodes`](@ref) and
[`evaluate_at_points`](@ref).

The name and interpolation are available as `space.name` and `space.ip`.

    FESpace(spaces::AbstractFESpace...)

Combine several spaces into a [`ProductFESpace`](@ref), also available as
`space1 ⊗ space2`.

# Examples
```julia
ip = Lagrange{RefTriangle, 2}()
ufield = FESpace(ip^2, :u)
pfield = FESpace(Lagrange{RefTriangle, 1}(), :p)
taylor_hood = FESpace(ufield, pfield) # or ufield ⊗ pfield

add!(dh, taylor_hood)                 # or add!(dh, ufield); add!(dh, pfield)
cv = CellValues(qr, taylor_hood)      # equivalent to CellValues(qr, (u = ip^2, p = ip_p))
dbc = Dirichlet(ufield, ∂Ω, x -> zero(x))
```
"""
struct FESpace{IP <: Interpolation} <: AbstractFESpace
    name::Symbol
    ip::IP
end
FESpace(ip::Interpolation, name::Symbol) = FESpace{typeof(ip)}(name, ip)

"""
    ProductFESpace

A product of several [`FESpace`](@ref)s with distinct field names, e.g. the velocity and
pressure spaces of a mixed formulation. Construct it with `FESpace(spaces...)` or
`space1 ⊗ space2`. A `ProductFESpace` can be indexed by position or by field name
(`taylor_hood[:u]`), and iterated over its spaces.

Passing a `ProductFESpace` to `CellValues`, `FacetValues` or `InterfaceValues` creates
multi-field values with one entry per field, see [`MultiFieldCellValues`](@ref).
"""
struct ProductFESpace{S <: Tuple{Vararg{FESpace}}} <: AbstractFESpace
    spaces::S
    function ProductFESpace(spaces::Tuple{Vararg{FESpace}})
        names = map(s -> s.name, spaces)
        allunique(names) || throw(ArgumentError("the spaces in a ProductFESpace must have unique field names, got $(names)"))
        return new{typeof(spaces)}(spaces)
    end
end

_flatten_spaces(s::FESpace) = (s,)
_flatten_spaces(s::ProductFESpace) = s.spaces

function FESpace(a::AbstractFESpace, b::AbstractFESpace, rest::AbstractFESpace...)
    ab = ProductFESpace((_flatten_spaces(a)..., _flatten_spaces(b)...))
    return isempty(rest) ? ab : FESpace(ab, rest...)
end
Tensors.otimes(a::AbstractFESpace, b::AbstractFESpace) = FESpace(a, b)

# Collection interface for ProductFESpace
Base.length(s::ProductFESpace) = length(s.spaces)
Base.iterate(s::ProductFESpace, args...) = iterate(s.spaces, args...)
Base.eltype(::Type{ProductFESpace{S}}) where {S} = eltype(S)
Base.getindex(s::ProductFESpace, i::Int) = s.spaces[i]
function Base.getindex(s::ProductFESpace, name::Symbol)
    for space in s.spaces
        space.name === name && return space
    end
    throw(KeyError(name))
end
Base.keys(s::ProductFESpace) = map(space -> space.name, s.spaces)

Base.nameof(s::FESpace) = s.name

# Convert to what the FEValues constructors expect
_fevalues_interpolation(s::FESpace) = s.ip
_fevalues_interpolation(s::ProductFESpace) = NamedTuple{keys(s)}(map(space -> space.ip, s.spaces))

function Base.show(io::IO, s::FESpace)
    print(io, "FESpace(")
    show(io, s.ip)
    print(io, ", ")
    show(io, s.name)
    return print(io, ")")
end
function Base.show(io::IO, s::ProductFESpace)
    print(io, "FESpace(")
    join(io, (sprint(show, space; context = io) for space in s.spaces), ", ")
    return print(io, ")")
end

###############
# DofHandler  #
###############

"""
    add!(dh::DofHandler, space::AbstractFESpace)
    add!(sdh::SubDofHandler, space::AbstractFESpace)

Add the field(s) of `space` to the (Sub)DofHandler. For an [`FESpace`](@ref) this is
equivalent to `add!(dh, space.name, space.ip)`; for a [`ProductFESpace`](@ref) every field is
added, in order.
"""
add!(dh::Union{DofHandler, SubDofHandler}, space::FESpace) = add!(dh, space.name, space.ip)
function add!(dh::Union{DofHandler, SubDofHandler}, space::ProductFESpace)
    for s in space.spaces
        add!(dh, s)
    end
    return dh
end

find_field(dh::Union{DofHandler, SubDofHandler}, space::FESpace) = find_field(dh, space.name)
dof_range(dh::Union{DofHandler, SubDofHandler}, space::FESpace) = dof_range(dh, space.name)
n_components(dh::Union{DofHandler, SubDofHandler}, space::FESpace) = n_components(dh, space.name)

"""
    getfieldinterpolation(sdh::SubDofHandler, space::FESpace)

Return `space.ip` after checking that the field `space.name` in `sdh` is approximated by it.
Contrary to looking up the interpolation by the field name, the result is inferable.
"""
function getfieldinterpolation(sdh::SubDofHandler, space::FESpace)
    ip = getfieldinterpolation(sdh, space.name)
    ip == space.ip || throw(ArgumentError("the field :$(space.name) is approximated by $(ip) in the SubDofHandler, not by $(space.ip)"))
    return space.ip
end

evaluate_at_grid_nodes(dh::DofHandler, u::AbstractVector, space::FESpace) = evaluate_at_grid_nodes(dh, u, space.name)

function apply_analytical!(a::AbstractVector, dh::DofHandler, space::FESpace, f::Function, args...)
    return apply_analytical!(a, dh, space.name, f, args...)
end

function evaluate_at_points(ph::PointEvalHandler, dh::DofHandler, dof_vals::AbstractVector, space::FESpace)
    return evaluate_at_points(ph, dh, dof_vals, space.name)
end

##############
# FEValues   #
##############

CellValues(qr::QuadratureRule, space::AbstractFESpace, args...; kwargs...) =
    CellValues(qr, _fevalues_interpolation(space), args...; kwargs...)
CellValues(::Type{T}, qr::QuadratureRule, space::AbstractFESpace, args...; kwargs...) where {T} =
    CellValues(T, qr, _fevalues_interpolation(space), args...; kwargs...)

FacetValues(qr::FacetQuadratureRule, space::AbstractFESpace, args...; kwargs...) =
    FacetValues(qr, _fevalues_interpolation(space), args...; kwargs...)
FacetValues(::Type{T}, qr::FacetQuadratureRule, space::AbstractFESpace, args...; kwargs...) where {T} =
    FacetValues(T, qr, _fevalues_interpolation(space), args...; kwargs...)

InterfaceValues(qr::FacetQuadratureRule, space::AbstractFESpace, args...) =
    InterfaceValues(qr, _fevalues_interpolation(space), map(_maybe_fevalues_interpolation, args)...)
_maybe_fevalues_interpolation(x) = x
_maybe_fevalues_interpolation(x::AbstractFESpace) = _fevalues_interpolation(x)

PointValues(space::FESpace, args...; kwargs...) = PointValues(space.ip, args...; kwargs...)
PointValues(::Type{T}, space::FESpace, args...; kwargs...) where {T} = PointValues(T, space.ip, args...; kwargs...)

#################
# Constraints   #
#################

function _check_components(space::FESpace, components)
    components === nothing && return nothing
    nc = n_components(space.ip)
    for c in components
        1 <= c <= nc || throw(ArgumentError("component $c is out of bounds for the field :$(space.name) with $nc component(s)"))
    end
    return nothing
end

function Dirichlet(space::FESpace, facets::AbstractVecOrSet, f::Function, components = nothing)
    _check_components(space, components)
    return Dirichlet(space.name, facets, f, components)
end

function ProjectedDirichlet(space::FESpace, facets::AbstractVecOrSet, f::Function; kwargs...)
    return ProjectedDirichlet(space.name, facets, f; kwargs...)
end

function PeriodicDirichlet(space::FESpace, fp::Union{Vector{<:Pair}, Vector{PeriodicFacetPair}}, args...)
    # The components argument, if given, is always last
    if length(args) == 2 || (length(args) == 1 && !(args[1] isa Union{Function, Nothing, AbstractMatrix}))
        _check_components(space, last(args))
    end
    return PeriodicDirichlet(space.name, fp, args...)
end
