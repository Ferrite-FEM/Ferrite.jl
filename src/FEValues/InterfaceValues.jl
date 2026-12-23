# Defines InterfaceValues and common methods
"""
    InterfaceValues

An `InterfaceValues` object facilitates the process of evaluating values, averages, jumps
and gradients of shape functions and function on the interfaces between elements.

The first element of the interface is denoted "here" and the second element "there".

**Constructors**
* `InterfaceValues(qr::FacetQuadratureRule, ip::Interpolation)`: same quadrature rule and
  interpolation on both sides, default linear Lagrange geometric interpolation.
* `InterfaceValues(qr::FacetQuadratureRule, ip::Interpolation, ip_geo::Interpolation)`: same
  as above but with given geometric interpolation.
* `InterfaceValues(qr_here::FacetQuadratureRule, ip_here::Interpolation, qr_there::FacetQuadratureRule, ip_there::Interpolation)`:
  different quadrature rule and interpolation on the two sides, default linear Lagrange
  geometric interpolation.
* `InterfaceValues(qr_here::FacetQuadratureRule, ip_here::Interpolation, ip_geo_here::Interpolation, qr_there::FacetQuadratureRule, ip_there::Interpolation, ip_geo_there::Interpolation)`:
  same as above but with given geometric interpolation.
* `InterfaceValues(fv::FacetValues)`: quadrature rule and interpolations from facet values
  (same on both sides).
* `InterfaceValues(fv_here::FacetValues, fv_there::FacetValues)`: quadrature rule and
  interpolations from the facet values.

In all constructors the interpolations can also be given as a `NamedTuple` of
interpolations, one for each field, see *Multiple fields* below.

**Associated methods:**
* [`shape_value_average`](@ref)
* [`shape_value_jump`](@ref)
* [`shape_gradient_average`](@ref)
* [`shape_gradient_jump`](@ref)

**Common methods:**
* [`reinit!`](@ref)
* [`getnquadpoints`](@ref)
* [`getdetJdV`](@ref)

* [`shape_value`](@ref)
* [`shape_gradient`](@ref)
* [`shape_divergence`](@ref)
* [`shape_curl`](@ref)

* [`function_value`](@ref)
* [`function_gradient`](@ref)
* [`function_symmetric_gradient`](@ref)
* [`function_divergence`](@ref)
* [`function_curl`](@ref)
* [`spatial_coordinate`](@ref)

**Multiple fields**

Constructed with a `NamedTuple` of interpolations (or from multi-field
[`FacetValues`](@ref)), `iv::InterfaceValues` includes values for multiple fields that share
the quadrature rule and geometric interpolation. The shape and function evaluation methods
above, e.g. [`shape_value_jump`](@ref) and [`function_value_average`](@ref), are then called on
`iv.<name>`, where `<name>` is the key used in the named tuple, while geometric quantities
(e.g. [`getdetJdV`](@ref), [`getnormal`](@ref) and [`spatial_coordinate`](@ref)) are queried on
`iv` directly. The facet values of the two sides are still available as `iv.here` and
`iv.there`, so `here` and `there` can not be used as field names. For example:
```julia
ip_u = DiscontinuousLagrange{RefQuadrilateral, 1}()^2
ip_p = DiscontinuousLagrange{RefQuadrilateral, 1}()
iv = InterfaceValues(FacetQuadratureRule{RefQuadrilateral}(2), (u = ip_u, p = ip_p))
```
After calling [`reinit!`](@ref) on `iv`, it can be used as, e.g.
```julia
dΓ = getdetJdV(iv, q_point)
n = getnormal(iv, q_point)
jump_Nu = shape_value_jump(iv.u, q_point, i)
avg_∇p = function_gradient_average(iv.p, q_point, ue, interface_dof_range(ic, :p))
```
"""
InterfaceValues

"""
    InterfaceReferenceValues(here::FacetValues, there::FacetValues)

Read-only reference shape values for the "there" side of an `InterfaceValues`.

For a conforming interface the quadrature points of the "here" facet, mapped to the "there"
facet, are a permutation of the quadrature points of the "there" facet if both sides use the
same quadrature rule and the rule is invariant under the symmetries of the facet. There are
only a few relative orientations (2 for lines, 6 for triangles, 8 for quadrilaterals), so the
permutations are computed here once for each pair of facets and orientation, and `reinit!`
only has to reorder the reference values, instead of evaluating the interpolations in the
mapped points.

* `points[facet_there]` are the quadrature points
* `values[facet_there]` are the reference values of the geometric interpolation followed by
  those of the function interpolations
* `permutations[:, orientation, facet_here, facet_there]` is the permutation, see
  `orientation_index`. The first entry is 0 if the mapped points are not a
  permutation, in which case the interpolations have to be evaluated in the mapped points.
"""
struct InterfaceReferenceValues{P, V}
    points::P
    values::V
    permutations::Array{Int, 4}
end

struct InterfaceValues{FVA <: FacetValues, FVB <: FacetValues, RV <: Union{InterfaceReferenceValues, Nothing}} <: AbstractValues
    here::FVA
    there::FVB
    reference_values::RV
    function InterfaceValues(here::FVA, there::FVB, reference_values::RV) where {FVA <: FacetValues, FVB <: FacetValues, RV}
        return new{FVA, FVB, RV}(here, there, reference_values)
    end
end

const SingleFieldInterfaceValues = InterfaceValues{<:SingleFieldFacetValues, <:SingleFieldFacetValues}
const MultiFieldInterfaceValues = InterfaceValues{<:MultiFieldFacetValues, <:MultiFieldFacetValues}

check_interface_fields(::SingleFieldFacetValues, ::SingleFieldFacetValues) = nothing
function check_interface_fields(here::MultiFieldFacetValues, there::MultiFieldFacetValues)
    fields_here = propertynames(here)
    fields_there = propertynames(there)
    if fields_here != fields_there
        throw(ArgumentError("the facet values on the two sides of the interface have different fields, $(fields_here) and $(fields_there)"))
    end
    if :here in fields_here || :there in fields_here
        throw(ArgumentError("`here` and `there` can not be used as field names for InterfaceValues"))
    end
    return nothing
end
function check_interface_fields(::FacetValues, ::FacetValues)
    throw(ArgumentError("the facet values on the two sides of the interface must both have a single field, or the same multiple fields"))
end

"""
    InterfaceFunctionValues

The values of the shape functions of one field on both sides of an interface, obtained as
`iv.<name>` from an [`InterfaceValues`](@ref) `iv` with multiple fields. The shape and
function evaluation methods for `InterfaceValues` (e.g. [`shape_value_jump`](@ref) and
[`function_value_average`](@ref)) apply, while geometric quantities are queried on `iv`.
"""
struct InterfaceFunctionValues{FVA <: FunctionValues, FVB <: FunctionValues} <: AbstractValues
    here::FVA
    there::FVB
end

# The values that the shape and function evaluation methods below apply to:
# single-field InterfaceValues, and one field of a multi-field InterfaceValues (`iv.u`).
# For multi-field InterfaceValues these methods throw an error, see the end of this section.
const InterfaceShapeValues = Union{SingleFieldInterfaceValues, InterfaceFunctionValues}

# In multi-field mode, `iv.u` gives the values of field `u` on both sides of the interface,
# while `iv.here` and `iv.there` are the facet values of the two sides.
@inline function Base.getproperty(iv::MultiFieldInterfaceValues, key::Symbol)
    here = getfield(iv, :here)
    there = getfield(iv, :there)
    key === :here && return here
    key === :there && return there
    return InterfaceFunctionValues(getproperty(here, key), getproperty(there, key))
end
Base.propertynames(iv::MultiFieldInterfaceValues) = (:here, :there, propertynames(getfield(iv, :here))...)

function InterfaceValues(
        qr_here::FacetQuadratureRule, ip_here::Union{Interpolation, NamedTuple}, ipg_here::Interpolation,
        qr_there::FacetQuadratureRule, ip_there::Union{Interpolation, NamedTuple}, ipg_there::Interpolation
    )
    # FacetValues constructor enforces that refshape matches for all arguments
    here = FacetValues(qr_here, ip_here, ipg_here)
    there = FacetValues(qr_there, ip_there, ipg_there)
    return InterfaceValues(here, there)
end

# Same on both sides, default geometric mapping
InterfaceValues(qr_here::FacetQuadratureRule, ip_here::Union{Interpolation, NamedTuple}) =
    InterfaceValues(qr_here, ip_here, deepcopy(qr_here), ip_here)
# Same on both sides, given geometric mapping
InterfaceValues(qr_here::FacetQuadratureRule, ip_here::Union{Interpolation, NamedTuple}, ipg_here::Interpolation) =
    InterfaceValues(qr_here, ip_here, ipg_here, deepcopy(qr_here), ip_here, ipg_here)
# Different on both sides, default geometric mapping
function InterfaceValues(
        qr_here::FacetQuadratureRule, ip_here::Union{Interpolation, NamedTuple},
        qr_there::FacetQuadratureRule, ip_there::Union{Interpolation, NamedTuple},
    )
    return InterfaceValues(
        qr_here, ip_here, default_geometric_interpolation(ip_here),
        qr_there, ip_there, default_geometric_interpolation(ip_there),
    )
end
# From FacetValue(s)
function InterfaceValues(facetvalues_here::FacetValues, facetvalues_there::FacetValues = deepcopy(facetvalues_here))
    # TODO: check that fields don't alias
    check_interface_fields(facetvalues_here, facetvalues_there)
    reference_values = InterfaceReferenceValues(facetvalues_here, facetvalues_there)
    return InterfaceValues(facetvalues_here, facetvalues_there, reference_values)
end

function task_local_copy(iv::InterfaceValues)
    # The reference values are read-only and can be shared between tasks
    return InterfaceValues(task_local_copy(iv.here), task_local_copy(iv.there), getfield(iv, :reference_values))
end

function getnbasefunctions(iv::InterfaceShapeValues)
    return getnbasefunctions(iv.here) + getnbasefunctions(iv.there)
end

"""
    getnquadpoints(iv::InterfaceValues)

Return the number of quadrature points on the interface for the current (most recently
[`reinit!`](@ref)ed) interface.
"""
getnquadpoints(iv::InterfaceValues) = getnquadpoints(iv.here)

@propagate_inbounds function getdetJdV(iv::InterfaceValues, q_point::Int)
    return getdetJdV(iv.here, q_point)
end

"""
    reinit!(
        iv::InterfaceValues,
        cell_here::AbstractCell, coords_here::AbstractVector{Vec{dim, T}}, facet_here::Int,
        cell_there::AbstractCell, coords_there::AbstractVector{Vec{dim, T}}, facet_there::Int
    )

Update the [`InterfaceValues`](@ref) for the interface between `cell_here` (with cell
coordinates `coords_here`) and `cell_there` (with cell coordinates `coords_there`).
`facet_here` and `facet_there` are the (local) facet numbers for the respective cell.
"""
function reinit!(
        iv::InterfaceValues,
        cell_here::AbstractCell, coords_here::AbstractVector{Vec{dim, T}}, facet_here::Int,
        cell_there::AbstractCell, coords_there::AbstractVector{Vec{dim, T}}, facet_there::Int
    ) where {dim, T}

    dim == 1 && (reinit!(iv.here, cell_here, coords_here, facet_here); return reinit!(iv.there, cell_there, coords_there, facet_there))
    interface_transformation = InterfaceOrientationInfo(cell_here, cell_there, facet_here, facet_there)
    return reinit!(iv, cell_here, coords_here, facet_here, cell_there, coords_there, facet_there, interface_transformation)
end

"""
    reinit!(
        iv::InterfaceValues,
        cell_here::AbstractCell, coords_here::AbstractVector{Vec{dim, T}}, facet_here::Int,
        cell_there::AbstractCell, coords_there::AbstractVector{Vec{dim, T}}, facet_there::Int,
        interface_transformation
    )

Update the [`InterfaceValues`](@ref) with an explicitly given here → there quadrature point
transformation instead of the [`InterfaceOrientationInfo`](@ref) derived from the facets'
shared vertices. This is required for *non-matching* interfaces, where the two facets do
not coincide and thus do not share the same vertex set — e.g. the fine subfacet against the
coarse facet of a hanging-node interface — in which case an
[`AffineInterfaceTransformation`](@ref) describes how the here facet embeds into the there
facet.
"""
function reinit!(
        iv::InterfaceValues,
        cell_here::AbstractCell, coords_here::AbstractVector{Vec{dim, T}}, facet_here::Int,
        cell_there::AbstractCell, coords_there::AbstractVector{Vec{dim, T}}, facet_there::Int,
        interface_transformation
    ) where {dim, T}

    # reinit! the here side as normal
    reinit!(iv.here, cell_here, coords_here, facet_here)
    # Update the reference values on the there side to the quadrature points of the here side
    set_current_facet!(iv.there, facet_there) # Includes boundscheck
    if !permute_reference_values!(iv.there, getfield(iv, :reference_values), interface_transformation)
        quad_points_a = getpoints(getfield(iv.here, :fqr), facet_here)
        quad_points_b = getpoints(getfield(iv.there, :fqr), facet_there)
        transform_interface_points!(quad_points_b, quad_points_a, interface_transformation)
        @assert length(quad_points_a) <= length(quad_points_b)

        # Re-evaluate shape functions in the transformed quadrature points
        foreach(fun_values -> precompute_values!(fun_values, quad_points_b), get_fun_values(iv.there))
        precompute_values!(get_geo_mapping(iv.there), quad_points_b)
    end

    # reinit! the "there" side
    reinit!(iv.there, cell_there, coords_there, facet_there)
    return iv
end

"""
    getnormal(iv::InterfaceValues, qp::Int; here::Bool = true)

Return the normal vector in the quadrature point `qp` on the interface. If `here = true`
(default) the outward normal to the "here" element is returned, otherwise the outward normal
to the "there" element.
"""
function getnormal(iv::InterfaceValues, qp::Int; here::Bool = true)
    # TODO: Remove the `here` kwarg and let user use `- getnormal(iv, qp)` instead?
    return getnormal(here ? iv.here : iv.there, qp)
end

"""
    function_value(iv::InterfaceValues, q_point::Int, u::AbstractVector; here::Bool)
    function_value(iv::InterfaceValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange; here::Bool)

Compute the value of the function in quadrature point `q_point` on the "here" (`here=true`)
or "there" (`here=false`) side of the interface.

`u` is a vector of scalar dof values in the *stacked* interface layout (cf.
[`interfacedofs`](@ref)): the dof values of the here cell followed by the dof values of
the there cell. In the first form `u` holds the values for all dofs of both cells; in the
second form the [`InterfaceDofRange`](@ref) `r` (from [`interface_dof_range`](@ref))
selects one field's dofs within `u`.

`here` determines which element to use for calculating function value.
`true` uses the value on the first element's side of the interface, while `false` uses the value on the second element's side.

The value of a scalar valued function is computed as ``u(\\mathbf{x}) = \\sum\\limits_{i = 1}^n N_i (\\mathbf{x}) u_i``
where ``u_i`` are the value of ``u`` in the nodes. For a vector valued function the value is calculated as
``\\mathbf{u}(\\mathbf{x}) = \\sum\\limits_{i = 1}^n N_i (\\mathbf{x}) \\mathbf{u}_i`` where ``\\mathbf{u}_i`` are the
nodal values of ``\\mathbf{u}``.
"""
function_value(::InterfaceValues, ::Int, args...; kwargs...)


"""
    function_gradient(iv::InterfaceValues, q_point::Int, u::AbstractVector; here::Bool)
    function_gradient(iv::InterfaceValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange; here::Bool)

Compute the gradient of the function in a quadrature point. `u` is a vector of scalar dof
values in the *stacked* interface layout (cf. [`interfacedofs`](@ref)): the dof values of
the here cell followed by the dof values of the there cell. In the first form `u` holds
the values for all dofs of both cells; in the second form the
[`InterfaceDofRange`](@ref) `r` (from [`interface_dof_range`](@ref)) selects one field's
dofs within `u`.

`here` determines which element to use for calculating function value.
`true` uses the value on the first element's side of the interface, while `false` uses the value on the second element's side.

The gradient of a scalar function or a vector valued function with use of `VectorValues` is computed as
``\\mathbf{\\nabla} u(\\mathbf{x}) = \\sum\\limits_{i = 1}^n \\mathbf{\\nabla} N_i (\\mathbf{x}) u_i`` or
``\\mathbf{\\nabla} u(\\mathbf{x}) = \\sum\\limits_{i = 1}^n \\mathbf{\\nabla} \\mathbf{N}_i (\\mathbf{x}) u_i`` respectively,
where ``u_i`` are the nodal values of the function.
For a vector valued function with use of `ScalarValues` the gradient is computed as
``\\mathbf{\\nabla} \\mathbf{u}(\\mathbf{x}) = \\sum\\limits_{i = 1}^n \\mathbf{u}_i \\otimes \\mathbf{\\nabla} N_i (\\mathbf{x})``
where ``\\mathbf{u}_i`` are the nodal values of ``\\mathbf{u}``.
"""
function_gradient(::InterfaceValues, ::Int, args...; kwargs...)

"""
    shape_value_average(iv::InterfaceValues, qp::Int, i::Int)

Compute the average of the value of shape function `i` at quadrature point `qp` across the
interface.
"""
function shape_value_average end

"""
    shape_value_jump(iv::InterfaceValues, qp::Int, i::Int)

Compute the jump of the value of shape function `i` at quadrature point `qp` across the interface in the default normal direction.

This function uses the definition ``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} -\\vec{v}^\\text{here}``. To obtain the form,
``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} \\cdot \\vec{n}^\\text{there} + \\vec{v}^\\text{here} \\cdot \\vec{n}^\\text{here}``,
multiply by minus the outward facing normal to the first element's side of the interface (which is the default normal for [`getnormal`](@ref) with [`InterfaceValues`](@ref)).
"""
function shape_value_jump end

"""
    shape_gradient_average(iv::InterfaceValues, qp::Int, i::Int)

Compute the average of the gradient of shape function `i` at quadrature point `qp` across
the interface.
"""
function shape_gradient_average end

"""
    shape_gradient_jump(iv::InterfaceValues, qp::Int, i::Int)

Compute the jump of the gradient of shape function `i` at quadrature point `qp` across the interface in the default normal direction.

This function uses the definition ``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} -\\vec{v}^\\text{here}``. To obtain the form,
``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} ⋅ \\vec{n}^\\text{there} + \\vec{v}^\\text{here} ⋅ \\vec{n}^\\text{here}``,
multiply by minus the outward facing normal to the first element's side of the interface (which is the default normal for [`getnormal`](@ref) with [`InterfaceValues`](@ref)).
"""
function shape_gradient_jump end

for (func, f_, f_type) in (
        (:shape_value, :shape_value, :shape_value_type),
        (:shape_gradient, :shape_gradient, :shape_gradient_type),
    )
    @eval begin
        function $(func)(iv::InterfaceShapeValues, qp::Int, i::Int; here::Bool)
            nbf = getnbasefunctions(iv)
            nbf_a = getnbasefunctions(iv.here)
            if i <= nbf_a
                fv = iv.here
                here || return zero($(f_type)(fv))
                f_value = $(f_)(fv, qp, i)
                return f_value
            elseif i <= nbf
                fv = iv.there
                here && return zero($(f_type)(fv))
                f_value = $(f_)(fv, qp, i - nbf_a)
                return f_value
            end
            error("Invalid base function $i. Interface has only $(nbf) base functions")
        end
    end
end

for (func, f_, is_avg) in (
        (:shape_value_average, :shape_value, true),
        (:shape_gradient_average, :shape_gradient, true),
        (:shape_value_jump, :shape_value, false),
        (:shape_gradient_jump, :shape_gradient, false),
    )
    @eval begin
        function $(func)(iv::InterfaceShapeValues, qp::Int, i::Int)
            f_here = $(f_)(iv, qp, i; here = true)
            f_there = $(f_)(iv, qp, i; here = false)
            return $(is_avg ? :((f_here + f_there) / 2) : :(f_there - f_here))
        end
    end
end

"""
    function_value_average(iv::InterfaceValues, q_point::Int, u::AbstractVector)
    function_value_average(iv::InterfaceValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange)

Compute the average of the function value at the quadrature point on the interface.
"""
function function_value_average end

"""
    function_value_jump(iv::InterfaceValues, q_point::Int, u::AbstractVector)
    function_value_jump(iv::InterfaceValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange)

Compute the jump of the function value at the quadrature point over the interface along the default normal direction.

This function uses the definition ``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} -\\vec{v}^\\text{here}``. To obtain the form,
``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} ⋅ \\vec{n}^\\text{there} + \\vec{v}^\\text{here} ⋅ \\vec{n}^\\text{here}``,
multiply by minus the outward facing normal to the first element's side of the interface (which is the default normal for [`getnormal`](@ref) with [`InterfaceValues`](@ref)).
"""
function function_value_jump end

"""
    function_gradient_average(iv::InterfaceValues, q_point::Int, u::AbstractVector)
    function_gradient_average(iv::InterfaceValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange)

Compute the average of the function gradient at the quadrature point on the interface.
"""
function function_gradient_average end

"""
    function_gradient_jump(iv::InterfaceValues, q_point::Int, u::AbstractVector)
    function_gradient_jump(iv::InterfaceValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange)

Compute the jump of the function gradient at the quadrature point over the interface along the default normal direction.

This function uses the definition ``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} -\\vec{v}^\\text{here}``. To obtain the form,
``\\llbracket \\vec{v} \\rrbracket=\\vec{v}^\\text{there} ⋅ \\vec{n}^\\text{there} + \\vec{v}^\\text{here} ⋅ \\vec{n}^\\text{here}``,
multiply by minus the outward facing normal to the first element's side of the interface (which is the default normal for [`getnormal`](@ref) with [`InterfaceValues`](@ref)).
"""
function function_gradient_jump end

"""
    InterfaceDofRange

Positions of a field's dofs in the stacked interface layout.

Returned by [`interface_dof_range`](@ref), as an `AbstractVector{Int}`. Index `i` runs over
the field's basis functions in the [`InterfaceValues`](@ref) ordering (here side first,
then there side); the value is the corresponding row/column of the stacked local matrix.

The `function_value`/`function_gradient` evaluation methods (and their `_average`/`_jump`
variants) accept an `InterfaceDofRange` directly. The two sides are also available as
contiguous ranges through the fields `r.here` and `r.there` (the latter shifted to point
into the stacked layout).
"""
struct InterfaceDofRange <: AbstractVector{Int}
    here::UnitRange{Int}    # the field's block in celldofs(a)
    there::UnitRange{Int}   # the field's block in celldofs(b), shifted by ndofs_per_cell(a)
end
Base.size(r::InterfaceDofRange) = (length(r.here) + length(r.there),)
Base.IndexStyle(::Type{InterfaceDofRange}) = IndexLinear()
@inline function Base.getindex(r::InterfaceDofRange, i::Int)
    @boundscheck checkbounds(r, i)
    nh = length(r.here)
    return i <= nh ? @inbounds(r.here[i]) : @inbounds(r.there[i - nh])
end

for func in (:function_value, :function_gradient, :function_symmetric_gradient)
    @eval begin
        function $(func)(
                iv::InterfaceShapeValues, q_point::Int, u::AbstractVector;
                here::Bool
            )
            @boundscheck checkbounds(u, 1:getnbasefunctions(iv))
            if here
                dof_range_here = 1:getnbasefunctions(iv.here)
                return $(func)(iv.here, q_point, u, dof_range_here)
            else # there
                dof_range_there = (1:getnbasefunctions(iv.there)) .+ getnbasefunctions(iv.here)
                return $(func)(iv.there, q_point, u, dof_range_there)
            end
        end
        function $(func)(
                iv::InterfaceShapeValues, q_point::Int, u::AbstractVector, r::InterfaceDofRange;
                here::Bool
            )
            @boundscheck checkbounds(u, r.here)
            @boundscheck checkbounds(u, r.there)
            if here
                return $(func)(iv.here, q_point, u, r.here)
            else # there
                return $(func)(iv.there, q_point, u, r.there)
            end
        end
    end
end

for (func, f_, is_avg) in (
        (:function_value_average, :function_value, true),
        (:function_gradient_average, :function_gradient, true),
        (:function_value_jump, :function_value, false),
        (:function_gradient_jump, :function_gradient, false),
    )
    @eval begin
        function $(func)(iv::InterfaceShapeValues, qp::Int, u::AbstractVector)
            @boundscheck checkbounds(u, getnbasefunctions(iv))
            dof_range_here = 1:getnbasefunctions(iv.here)
            dof_range_there = (1:getnbasefunctions(iv.there)) .+ getnbasefunctions(iv.here)
            f_here = $(f_)(iv.here, qp, u, dof_range_here)
            f_there = $(f_)(iv.there, qp, u, dof_range_there)
            return $(is_avg ? :((f_here + f_there) / 2) : :(f_there - f_here))
        end
        function $(func)(iv::InterfaceShapeValues, qp::Int, u::AbstractVector, r::InterfaceDofRange)
            f_here = $(f_)(iv.here, qp, u, r.here)
            f_there = $(f_)(iv.there, qp, u, r.there)
            return $(is_avg ? :((f_here + f_there) / 2) : :(f_there - f_here))
        end
    end
end

# Error messages for functions that should be called on the values of a specific field
function getnbasefunctions(iv::MultiFieldInterfaceValues)
    k = propertynames(iv)[3] # Pick the first field to use in the example
    throw(ArgumentError("getnbasefunctions isn't applicable to a multi-field InterfaceValues. Use on the values for the specific field, e.g. getnbasefunctions(iv.$k)"))
end
for f in (:shape_value, :shape_gradient)
    @eval function $f(iv::MultiFieldInterfaceValues, ::Int, ::Int; here::Bool)
        k = propertynames(iv)[3]
        fun = $f
        throw(ArgumentError("$fun isn't applicable to a multi-field InterfaceValues. Use on the values for the specific field, e.g. $fun(iv.$k, q_point, shapenr; here)"))
    end
end
for f in (:shape_value_average, :shape_gradient_average, :shape_value_jump, :shape_gradient_jump)
    @eval function $f(iv::MultiFieldInterfaceValues, ::Int, ::Int)
        k = propertynames(iv)[3]
        fun = $f
        throw(ArgumentError("$fun isn't applicable to a multi-field InterfaceValues. Use on the values for the specific field, e.g. $fun(iv.$k, q_point, shapenr)"))
    end
end
@noinline function throw_multifield_interface_error(iv::MultiFieldInterfaceValues, fun, here::Bool)
    k = propertynames(iv)[3]
    kw = here ? "; here" : ""
    throw(ArgumentError("$fun isn't applicable to a multi-field InterfaceValues. Use on the values for the specific field, e.g. $fun(iv.$k, q_point, ue, interface_dof_range(ic, :$k)$kw)"))
end
for f in (:function_value, :function_gradient, :function_symmetric_gradient)
    @eval begin
        $f(iv::MultiFieldInterfaceValues, ::Int, ::AbstractVector{<:Number}; here::Bool) =
            throw_multifield_interface_error(iv, $f, true)
        $f(iv::MultiFieldInterfaceValues, ::Int, ::AbstractVector{<:Number}, ::InterfaceDofRange; here::Bool) =
            throw_multifield_interface_error(iv, $f, true)
    end
end
for f in (:function_value_average, :function_gradient_average, :function_value_jump, :function_gradient_jump)
    @eval begin
        $f(iv::MultiFieldInterfaceValues, ::Int, ::AbstractVector{<:Number}) =
            throw_multifield_interface_error(iv, $f, false)
        $f(iv::MultiFieldInterfaceValues, ::Int, ::AbstractVector{<:Number}, ::InterfaceDofRange) =
            throw_multifield_interface_error(iv, $f, false)
    end
end

function spatial_coordinate(
        iv::InterfaceValues, q_point::Int,
        x_here::AbstractVector{<:Vec}, x_there::AbstractVector{<:Vec}; here::Bool,
    )
    if here
        return spatial_coordinate(iv.here, q_point, x_here)
    else
        return spatial_coordinate(iv.there, q_point, x_there)
    end
end


# Transformation of quadrature points

@doc raw"""
    InterfaceOrientationInfo

Relative orientation information for 1D and 2D interfaces in 2D and 3D elements respectively.
This information is used to construct the transformation matrix to
transform the quadrature points from facet_a to facet_b achieving synced
spatial coordinates. Facet B's orientation relative to Facet A's can
possibly be flipped (i.e. the vertices indices order is reversed)
and the vertices can be rotated against each other.
The reference orientation of facet B is such that the first node
has the lowest vertex index. Thus, this structure also stores the
shift of the lowest vertex index which is used to reorient the facet in
case of flipping [`transform_interface_points!`](@ref).
"""
struct InterfaceOrientationInfo{RefShapeA, RefShapeB}
    flipped::Bool
    shift_index::Int
    lowest_node_shift_index::Int
    facet_a::Int
    facet_b::Int
end

"""
    InterfaceOrientationInfo(cell_a::AbstractCell, cell_b::AbstractCell, facet_a::Int, facet_b::Int)

Return the relative orientation info for facet B with regards to facet A.
Relative orientation is computed using a [`PathOrientationInfo`](@ref) (for 2D cells, where
the facets are 1D entities) or a [`SurfaceOrientationInfo`](@ref) (for 3D cells, where the
facets are 2D entities) for each side of the interface.
"""
function InterfaceOrientationInfo(cell_a::AbstractCell{RefShapeA}, cell_b::AbstractCell{RefShapeB}, facet_a::Int, facet_b::Int) where {RefShapeA <: AbstractRefShape{2}, RefShapeB <: AbstractRefShape{2}}
    OI_a = PathOrientationInfo(facets(cell_a)[facet_a])
    OI_b = PathOrientationInfo(facets(cell_b)[facet_b])
    flipped = OI_a.regular != OI_b.regular
    return InterfaceOrientationInfo{RefShapeA, RefShapeB}(flipped, 0, 0, facet_a, facet_b)
end

function InterfaceOrientationInfo(cell_a::AbstractCell{RefShapeA}, cell_b::AbstractCell{RefShapeB}, facet_a::Int, facet_b::Int) where {RefShapeA <: AbstractRefShape{3}, RefShapeB <: AbstractRefShape{3}}
    OI_a = SurfaceOrientationInfo(facets(cell_a)[facet_a])
    OI_b = SurfaceOrientationInfo(facets(cell_b)[facet_b])
    flipped = OI_a.flipped != OI_b.flipped
    shift_index = OI_b.shift_index - OI_a.shift_index
    return InterfaceOrientationInfo{RefShapeA, RefShapeB}(flipped, shift_index, OI_b.shift_index, facet_a, facet_b)
end

function InterfaceOrientationInfo(_::AbstractCell{RefShapeA}, _::AbstractCell{RefShapeB}, _::Int, _::Int) where {RefShapeA <: AbstractRefShape{1}, RefShapeB <: AbstractRefShape{1}}
    error("1D elements don't use transformations for interfaces.")
end

"""
    get_transformation_matrix(interface_transformation::InterfaceOrientationInfo)

Returns the transformation matrix corresponding to the interface orientation information stored in `InterfaceOrientationInfo`.
The transformation matrix is constructed using a combination of affine transformations defined for each interface reference shape.
The transformation for a flipped facet is a function of both relative orientation and the orientation of the second facet.
If the facet is not flipped then the transformation is a function of relative orientation only.
"""
get_transformation_matrix

function get_transformation_matrix(interface_transformation::InterfaceOrientationInfo{RefShapeA}) where {RefShapeA <: AbstractRefShape{3}}
    facet_a = interface_transformation.facet_a
    facenodes = reference_facets(RefShapeA)[facet_a]
    return _get_transformation_matrix(facenodes, interface_transformation)
end

@inline function _get_transformation_matrix(::NTuple{3, Int}, interface_transformation::InterfaceOrientationInfo)
    flipped = interface_transformation.flipped
    shift_index = interface_transformation.shift_index
    lowest_node_shift_index = interface_transformation.lowest_node_shift_index

    θ = 2 * shift_index / 3
    θpre = 2 * lowest_node_shift_index / 3

    flipping = Tensor{2, 3}((1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))

    translate_1 = Tensor{2, 3}((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -sinpi(2 / 3) / 3, -0.5, 1.0))
    stretch_1 = Tensor{2, 3}((sinpi(2 / 3), 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    translate_2 = Tensor{2, 3}((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, sinpi(2 / 3) / 3, 0.5, 1.0))
    stretch_2 = Tensor{2, 3}((1 / sinpi(2 / 3), -1 / 2 / sinpi(2 / 3), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    return flipped ? stretch_2 ⋅ translate_2 ⋅ rotation_tensor(0, 0, θpre * pi) ⋅ flipping ⋅ rotation_tensor(0, 0, (θ - θpre) * pi) ⋅ translate_1 ⋅ stretch_1 :
        stretch_2 ⋅ translate_2 ⋅ rotation_tensor(0, 0, θ * pi) ⋅ translate_1 ⋅ stretch_1
end

@inline function _get_transformation_matrix(::NTuple{4, Int}, interface_transformation::InterfaceOrientationInfo)
    flipped = interface_transformation.flipped
    shift_index = interface_transformation.shift_index
    lowest_node_shift_index = interface_transformation.lowest_node_shift_index

    θ = 2 * shift_index / 4
    θpre = 2 * lowest_node_shift_index / 4

    flipping = Tensor{2, 3}((0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    return flipped ? rotation_tensor(0, 0, θpre * pi) ⋅ flipping ⋅ rotation_tensor(0, 0, (θ - θpre) * pi) : rotation_tensor(0, 0, θ * pi)
end

@inline function _get_transformation_matrix(::NTuple{N, Int}, ::InterfaceOrientationInfo) where {N}
    throw(ArgumentError("transformation is not implemented"))
end

@doc raw"""
    transform_interface_points!(dst::AbstractVector{Vec{3, Float64}}, points::AbstractVector{Vec{3, Float64}}, interface_transformation::InterfaceOrientationInfo)

Transform the points from facet A to facet B using the orientation information of the interface and store it in the vector dst.
For 3D, the facets are transformed into regular polygons such that the rotation angle is the shift in reference node index × 2π ÷ number of edges in facet.
If the facet is flipped then the flipping is about the axis that preserves the position of the first node (which is the reference node after being rotated to be in the first position,
it is rotated back in the opposite direction after flipping).
Take for example the interface
```
        2           3
        | \         | \
        |  \        |  \
y       | A \       | B \
↑       |    \      |    \
→  x    1-----3     1-----2
```
Transforming A to an equilateral triangle and translating it such that {0,0} is equidistant to all nodes
```
        3
        +
       / \
      /   \
     /  x  \
    /   ↑   \
   /  ←      \
  /  y        \
2+-------------+1
```
Rotating it -270° (or 120°) such that the reference node (the node with the smallest index) is at index 1
```
        1
        +
       / \
      /   \
     /  x  \
    /   ↑   \
   /  ←      \
  /  y        \
3+-------------+2
```
Flipping about the x axis (such that the position of the reference node doesn't change) and rotating 270° (or -120°)
```
        2
        +
       / \
      /   \
     /  x  \
    /   ↑   \
   /  ←      \
  /  y        \
3+-------------+1
```
Transforming back to triangle B
```
       3
       | \
       |  \
y      |   \
↑      |    \
→ x    1-----2
```
"""
transform_interface_points!

function transform_interface_points!(dst::AbstractVector{Vec{3, Float64}}, points::AbstractVector{Vec{3, Float64}}, interface_transformation::InterfaceOrientationInfo{RefShapeA, RefShapeB}) where {RefShapeA <: AbstractRefShape{3}, RefShapeB <: AbstractRefShape{3}}
    facet_a = interface_transformation.facet_a
    facet_b = interface_transformation.facet_b

    M = get_transformation_matrix(interface_transformation)
    for (idx, point) in pairs(points)
        face_point = element_to_facet_transformation(point, RefShapeA, facet_a)
        result = M ⋅ Vec(face_point[1], face_point[2], 1.0)
        dst[idx] = facet_to_element_transformation(Vec(result[1], result[2]), RefShapeB, facet_b)
    end
    return nothing
end

function transform_interface_points!(dst::AbstractVector{Vec{2, Float64}}, points::AbstractVector{Vec{2, Float64}}, interface_transformation::InterfaceOrientationInfo{RefShapeA, RefShapeB}) where {RefShapeA <: AbstractRefShape{2}, RefShapeB <: AbstractRefShape{2}}
    facet_a = interface_transformation.facet_a
    facet_b = interface_transformation.facet_b
    flipped = interface_transformation.flipped

    for (idx, point) in pairs(points)
        face_point = element_to_facet_transformation(point, RefShapeA, facet_a)
        flipped && (face_point *= -1)
        dst[idx] = facet_to_element_transformation(face_point, RefShapeB, facet_b)
    end
    return nothing
end

"""
    orientation_index(interface_transformation::InterfaceOrientationInfo, nvertices::Int)

Return an index in `1:2nvertices` for the relative orientation of two facets with `nvertices`
vertices. Orientations with the same index result in the same transformation.
"""
function orientation_index(interface_transformation::InterfaceOrientationInfo, nvertices::Int)
    (; flipped, shift_index, lowest_node_shift_index) = interface_transformation
    nvertices == 2 && return flipped ? 2 : 1
    # With the rotation R(i) by i vertices and the reflection F, the transformation of a
    # flipped facet is R(l) ⋅ F ⋅ R(s - l) = F ⋅ R(s - 2l)
    return flipped ? nvertices + mod(shift_index - 2 * lowest_node_shift_index, nvertices) + 1 : mod(shift_index, nvertices) + 1
end

# Orientation info with `orientation_index(info, nvertices) == index`
function orientation_from_index(::Type{RefShapeA}, ::Type{RefShapeB}, index::Int, nvertices::Int, facet_a::Int, facet_b::Int) where {RefShapeA, RefShapeB}
    flipped = index > nvertices || (nvertices == 2 && index == 2)
    shift_index = nvertices == 2 ? 0 : mod(index - 1, nvertices)
    return InterfaceOrientationInfo{RefShapeA, RefShapeB}(flipped, shift_index, 0, facet_a, facet_b)
end

function InterfaceReferenceValues(here::FacetValues, there::FacetValues)
    fqr_here = getfield(here, :fqr)
    fqr_there = getfield(there, :fqr)
    # The mapping of the points is only implemented for these points
    (_has_transformable_points(fqr_here) && _has_transformable_points(fqr_there)) || return nothing
    return _interface_reference_values(fqr_here, fqr_there, there)
end

_has_transformable_points(fqr::FacetQuadratureRule{<:AbstractRefShape{rdim}}) where {rdim} =
    rdim in (2, 3) && eltype(getpoints(fqr, 1)) === Vec{rdim, Float64}

function _interface_reference_values(
        fqr_here::FacetQuadratureRule{RefShapeA}, fqr_there::FacetQuadratureRule{RefShapeB}, there::FacetValues
    ) where {RefShapeA, RefShapeB}
    points = map(qr -> copy(getpoints(qr)), fqr_there.facet_rules)
    values = map(getfield(there, :geo_mapping), getfield(there, :fun_values), points) do geo_mapping, fun_values, x
        return map((geo_mapping, fun_values...)) do v
            v = task_local_copy(v)
            precompute_values!(v, x)
            return get_reference_values(v)
        end
    end

    facets_here = reference_facets(RefShapeA)
    facets_there = reference_facets(RefShapeB)
    nqp = maximum(length, points)
    norientations = 2 * maximum(length, facets_there)
    permutations = zeros(Int, nqp, norientations, length(facets_here), length(facets_there))
    mapped_points = similar(first(points), nqp)
    # The permutations are typically the same for all pairs of facets, so try the last one first
    guesses = ones(Int, nqp, norientations)
    for facet_there in eachindex(facets_there), facet_here in eachindex(facets_here)
        nvertices = length(facets_there[facet_there])
        length(facets_here[facet_here]) == nvertices || continue
        nvertices in 2:4 || continue
        points_here = getpoints(fqr_here, facet_here)
        points_there = points[facet_there]
        length(points_here) == length(points_there) || continue
        for orientation in 1:(nvertices == 2 ? 2 : 2nvertices)
            info = orientation_from_index(RefShapeA, RefShapeB, orientation, nvertices, facet_here, facet_there)
            transform_interface_points!(mapped_points, points_here, info)
            permutation = @view permutations[:, orientation, facet_here, facet_there]
            for q_point in eachindex(points_here)
                # Only allow for round-off, to not lose any accuracy compared to evaluating
                # the interpolations in the mapped points. Some tabulated rules for triangles
                # are only symmetric up to 1.5e-14, and don't pass this check.
                is_match(x) = norm(x - mapped_points[q_point]) < 5.0e-15
                i = guesses[q_point, orientation]
                if !(checkbounds(Bool, points_there, i) && is_match(points_there[i]))
                    i = findfirst(is_match, points_there)
                end
                if i === nothing
                    fill!(permutation, 0)
                    break
                end
                permutation[q_point] = guesses[q_point, orientation] = i
            end
        end
    end
    return InterfaceReferenceValues(points, values, permutations)
end

get_reference_values(gm::GeometryMapping) = (gm.M, gm.dMdξ, gm.d2Mdξ2)
get_reference_values(fv::FunctionValues) = (fv.Nξ, fv.dNdξ, fv.d2Ndξ2)

"""
    permute_reference_values!(there::FacetValues, reference_values, interface_transformation)

Update the reference values, and the quadrature points, for the current facet of `there` to
the points given by `interface_transformation` by permuting `reference_values`. Return `false`
without modifying `there` if this is not possible.
"""
permute_reference_values!(::FacetValues, _, _) = false

function permute_reference_values!(
        there::FacetValues, reference_values::InterfaceReferenceValues,
        interface_transformation::InterfaceOrientationInfo{<:Any, RefShapeB}
    ) where {RefShapeB}
    (; facet_a, facet_b) = interface_transformation
    orientation = orientation_index(interface_transformation, length(reference_facets(RefShapeB)[facet_b]))
    permutation = @view reference_values.permutations[:, orientation, facet_a, facet_b]
    first(permutation) == 0 && return false

    src_points = reference_values.points[facet_b]
    dst_points = getpoints(getfield(there, :fqr), facet_b)
    @boundscheck length(dst_points) == length(src_points) || throw(DimensionMismatch("the number of quadrature points has changed"))
    @inbounds for q_point in eachindex(dst_points)
        dst_points[q_point] = src_points[permutation[q_point]]
    end
    # `map` since `foreach` with multiple tuples is not type stable
    map((get_geo_mapping(there), get_fun_values(there)...), reference_values.values[facet_b]) do dst, src
        map((d, s) -> permute_columns!(d, s, permutation), get_reference_values(dst), src)
        return nothing
    end
    return true
end

permute_columns!(::Nothing, ::Nothing, _) = nothing
function permute_columns!(dst::AbstractMatrix, src::AbstractMatrix, permutation)
    @boundscheck begin
        size(dst) == size(src) || throw(DimensionMismatch("size(dst) = $(size(dst)) != size(src) = $(size(src))"))
        checkbounds(permutation, axes(dst, 2))
    end
    # The entries of the permutation are valid column numbers by construction
    @inbounds for j in axes(dst, 2)
        k = permutation[j]
        for i in axes(dst, 1)
            dst[i, j] = src[i, k]
        end
    end
    return
end

@doc raw"""
    AffineInterfaceTransformation

Affine here → there quadrature point transformation for interfaces whose facets are
*nested* rather than coinciding: the here facet is contained in (a part of) the there
facet. The prime example is a hanging-node interface on an adaptively refined mesh, where
the here side is a fine subfacet — half (2D) or a quadrant (3D) — of the coarse there
facet. Conforming interfaces are the special case where the embedding is onto.

Compared to [`InterfaceOrientationInfo`](@ref) — which describes coinciding facets by
their relative rotation/flip derived from the shared vertex set — this stores the full
affine map between the two facets' reference parametrizations (rotation/flip *and*
scaling/translation) in homogeneous form. It is constructed geometrically from the two
cells' physical coordinates (see the constructor below) and passed to [`reinit!`](@ref)
as the trailing `interface_transformation` argument.
"""
struct AffineInterfaceTransformation{RefShapeA, RefShapeB, MT}
    M::MT       # homogeneous affine map between the facet reference parametrizations
    facet_a::Int
    facet_b::Int
end

# Physical coordinate of the facet-reference point `fp` of facet `facet`: chain the
# facet -> element reference transformation with the cell's geometric interpolation.
function _facet_param_to_spatial(fp::Vec, ::Type{RefShape}, facet::Int, ip_geo::ScalarInterpolation, coords::AbstractVector{<:Vec}) where {RefShape <: AbstractRefShape}
    ξ = facet_to_element_transformation(fp, RefShape, facet)
    x = zero(eltype(coords))
    for i in 1:getnbasefunctions(ip_geo)
        x += reference_shape_value(ip_geo, ξ, i) * coords[i]
    end
    return x
end

"""
    AffineInterfaceTransformation(
        cell_here::AbstractCell, coords_here::AbstractVector{Vec{dim, T}}, facet_here::Int,
        cell_there::AbstractCell, coords_there::AbstractVector{Vec{dim, T}}, facet_there::Int
    )

Construct the affine facet-parameter transformation for the (possibly non-matching)
interface between `facet_here` of `cell_here` and `facet_there` of `cell_there`, from the
cells' physical coordinates: each corner of the here facet is located on the there facet
by matching its physical position against the there facet's geometric mapping at the
half-point lattice of its reference domain, and the affine map is assembled from the
corner correspondences.

This assumes the here facet is exactly nested in the there facet with corners on the there
facet's half-point lattice — i.e. the facets either coincide (a conforming interface) or
relate by one level of bisection refinement (a 2:1 hanging interface, the guarantee of a
balanced adaptive mesh). If a corner cannot be matched an error is raised. Supported facet
shapes are lines (2D cells) and quadrilaterals (3D cells).
"""
function AffineInterfaceTransformation(
        cell_here::AbstractCell{RefShapeA}, coords_here::AbstractVector{Vec{dim, T}}, facet_here::Int,
        cell_there::AbstractCell{RefShapeB}, coords_there::AbstractVector{Vec{dim, T}}, facet_there::Int
    ) where {dim, T, RefShapeA <: AbstractRefShape{dim}, RefShapeB <: AbstractRefShape{dim}}
    ipg_here = geometric_interpolation(typeof(cell_here))
    ipg_there = geometric_interpolation(typeof(cell_there))
    nfc_here = length(reference_facets(RefShapeA)[facet_here])
    nfc_there = length(reference_facets(RefShapeB)[facet_there])
    fdim = dim - 1
    expected = fdim == 1 ? 2 : 4
    (nfc_here == expected && nfc_there == expected) ||
        throw(ArgumentError("AffineInterfaceTransformation supports line and quadrilateral facets only"))

    # The half-point lattice of the there facet's reference domain: the corners of a
    # coinciding or 2:1-nested here facet land exactly on these points.
    candidates = fdim == 1 ?
        [Vec{1, T}((c,)) for c in (-1, 0, 1)] :
        [Vec{2, T}((c1, c2)) for c1 in (-1, 0, 1) for c2 in (-1, 0, 1)]
    xcand = [_facet_param_to_spatial(c, RefShapeB, facet_there, ipg_there, coords_there) for c in candidates]
    tol = sqrt(eps(T)) * maximum(norm(xc - xcand[1]) for xc in xcand)

    corners_here = fdim == 1 ?
        [Vec{1, T}((-1,)), Vec{1, T}((1,))] :
        [Vec{2, T}((-1, -1)), Vec{2, T}((1, -1)), Vec{2, T}((-1, 1)), Vec{2, T}((1, 1))]
    u = map(corners_here) do fp
        x = _facet_param_to_spatial(fp, RefShapeA, facet_here, ipg_here, coords_here)
        i = findfirst(xc -> norm(x - xc) <= tol, xcand)
        i === nothing && throw(
            ArgumentError(
                "facets are not nested: corner $(fp) of the here facet does not lie on the " *
                    "half-point lattice of the there facet (only conforming and 2:1 interfaces are supported)"
            )
        )
        candidates[i]
    end

    if fdim == 1
        a = (u[2][1] - u[1][1]) / 2
        b = (u[2][1] + u[1][1]) / 2
        M = Tensor{2, 2}((a, zero(T), b, one(T)))
        return AffineInterfaceTransformation{RefShapeA, RefShapeB, typeof(M)}(M, facet_here, facet_there)
    else
        # Affine map fixed by three corners; the fourth checks the affine assumption.
        col1 = (u[2] - u[1]) / 2
        col2 = (u[3] - u[1]) / 2
        norm(u[1] + 2 * (col1 + col2) - u[4]) <= sqrt(eps(T)) ||
            throw(ArgumentError("facets are not affinely nested"))
        col3 = u[1] + col1 + col2
        M = Tensor{2, 3}((col1[1], col1[2], zero(T), col2[1], col2[2], zero(T), col3[1], col3[2], one(T)))
        return AffineInterfaceTransformation{RefShapeA, RefShapeB, typeof(M)}(M, facet_here, facet_there)
    end
end

function transform_interface_points!(dst::AbstractVector{Vec{3, Float64}}, points::AbstractVector{Vec{3, Float64}}, interface_transformation::AffineInterfaceTransformation{RefShapeA, RefShapeB}) where {RefShapeA <: AbstractRefShape{3}, RefShapeB <: AbstractRefShape{3}}
    M = interface_transformation.M
    for (idx, point) in pairs(points)
        face_point = element_to_facet_transformation(point, RefShapeA, interface_transformation.facet_a)
        result = M ⋅ Vec(face_point[1], face_point[2], 1.0)
        dst[idx] = facet_to_element_transformation(Vec(result[1], result[2]), RefShapeB, interface_transformation.facet_b)
    end
    return nothing
end

function transform_interface_points!(dst::AbstractVector{Vec{2, Float64}}, points::AbstractVector{Vec{2, Float64}}, interface_transformation::AffineInterfaceTransformation{RefShapeA, RefShapeB}) where {RefShapeA <: AbstractRefShape{2}, RefShapeB <: AbstractRefShape{2}}
    M = interface_transformation.M
    for (idx, point) in pairs(points)
        face_point = element_to_facet_transformation(point, RefShapeA, interface_transformation.facet_a)
        result = M ⋅ Vec(face_point[1], 1.0)
        dst[idx] = facet_to_element_transformation(Vec(result[1]), RefShapeB, interface_transformation.facet_b)
    end
    return nothing
end

function Base.show(io::IO, m::MIME"text/plain", iv::InterfaceValues)
    println(io, "InterfaceValues with")
    print(io, "{Here} ")
    show(io, m, iv.here)
    println(io)
    print(io, "{There} ")
    show(io, m, iv.there)
    return
end
