# Imports for parallel (isolated) test execution:
using LinearAlgebra, GPUArrays
import Adapt: adapt
import KernelAbstractions as KA
include(joinpath(@__DIR__, "test_utils.jl"))

# Test that all values in the struct are equal,
# but that bits-types are not aliased to eachother.
function test_equal_but_unaliased(a::T, b::T) where {T}
    for fname in fieldnames(T)
        a_val = getfield(a, fname)
        b_val = getfield(b, fname)
        isbits(a_val) || @test a_val !== b_val
        @test a_val == b_val
    end
    return
end

@testset "FacetValues" begin
    for (scalar_interpol, quad_rule) in (
            (Lagrange{RefLine, 1}(), FacetQuadratureRule{RefLine}(2)),
            (Lagrange{RefLine, 2}(), FacetQuadratureRule{RefLine}(2)),
            (Lagrange{RefQuadrilateral, 1}(), FacetQuadratureRule{RefQuadrilateral}(2)),
            (Lagrange{RefQuadrilateral, 2}(), FacetQuadratureRule{RefQuadrilateral}(2)),
            (Lagrange{RefTriangle, 1}(), FacetQuadratureRule{RefTriangle}(2)),
            (Lagrange{RefTriangle, 2}(), FacetQuadratureRule{RefTriangle}(2)),
            (Lagrange{RefHexahedron, 1}(), FacetQuadratureRule{RefHexahedron}(2)),
            (Serendipity{RefQuadrilateral, 2}(), FacetQuadratureRule{RefQuadrilateral}(2)),
            (Lagrange{RefTetrahedron, 1}(), FacetQuadratureRule{RefTetrahedron}(2)),
            (Lagrange{RefTetrahedron, 2}(), FacetQuadratureRule{RefTetrahedron}(2)),
            (Lagrange{RefPyramid, 2}(), FacetQuadratureRule{RefPyramid}(2)),
            (Lagrange{RefPrism, 2}(), FacetQuadratureRule{RefPrism}(2)),
        )
        for func_interpol in (scalar_interpol, VectorizedInterpolation(scalar_interpol)), DiffOrder in 1:2
            (DiffOrder == 2 && Ferrite.getorder(func_interpol) == 1) && continue # No need to test linear interpolations again
            geom_interpol = scalar_interpol # Tests below assume this
            n_basefunc_base = getnbasefunctions(scalar_interpol)
            update_gradients = true
            update_hessians = (DiffOrder == 2 && Ferrite.getorder(func_interpol) > 1)
            fv = FacetValues(quad_rule, func_interpol, geom_interpol; update_gradients, update_hessians)
            if update_gradients && !update_hessians # Check correct and type-stable default constructor
                fv_default = @inferred FacetValues(quad_rule, func_interpol, geom_interpol)
                @test typeof(fv) === typeof(fv_default)
                @inferred FacetValues(quad_rule, func_interpol, geom_interpol; update_hessians = Val(true))
            end

            rdim = Ferrite.getrefdim(func_interpol)
            RefShape = Ferrite.getrefshape(func_interpol)
            n_basefuncs = getnbasefunctions(func_interpol)

            @test getnbasefunctions(fv) == n_basefuncs

            coords, n = valid_coordinates_and_normals(func_interpol)
            for facet in 1:Ferrite.nfacets(func_interpol)
                reinit!(fv, coords, facet)
                @test Ferrite.getcurrentfacet(fv) == facet

                # We test this by applying a given deformation gradient on all the nodes.
                # Since this is a linear deformation we should get back the exact values
                # from the interpolation.
                V, G, H = if func_interpol isa Ferrite.ScalarInterpolation
                    (rand(), rand(Tensor{1, rdim}), Tensor{2, rdim}((i, j) -> i == j ? rand() : 0.0))
                else
                    (rand(Tensor{1, rdim}), rand(Tensor{2, rdim}), Tensor{3, rdim}((i, j, k) -> i == j == k ? rand() : 0.0))
                end

                function u_funk(x, V, G, H)
                    if update_hessians
                        0.5 * x ⋅ H ⋅ x + G ⋅ x + V
                    else
                        G ⋅ x + V
                    end
                end

                _ue = [u_funk(coords[i], V, G, H) for i in 1:n_basefunc_base]
                ue = reinterpret(Float64, _ue)

                for i in 1:getnquadpoints(fv)
                    xqp = spatial_coordinate(fv, i, coords)
                    Hqp, Gqp, Vqp = Tensors.hessian(x -> u_funk(x, V, G, H), xqp, :all)

                    @test function_value(fv, i, ue) ≈ Vqp
                    @test function_gradient(fv, i, ue) ≈ Gqp
                    if update_hessians
                        # Note, the jacobian of the element is constant, which makes the hessian (of the mapping)
                        # zero. So this is not the optimal test
                        @test Ferrite.function_hessian(fv, i, ue) ≈ Hqp
                    end
                    if func_interpol isa Ferrite.VectorInterpolation
                        @test function_symmetric_gradient(fv, i, ue) ≈ 0.5(Gqp + Gqp')
                        @test function_divergence(fv, i, ue) ≈ tr(Gqp)
                        rdim == 3 && @test function_curl(fv, i, ue) ≈ Ferrite.curl_from_gradient(Gqp)
                    else
                        @test function_divergence(fv, i, ue) ≈ sum(Gqp)
                    end
                end

                # Test CellValues when input is a ::Vector{<:Vec} (most of which is deprecated)
                ue_vec = [zero(Vec{rdim, Float64}) for i in 1:n_basefunc_base]
                G_vector = rand(Tensor{2, rdim})
                for i in 1:n_basefunc_base
                    ue_vec[i] = G_vector ⋅ coords[i]
                end

                for i in 1:getnquadpoints(fv)
                    if func_interpol isa Ferrite.ScalarInterpolation
                        @test function_gradient(fv, i, ue_vec) ≈ G_vector
                    else # func_interpol isa Ferrite.VectorInterpolation
                        @test_throws Ferrite.DeprecationError function_gradient(fv, i, ue_vec)
                        @test_throws Ferrite.DeprecationError function_symmetric_gradient(fv, i, ue_vec)
                        @test_throws Ferrite.DeprecationError function_divergence(fv, i, ue_vec)
                        if rdim == 3
                            @test_throws Ferrite.DeprecationError function_curl(fv, i, ue_vec)
                        end
                        @test_throws Ferrite.DeprecationError function_value(fv, i, ue_vec) # no value to test against
                    end
                end

                # Check if the non-linear mapping is correct
                # Only do this for one interpolation because it relies on AD on "iterative function"
                if scalar_interpol === Lagrange{RefQuadrilateral, 2}()
                    coords_nl = [x + rand(x) * 0.01 for x in coords] # add some displacement to nodes
                    reinit!(fv, coords_nl, facet)

                    _ue_nl = [u_funk(coords_nl[i], V, G, H) for i in 1:n_basefunc_base]
                    ue_nl = reinterpret(Float64, _ue_nl)

                    for i in 1:getnquadpoints(fv)
                        xqp = spatial_coordinate(fv, i, coords_nl)
                        Hqp, Gqp, Vqp = Tensors.hessian(x -> function_value_from_physical_coord(func_interpol, coords_nl, x, ue_nl), xqp, :all)
                        @test function_value(fv, i, ue_nl) ≈ Vqp
                        @test function_gradient(fv, i, ue_nl) ≈ Gqp
                        if update_hessians
                            @test Ferrite.function_hessian(fv, i, ue_nl) ≈ Hqp
                        end
                    end
                    reinit!(fv, coords, facet) # reinit back to old coords
                end


                # Test of volume
                vol = 0.0
                for i in 1:getnquadpoints(fv)
                    vol += getdetJdV(fv, i)
                end
                let ip_base = func_interpol isa VectorizedInterpolation ? func_interpol.ip : func_interpol
                    x_face = coords[[Ferrite.facetdof_indices(ip_base)[facet]...]]
                    @test vol ≈ calculate_facet_area(ip_base, x_face, facet)
                end

                # Test quadrature rule after reinit! with ref. coords
                x = Ferrite.reference_coordinates(func_interpol)
                reinit!(fv, x, facet)
                vol = 0.0
                for i in 1:getnquadpoints(fv)
                    vol += getdetJdV(fv, i)
                end
                @test vol ≈ reference_facet_area(RefShape, facet)

                # Test spatial coordinate (after reinit with ref.coords we should get back the quad_points)
                # # TODO: Renable somehow after quad rule is no longer stored in FacetValues
                # for (i, qp_x) in enumerate(getpoints(quad_rule))
                #     @test spatial_coordinate(fv, i, x) ≈ qp_x
                # end

            end
        end
    end

    @testset "construction errors" begin
        @test_throws ArgumentError FacetValues(FacetQuadratureRule{RefTriangle}(1), Lagrange{RefQuadrilateral, 1}())
        @test_throws ArgumentError FacetValues(FacetQuadratureRule{RefTriangle}(1), Lagrange{RefTriangle, 1}(), Lagrange{RefQuadrilateral, 1}())
        @test_throws ArgumentError FacetValues(FacetQuadratureRule{RefTriangle}(1), Lagrange{RefQuadrilateral, 1}(), Lagrange{RefQuadrilateral, 1}())
        @test_throws ArgumentError FacetValues(FacetQuadratureRule{RefTriangle}(1), Lagrange{RefQuadrilateral, 1}(), Lagrange{RefTriangle, 1}())
    end

    @testset "show" begin
        # Just smoke test to make sure show doesn't error.
        fv = FacetValues(FacetQuadratureRule{RefQuadrilateral}(2), Lagrange{RefQuadrilateral, 2}())
        showstring = sprint(show, MIME"text/plain"(), fv)
        @test startswith(showstring, "FacetValues(scalar, rdim=2, sdim=2): 2 quadrature points per facet")
        @test contains(showstring, "Function interpolation: Lagrange{RefQuadrilateral, 2}()")
        @test contains(showstring, "Geometric interpolation: Lagrange{RefQuadrilateral, 1}()^2")
        fv2 = task_local_copy(fv)
        push!(Ferrite.getweights(fv2.fqr.facet_rules[1]), 1)
        showstring = sprint(show, MIME"text/plain"(), fv2)
        @test startswith(showstring, "FacetValues(scalar, rdim=2, sdim=2): (3, 2, 2, 2) quadrature points on each facet")
    end

    @testset "Multi-field FacetValues" begin
        # Test that multi-field FacetValues give the same output as single-field FacetValues,
        # as that output is thoroughly tested above
        ipu = Lagrange{RefQuadrilateral, 2}()^2
        ipp = Lagrange{RefQuadrilateral, 1}()
        ipT = ipp

        fqr = FacetQuadratureRule{RefQuadrilateral}(2)
        fvu = FacetValues(fqr, ipu)
        fvp = FacetValues(fqr, ipp)
        fmv = FacetValues(fqr, (u = ipu, p = ipp, T = ipT))

        @test fmv isa Ferrite.MultiFieldFacetValues
        @test !(fvu isa Ferrite.MultiFieldFacetValues)
        @test typeof(FacetValues(fqr, (u = ipu, p = ipp, T = ipT))) === typeof(fmv)
        @test propertynames(fmv) == (:u, :p, :T)

        @test fmv.p === fmv.T # Correct aliasing for identical interpolations
        @test fmv.u !== fmv.p
        @test Ferrite.geometric_interpolation(fmv) == Ferrite.geometric_interpolation(fvu)
        @test Ferrite.function_interpolation(fmv.u) == ipu
        @test Ferrite.function_interpolation(fmv.p) == ipp

        # Test type-stable access by hard-coded key (relies on constant propagation)
        _getufield(x) = x.u
        @inferred _getufield(fmv)

        ref_coords = Ferrite.reference_coordinates(Ferrite.geometric_interpolation(fmv))
        x = map(xref -> xref + rand(typeof(xref)) / 5, ref_coords) # Random perturbation
        ue = rand(getnbasefunctions(fmv.u))
        for facet_nr in 1:Ferrite.nfacets(fmv)
            reinit!.((fvu, fvp, fmv), (x,), facet_nr)
            @test fmv.p === fmv.T # Aliasing holds for each facet
            @test getnquadpoints(fmv) == getnquadpoints(fvu)
            for q_point in 1:getnquadpoints(fmv)
                @test getdetJdV(fmv, q_point) ≈ getdetJdV(fvu, q_point)
                @test getnormal(fmv, q_point) ≈ getnormal(fvu, q_point)
                @test spatial_coordinate(fmv, q_point, x) ≈ spatial_coordinate(fvu, q_point, x)
                for i in 1:getnbasefunctions(fmv.u)
                    @test shape_value(fmv.u, q_point, i) ≈ shape_value(fvu, q_point, i)
                    @test shape_gradient(fmv.u, q_point, i) ≈ shape_gradient(fvu, q_point, i)
                end
                for i in 1:getnbasefunctions(fmv.p)
                    @test shape_value(fmv.p, q_point, i) ≈ shape_value(fvp, q_point, i)
                    @test shape_gradient(fmv.p, q_point, i) ≈ shape_gradient(fvp, q_point, i)
                end
                @test function_value(fmv.u, q_point, ue) ≈ function_value(fvu, q_point, ue)
            end
        end

        @testset "task_local_copy(::MultiFieldFacetValues)" begin
            fmv_copy = @inferred task_local_copy(fmv)
            @test typeof(fmv_copy) === typeof(fmv)
            @test fmv_copy.p === fmv_copy.T # Aliasing preserved
            @test Ferrite.getcurrentfacet(fmv_copy) == Ferrite.getcurrentfacet(fmv)
            @test getfield(fmv_copy, :fqr) !== getfield(fmv, :fqr)
            for (qr, qr_copy) in zip(getfield(fmv, :fqr).facet_rules, getfield(fmv_copy, :fqr).facet_rules)
                @test Ferrite.getpoints(qr_copy) !== Ferrite.getpoints(qr)
                @test Ferrite.getpoints(qr_copy) == Ferrite.getpoints(qr)
                @test Ferrite.getweights(qr_copy) !== Ferrite.getweights(qr)
                @test Ferrite.getweights(qr_copy) == Ferrite.getweights(qr)
            end
            for name in (:detJdV, :normals)
                @test getfield(fmv_copy, name) !== getfield(fmv, name)
                @test getfield(fmv_copy, name) == getfield(fmv, name)
            end
            for i in eachindex(getfield(fmv, :fun_values))
                for (v, vc) in zip(getfield(fmv, :fun_values)[i], getfield(fmv_copy, :fun_values)[i])
                    test_equal_but_unaliased(v, vc)
                end
            end
        end

        @testset "Error paths specific to multi-field FacetValues" begin
            @test_throws ArgumentError getnbasefunctions(fmv)
            @test_throws "getnbasefunctions" getnbasefunctions(fmv)
            for f in (shape_value, shape_gradient, shape_symmetric_gradient, shape_divergence)
                @test_throws ArgumentError f(fmv, 1, 1)
                @test_throws "$(nameof(f))" f(fmv, 1, 1)
            end
            for f in (function_value, function_gradient, function_symmetric_gradient, function_divergence)
                @test_throws ArgumentError f(fmv, 1, ue)
                @test_throws "$(nameof(f))" f(fmv, 1, ue)
            end
        end

        @testset "show" begin
            showstring = sprint(show, MIME"text/plain"(), fmv)
            @test startswith(showstring, "FacetValues with 2 quadrature points per facet")
            @test contains(showstring, "u: Lagrange{RefQuadrilateral, 2}()^2")
            @test contains(showstring, "p: Lagrange{RefQuadrilateral, 1}()")
        end
    end

end # of testset

# Normals of an embedded surface element: unit vectors, tangent to the surface and pointing
# out of the element, independently of the orientation of the element.
function test_embedded_facet_normals(fv, ip, fqr, x)
    xc = sum(x) / length(x)
    for facet in 1:nfacets(getrefshape(ip))
        reinit!(fv, x, facet)
        for (qp, ξ) in pairs(Ferrite.getpoints(fqr, facet))
            J = Ferrite.calculate_mapping(ip, ξ, x, Val(1)).J
            surface_normal = Vec{3}(J[:, 1]) × Vec{3}(J[:, 2])
            n = getnormal(fv, qp)
            @test norm(n) ≈ 1
            @test abs(n ⋅ surface_normal) < 1.0e-12 * norm(surface_normal)
            @test n ⋅ (spatial_coordinate(fv, qp, x) - xc) > 0
        end
    end
    return
end

@testset "EmbeddedQuadrilateralFacetValues" begin
    ip = Lagrange{RefQuadrilateral, 2}()
    ip_geo = Lagrange{RefQuadrilateral, 2}()^3
    fqr = FacetQuadratureRule{RefQuadrilateral}(4)
    fv = FacetValues(fqr, ip, ip_geo)
    ref_coords = Ferrite.reference_coordinates(ip)
    coords = [
        Vec(ξ[1], ξ[2], 0.2 * ξ[1]^2 + 0.1 * ξ[2]^2 + 0.15 * ξ[1] * ξ[2])
            for ξ in ref_coords
    ]

    for facet in 1:4
        reinit!(fv, coords, facet)
        for (qp, ξfacet) in enumerate(Ferrite.getpoints(fqr, facet))
            ξ, η = ξfacet
            a₁ = Vec(1.0, 0.0, 0.4 * ξ + 0.15 * η)
            a₂ = Vec(0.0, 1.0, 0.2 * η + 0.15 * ξ)
            weighted_tangent = if facet == 1
                a₁
            elseif facet == 2
                a₂
            elseif facet == 3
                -a₁
            else
                -a₂
            end

            @test getdetJdV(fv, qp) ≈ norm(weighted_tangent) * Ferrite.getweights(fqr, facet)[qp] atol = 1.0e-10
        end
    end
    test_embedded_facet_normals(fv, ip, fqr, coords)
    # Mirrored element, i.e. with reversed orientation
    test_embedded_facet_normals(fv, ip, fqr, [Vec(x[2], x[1], x[3]) for x in coords])

    # Test unknown facet error path as its not yet tested in "test_quadrules.jl"
    J = MixedTensor2{3, 2}((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    for facet in (0, 5)
        @test_throws ArgumentError("unknown facet number") Ferrite.weighted_normal(J, RefQuadrilateral, facet)
    end
end

@testset "EmbeddedTriangleFacetValues" begin
    ip = Lagrange{RefTriangle, 2}()
    ip_geo = Lagrange{RefTriangle, 2}()^3
    fqr = FacetQuadratureRule{RefTriangle}(4)
    fv = FacetValues(fqr, ip, ip_geo)
    ref_coords = Ferrite.reference_coordinates(ip)
    coords = [
        Vec(ξ[1], ξ[2], 0.2 * ξ[1]^2 + 0.1 * ξ[2]^2 + 0.15 * ξ[1] * ξ[2])
            for ξ in ref_coords
    ]

    for facet in 1:3
        reinit!(fv, coords, facet)
        for (qp, ξfacet) in enumerate(Ferrite.getpoints(fqr, facet))
            ξ, η = ξfacet
            a₁ = Vec(1.0, 0.0, 0.4 * ξ + 0.15 * η)
            a₂ = Vec(0.0, 1.0, 0.2 * η + 0.15 * ξ)
            weighted_tangent = if facet == 1
                a₂ - a₁
            elseif facet == 2
                -a₂
            else
                a₁
            end

            @test getdetJdV(fv, qp) ≈ norm(weighted_tangent) * Ferrite.getweights(fqr, facet)[qp] atol = 1.0e-10
        end
    end
    test_embedded_facet_normals(fv, ip, fqr, coords)
    # Mirrored element, i.e. with reversed orientation
    test_embedded_facet_normals(fv, ip, fqr, [Vec(x[2], x[1], x[3]) for x in coords])

    # Test unknown facet error path as its not yet tested in "test_quadrules.jl"
    J = MixedTensor2{3, 2}((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    for facet in (0, 4)
        @test_throws ArgumentError("unknown facet number") Ferrite.weighted_normal(J, RefTriangle, facet)
    end
end

@testset "Embedded flat surface FacetValues (RefShape = $RefShape)" for RefShape in (RefTriangle, RefQuadrilateral)
    # A flat element rotated into 3D gives the rotated normals and the same detJdV as in 2D
    ip = Lagrange{RefShape, 2}()
    fqr = FacetQuadratureRule{RefShape}(3)
    fv2 = FacetValues(fqr, ip, ip^2)
    fv3 = FacetValues(fqr, ip, ip^3)
    x2 = [Vec{2}((ξ[1], ξ[2])) + 0.1 * rand(Vec{2}) for ξ in Ferrite.reference_coordinates(ip)]
    Q = Tensor{2, 3}(Matrix(qr(randn(3, 3)).Q))
    x3 = [Q ⋅ Vec{3}((x[1], x[2], 0.0)) for x in x2]
    for facet in 1:nfacets(RefShape)
        reinit!(fv2, x2, facet)
        reinit!(fv3, x3, facet)
        for qp in 1:getnquadpoints(fv2)
            n2 = getnormal(fv2, qp)
            @test getnormal(fv3, qp) ≈ Q ⋅ Vec{3}((n2[1], n2[2], 0.0))
            @test getdetJdV(fv3, qp) ≈ getdetJdV(fv2, qp)
        end
    end
end

@testset "EmbeddedLineFacetValues" begin

    for dim in (2, 3)
        for (order, ct) in zip((1, 2), (Line, QuadraticLine))
            grid = generate_grid(ct, (1,), zero(Vec{dim}), 1.2 * ones(Vec{dim}))
            transform_coordinates!(grid, x -> x + basevec(x)[1] * norm(x)^2) # Make geometry nonlinear
            ip = Lagrange{RefLine, order}()
            ip_geo = Lagrange{RefLine, order}()^dim

            dξ = 1.0e-6
            ξ = Vec{1}.([(-1.0,), (-1.0 + dξ,), (1.0 - dξ,), (1.0,)])
            qr = QuadratureRule{RefLine}(fill(NaN, 4), ξ)

            cv = CellValues(qr, ip, ip_geo)
            cell_coords = Ferrite.getcoordinates(grid, 1)
            reinit!(cv, cell_coords)

            fqr = FacetQuadratureRule{RefLine}(1)
            fv = FacetValues(fqr, ip, ip_geo)

            # Facet 1
            reinit!(fv, cell_coords, 1)
            x1 = spatial_coordinate(cv, 1, cell_coords)
            x2 = spatial_coordinate(cv, 2, cell_coords)
            @assert norm(x1 - spatial_coordinate(fv, 1, cell_coords)) < 1.0e-14 # Handle x ≈ 0
            @test getnormal(fv, 1) ≈ normalize(x1 - x2) atol = 1.0e-6
            @test getdetJdV(fv, 1) ≈ 1

            # Facet 2
            reinit!(fv, cell_coords, 2)
            x3 = spatial_coordinate(cv, 3, cell_coords)
            x4 = spatial_coordinate(cv, 4, cell_coords)
            @assert x4 ≈ spatial_coordinate(fv, 1, cell_coords)
            @test getnormal(fv, 1) ≈ normalize(x4 - x3) atol = 1.0e-6
            @test getdetJdV(fv, 1) ≈ 1
        end
    end

    # Test unknown facet error path as its not yet tested in "test_quadrules.jl"
    @test_throws ArgumentError Ferrite.weighted_normal(zero(MixedTensor2{2, 1}), RefLine, 3)
end

@testset "FacetValues worker storage" begin
    fqr = FacetQuadratureRule{RefQuadrilateral}(2)
    ip = Lagrange{RefQuadrilateral, 1}()
    fv_single = FacetValues(fqr, ip)

    # Test backend adaptation of FacetValues.
    adapted = adapt(KA.CPU(), fv_single)
    @test adapted isa FacetValues
    @test Ferrite.getcurrentfacet(adapted) == Ferrite.getcurrentfacet(fv_single)

    workers = Ferrite.distribute_to_workers(
        KA.CPU(),
        fv_single,
        2,
    )
    @test workers isa Ferrite.SoAContainer
    @test length(workers) == 2
    @test eltype(workers) === typeof(Ferrite.get_substruct(workers.soa, 1))

    # Test single-field and multi-field FacetValues
    x = [Vec((0.0, 0.0)), Vec((1.0, 0.0)), Vec((1.0, 1.0)), Vec((0.0, 1.0))]
    for ip_fun in (ip, (u = ip, p = ip)),
            update_gradients in (false, true)
        fv = FacetValues(fqr, ip_fun; update_gradients)
        workers_obj = Ferrite.distribute_to_workers(KA.CPU(), fv, 2)
        @test workers_obj isa Ferrite.SoAContainer
        @test length(workers_obj) == 2

        # Extraction through get_substruct
        fv1 = @inferred workers_obj[1]
        fv2 = @inferred workers_obj[Int32(2)]
        @test typeof(fv1) === typeof(fv2) === eltype(workers_obj)
        @test fv1 isa FacetValues
        @test fv2 isa FacetValues

        # Structural representation checks
        @test getfield(fv1, :fun_values_nt) == getfield(fv, :fun_values_nt)
        @test length(getfield(fv1, :fun_values)) == length(getfield(fv, :fun_values))
        @test length(getfield(fv1, :geo_mapping)) == length(getfield(fv, :geo_mapping))
        for (qr1, qr) in zip(getfield(fv1, :fqr).facet_rules, getfield(fv, :fqr).facet_rules)
            @test qr1.weights === qr.weights
            @test qr1.points === qr.points
        end
        @test getfield(fv1, :detJdV) isa AbstractVector
        @test getfield(fv1, :normals) isa AbstractVector

        for facet in 1:Ferrite.nfacets(ip)
            reinit!(fv1, x, facet)
            reinit!(fv2, 2.0 .* x, facet)
            reinit!(fv, x, facet)

            # Updating worker 2 must not overwrite worker 1 data
            @test Ferrite.getdetJdVs(fv1) ≈ Ferrite.getdetJdVs(fv)
            @test Ferrite.getdetJdVs(fv2) ≈ 2.0 .* Ferrite.getdetJdVs(fv)
            for qp in 1:getnquadpoints(fv)
                @test getdetJdV(fv1, qp) ≈ getdetJdV(fv, qp)
                @test getdetJdV(fv2, qp) ≈ 2.0 * getdetJdV(fv, qp)
                @test getnormal(fv1, qp) ≈ getnormal(fv, qp)
                @test getnormal(fv2, qp) ≈ getnormal(fv, qp)
            end

            for (f1, f_ref) in zip(Ferrite.get_fun_values(fv1), Ferrite.get_fun_values(fv))
                for qp in 1:getnquadpoints(fv), i in 1:getnbasefunctions(f_ref)
                    @test shape_value(f1, qp, i) ≈ shape_value(f_ref, qp, i)
                    if update_gradients
                        @test shape_gradient(f1, qp, i) ≈ shape_gradient(f_ref, qp, i)
                    end
                end
            end
        end

        # Worker independence across different facets
        reinit!(fv1, x, 1)
        reinit!(fv2, x, 2)
        @test Ferrite.getcurrentfacet(fv1) == 1
        @test Ferrite.getcurrentfacet(fv2) == 2
        @test getnormal(fv1, 1) ≈ Vec((0.0, -1.0))
        @test getnormal(fv2, 1) ≈ Vec((1.0, 0.0))
    end
end

include("facetvalues_utils.jl")
test_facetvalues(KA.CPU())
