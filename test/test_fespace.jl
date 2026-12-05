using Ferrite, Test

@testset "FESpace" begin
    ip_u = Lagrange{RefTriangle, 2}()^2
    ip_p = Lagrange{RefTriangle, 1}()
    ufield = FESpace(ip_u, :u)
    pfield = FESpace(ip_p, :p)

    @testset "construction" begin
        @test ufield isa FESpace{typeof(ip_u)}
        @test ufield.name === :u
        @test ufield.ip === ip_u
        @test nameof(ufield) === :u

        th = FESpace(ufield, pfield)
        @test th isa ProductFESpace
        @test th == ufield ⊗ pfield
        @test length(th) == 2
        @test th[1] === ufield
        @test th[:p] === pfield
        @test_throws KeyError th[:q]
        @test keys(th) == (:u, :p)
        @test collect(th) == [ufield, pfield]
        @test Ferrite._fevalues_interpolation(th) == (u = ip_u, p = ip_p)

        # Flattening of nested products
        qfield = FESpace(DiscontinuousLagrange{RefTriangle, 0}(), :q)
        @test keys(FESpace(th, qfield)) == (:u, :p, :q)
        @test keys(ufield ⊗ pfield ⊗ qfield) == (:u, :p, :q)
        @test keys(FESpace(ufield, pfield, qfield)) == (:u, :p, :q)

        # Unique names
        @test_throws ArgumentError FESpace(ufield, FESpace(ip_p, :u))

        @test repr(ufield) == "FESpace($(repr(ip_u)), :u)"
        @test repr(th) == "FESpace($(repr(ufield)), $(repr(pfield)))"
    end

    grid = generate_grid(Triangle, (3, 3))
    th = ufield ⊗ pfield

    @testset "DofHandler" begin
        dh_ref = DofHandler(grid)
        add!(dh_ref, :u, ip_u)
        add!(dh_ref, :p, ip_p)
        close!(dh_ref)

        dh = close!(add!(DofHandler(grid), th))
        @test Ferrite.getfieldnames(dh) == [:u, :p]
        @test ndofs(dh) == ndofs(dh_ref)
        @test dh.cell_dofs == dh_ref.cell_dofs

        dh2 = DofHandler(grid)
        add!(dh2, ufield)
        add!(dh2, pfield)
        close!(dh2)
        @test dh2.cell_dofs == dh_ref.cell_dofs

        dh3 = DofHandler(grid)
        sdh = SubDofHandler(dh3, Set(1:getncells(grid)))
        add!(sdh, th)
        close!(dh3)
        dh3_ref = DofHandler(grid)
        sdh_ref = SubDofHandler(dh3_ref, Set(1:getncells(grid)))
        add!(sdh_ref, :u, ip_u)
        add!(sdh_ref, :p, ip_p)
        close!(dh3_ref)
        @test dh3.cell_dofs == dh3_ref.cell_dofs

        @test dof_range(dh, ufield) == dof_range(dh, :u)
        @test dof_range(dh.subdofhandlers[1], pfield) == dof_range(dh.subdofhandlers[1], :p)
        @test Ferrite.n_components(dh, ufield) == 2
        @test Ferrite.find_field(dh, pfield) == Ferrite.find_field(dh, :p)
        sdh = dh.subdofhandlers[1]
        @test (@inferred Ferrite.getfieldinterpolation(sdh, ufield)) === ip_u
        @test_throws ArgumentError Ferrite.getfieldinterpolation(sdh, FESpace(Lagrange{RefTriangle, 1}()^2, :u))

        # Field evaluation helpers
        u = zeros(ndofs(dh))
        apply_analytical!(u, dh, pfield, x -> x[1] + 2x[2])
        u_ref = zeros(ndofs(dh))
        apply_analytical!(u_ref, dh, :p, x -> x[1] + 2x[2])
        @test u == u_ref
        @test evaluate_at_grid_nodes(dh, u, pfield) == evaluate_at_grid_nodes(dh, u, :p)
        points = [Vec((0.1, 0.2)), Vec((-0.3, 0.4))]
        ph = PointEvalHandler(grid, points)
        @test evaluate_at_points(ph, dh, u, pfield) ≈ [x[1] + 2x[2] for x in points]
    end

    @testset "FEValues" begin
        qr = QuadratureRule{RefTriangle}(2)
        fqr = FacetQuadratureRule{RefTriangle}(2)

        cv = CellValues(qr, ufield)
        @test cv isa Ferrite.SingleFieldCellValues
        @test Ferrite.function_interpolation(cv) == ip_u
        @test CellValues(Float32, qr, ufield) isa CellValues
        @test CellValues(qr, ufield, Lagrange{RefTriangle, 1}(); update_hessians = true) isa CellValues

        mcv = CellValues(qr, th)
        @test mcv isa MultiFieldCellValues
        @test propertynames(mcv) == (:u, :p)
        @test getnbasefunctions(mcv.u) == getnbasefunctions(ip_u)
        @test getnbasefunctions(mcv.p) == getnbasefunctions(ip_p)

        fv = FacetValues(fqr, pfield)
        @test getnbasefunctions(fv) == getnbasefunctions(ip_p)
        mfv = FacetValues(Float64, fqr, th)
        @test propertynames(mfv) == (:u, :p)

        iv = InterfaceValues(fqr, th)
        @test getnbasefunctions(iv.u) == 2 * getnbasefunctions(ip_u)
        @test InterfaceValues(fqr, ufield, Lagrange{RefTriangle, 1}()) isa InterfaceValues

        pv = PointValues(pfield)
        @test getnbasefunctions(pv) == getnbasefunctions(ip_p)
        @test PointValues(Float32, pfield) isa PointValues
    end

    @testset "Constraints" begin
        dh = close!(add!(DofHandler(grid), th))
        ∂Ω = union(getfacetset(grid, "left"), getfacetset(grid, "bottom"))

        ch1 = ConstraintHandler(dh)
        add!(ch1, Dirichlet(ufield, ∂Ω, x -> zero(x)))
        add!(ch1, Dirichlet(pfield, getfacetset(grid, "top"), x -> 1.0))
        close!(ch1)
        ch2 = ConstraintHandler(dh)
        add!(ch2, Dirichlet(:u, ∂Ω, x -> zero(x)))
        add!(ch2, Dirichlet(:p, getfacetset(grid, "top"), x -> 1.0))
        close!(ch2)
        @test ch1.prescribed_dofs == ch2.prescribed_dofs

        dbc = Dirichlet(ufield, ∂Ω, x -> 0.0, [2])
        @test dbc.components == [2]
        @test_throws ArgumentError Dirichlet(ufield, ∂Ω, x -> 0.0, [3])
        @test_throws ArgumentError Dirichlet(pfield, ∂Ω, x -> 0.0, [2])

        pd = PeriodicDirichlet(ufield, ["left" => "right"], [1])
        @test pd.field_name === :u
        @test pd.components == [1]
        @test_throws ArgumentError PeriodicDirichlet(ufield, ["left" => "right"], [3])
        @test PeriodicDirichlet(pfield, ["left" => "right"]).field_name === :p
        @test PeriodicDirichlet(ufield, ["left" => "right"], (x, t) -> zero(x), [1, 2]).components == [1, 2]
        @test_throws ArgumentError PeriodicDirichlet(ufield, ["left" => "right"], nothing, [1, 3])

        ch3 = ConstraintHandler(dh)
        add!(ch3, PeriodicDirichlet(ufield, ["left" => "right"]))
        close!(ch3)
        ch4 = ConstraintHandler(dh)
        add!(ch4, PeriodicDirichlet(:u, ["left" => "right"]))
        close!(ch4)
        @test ch3.prescribed_dofs == ch4.prescribed_dofs

        pdbc = ProjectedDirichlet(FESpace(RaviartThomas{RefTriangle, 1}(), :q), getfacetset(grid, "left"), (x, t, n) -> 0.0; qr_order = 3)
        @test pdbc.field_name === :q

        @test Ferrite.AMR.ConformityConstraint(ufield).field_name === :u
    end
end
