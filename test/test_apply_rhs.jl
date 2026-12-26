# Imports for parallel (isolated) test execution:
using SparseArrays

function test_apply_rhs()
    grid = generate_grid(Quadrilateral, (20, 20))
    ip = Lagrange{RefQuadrilateral, 1}()
    qr = QuadratureRule{RefQuadrilateral}(2)
    cellvalues = CellValues(qr, ip)

    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)

    K = allocate_matrix(dh)

    ch = ConstraintHandler(dh)

    ∂Ω = union(getfacetset.((grid,), ["left", "right"])...)
    dbc = Dirichlet(:u, ∂Ω, (x, t) -> 0)
    add!(ch, dbc)

    ∂Ω = union(getfacetset.((grid,), ["top", "bottom"])...)
    dbc = Dirichlet(:u, ∂Ω, (x, t) -> 2)
    add!(ch, dbc)

    close!(ch)
    update!(ch, 0.0)

    function doassemble!(
            cellvalues::CellValues,
            K::SparseMatrixCSC,
            dh::DofHandler,
        )

        n_basefuncs = getnbasefunctions(cellvalues)
        Ke = zeros(n_basefuncs, n_basefuncs)
        fe = zeros(n_basefuncs)

        f = zeros(ndofs(dh))
        assembler = start_assemble(K, f)

        @inbounds for cell in CellIterator(dh)
            fill!(Ke, 0)
            fill!(fe, 0)

            reinit!(cellvalues, cell)

            for q_point in 1:getnquadpoints(cellvalues)
                dΩ = getdetJdV(cellvalues, q_point)

                for i in 1:n_basefuncs
                    v = shape_value(cellvalues, q_point, i)
                    ∇v = shape_gradient(cellvalues, q_point, i)
                    fe[i] += v * dΩ
                    for j in 1:n_basefuncs
                        ∇u = shape_gradient(cellvalues, q_point, j)
                        Ke[i, j] += (∇v ⋅ ∇u) * dΩ
                    end
                end
            end

            assemble!(assembler, celldofs(cell), Ke, fe)
        end
        return K, f
    end

    K, f = doassemble!(cellvalues, K, dh)
    A = allocate_matrix(dh)
    A, g = doassemble!(cellvalues, A, dh)
    rhsdata = get_rhs_data(ch, A)

    apply!(K, f, ch)
    apply!(A, ch) # need to apply bcs to A once
    apply_rhs!(rhsdata, g, ch)
    u₁ = K \ f
    u₂ = A \ g
    return u₁, u₂
end

u1, u2 = test_apply_rhs()
@test u1 == u2

@testset "apply_rhs! with prescribed master dofs" begin
    # The rhs must be the same as from `apply!`/`apply_zero!`, and the solution must fulfill
    # the constraints, independently of the order of the master and constrained dofs.
    dh = close!(add!(DofHandler(generate_grid(Line, (5,))), :u, Lagrange{RefLine, 1}()))
    n = ndofs(dh)
    for (slave, master) in ((3, 1), (1, 3)), b in (0.0, 1.0)
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(slave, [master => 0.5], 0.2))
        add!(ch, Dirichlet(:u, Set(master), Returns(b)))
        add!(ch, Dirichlet(:u, Set(n), Returns(0.0)))
        close!(ch)
        K = allocate_matrix(dh, ch)
        for i in 1:n, j in max(1, i - 1):min(n, i + 1)
            K[i, j] = i == j ? 4.0 : -1.0
        end
        f = collect(1.0:n)
        data = get_rhs_data(ch, K)

        K1, f1, f2 = copy(K), copy(f), copy(f)
        apply!(K1, f1, ch)
        apply_rhs!(data, f2, ch)
        @test f1 ≈ f2
        @test apply!(K1 \ f2, ch)[master] ≈ (K1 \ f2)[master] ≈ b

        K1, f1, f2 = copy(K), copy(f), copy(f)
        apply_zero!(K1, f1, ch)
        apply_rhs!(data, f2, ch, true)
        @test f1 ≈ f2
    end
end
