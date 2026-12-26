# Imports for parallel (isolated) test execution:
using LinearAlgebra, SparseArrays, Logging

@testset "symmetric constraint storage validation" begin
    grid = generate_grid(Line, (1,))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint(1, Pair{Int, Float64}[], 2.0))
    close!(ch)
    K = Symmetric(sparse([1.0 2.0; 2.0 3.0]), :L)
    f = [4.0, 5.0]
    @test_throws ArgumentError apply!(K, f, ch)
    @test_throws ArgumentError apply_zero!(K, f, ch)
    @test_throws ArgumentError apply!(K, ch)
    @test_throws ArgumentError Ferrite.add_inhomogeneities!(f, K, ch)
    @test parent(K) == [1.0 2.0; 2.0 3.0]
    @test f == [4.0, 5.0]
end

@testset "constraint matrix with prescribed masters" begin
    grid = generate_grid(Line, (2,))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine, 1}())
    close!(dh)
    for master in (1, 3), weight in (0.0, -2.0)
        free = 4 - master
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(master, Pair{Int, Float64}[], 2.0))
        entries = [master => 3.0]
        iszero(weight) || push!(entries, free => weight)
        add!(ch, AffineConstraint(2, entries, 1.0))
        close!(ch)
        C, g = Ferrite.create_constraint_matrix(ch)
        @test size(C) == (3, 1)
        for value in (0.0, 5.0)
            u = zeros(3)
            u[free] = value
            apply!(u, ch)
            @test C * [value] + g == u
        end
    end

    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint(1, Pair{Int, Float64}[], 2.0))
    add!(ch, AffineConstraint(2, [1 => 3.0], 1.0))
    add!(ch, AffineConstraint(3, Pair{Int, Float64}[], 5.0))
    close!(ch)
    C, g = Ferrite.create_constraint_matrix(ch)
    @test size(C) == (3, 0)
    @test C * Float64[] + g == apply!(zeros(3), ch)
end

# Minimal atomic assembler used to verify that `apply_assemble!` propagates its atomic
# mode into the non-local constraint condensation before regular assembly.
struct AtomicApplyAssembler{M, V} <: Ferrite.AbstractAssembler{Float64}
    K::M
    f::V
end
struct AtomicProbeArray{N} <: AbstractArray{Float64, N}
    data::Array{Float64, N}
    atomics::Vector{Bool}
end
AtomicProbeArray(data::Array{Float64, N}) where {N} = AtomicProbeArray{N}(data, Bool[])
Base.size(A::AtomicProbeArray) = size(A.data)
Base.getindex(A::AtomicProbeArray, I...) = getindex(A.data, I...)
Base.setindex!(A::AtomicProbeArray, v, I...) = setindex!(A.data, v, I...)

Ferrite.matrix_handle(a::AtomicApplyAssembler) = a.K
Ferrite.vector_handle(a::AtomicApplyAssembler) = a.f
Ferrite._is_atomic(::AtomicApplyAssembler) = true
function Ferrite.assemble!(
        ::AtomicApplyAssembler, ::AbstractVector{<:Integer}, ::AbstractMatrix,
        ::AbstractVector
    )
    return
end
function Ferrite.addindex!(A::AtomicProbeArray{1}, v::Float64, i::Int, ::Val{atomic} = Val(false)) where {atomic}
    push!(A.atomics, atomic)
    A.data[i] += v
    return A
end
function Ferrite.addindex!(A::AtomicProbeArray{2}, v::Float64, i::Int, j::Int, ::Val{atomic} = Val(false)) where {atomic}
    push!(A.atomics, atomic)
    A.data[i, j] += v
    return A
end

# misc constraint tests

@testset "constructors and error checking" begin
    grid = generate_grid(Triangle, (2, 2))
    Γ = getfacetset(grid, "left")
    face_map = collect_periodic_facets(grid, "left", "right")
    dh = DofHandler(grid)
    add!(dh, :s, Lagrange{RefTriangle, 1}())
    add!(dh, :v, Lagrange{RefTriangle, 1}()^2)
    add!(dh, :z, DiscontinuousLagrange{RefTriangle, 0}())
    add!(dh, :sd, DiscontinuousLagrange{RefTriangle, 1}())
    add!(dh, :vd, DiscontinuousLagrange{RefTriangle, 1}()^2)
    close!(dh)
    ch = ConstraintHandler(dh)
    # Dirichlet
    @test_throws ErrorException("components are empty: $(Int)[]") Dirichlet(:u, Γ, (x, t) -> 0, Int[])
    @test_throws ErrorException("components not sorted: [2, 1]") Dirichlet(:u, Γ, (x, t) -> 0, Int[2, 1])
    @test_throws ErrorException("components not unique: [2, 2]") Dirichlet(:u, Γ, (x, t) -> 0, Int[2, 2])
    @test_throws ErrorException("No dof prescribed for order 0 interpolations") add!(ch, Dirichlet(:z, Γ, (x, t) -> 0))
    for (s, v) in [(:s, :v), (:sd, :vd)]
        ## Scalar
        dbc = Dirichlet(s, Γ, (x, t) -> 0)
        add!(ch, dbc)
        @test ch.dbcs[end].components == [1]
        dbc = Dirichlet(s, Γ, (x, t) -> 0, [1])
        add!(ch, dbc)
        @test ch.dbcs[end].components == [1]
        dbc = Dirichlet(s, Γ, (x, t) -> 0, [1, 2])
        @test_throws ErrorException("components [1, 2] not within range of field :$s (1 dimension(s))") add!(ch, dbc)
        dbc = Dirichlet(:p, Γ, (x, t) -> 0)
        @test_throws ErrorException("No overlap between dbc::Dirichlet and fields in the ConstraintHandler's DofHandler") add!(ch, dbc)
        ## Vector
        dbc = Dirichlet(v, Γ, (x, t) -> 0)
        add!(ch, dbc)
        @test ch.dbcs[end].components == [1, 2]
        dbc = Dirichlet(v, Γ, (x, t) -> 0, [1])
        add!(ch, dbc)
        @test ch.dbcs[end].components == [1]
        dbc = Dirichlet(v, Γ, (x, t) -> 0, [2, 3])
        @test_throws ErrorException("components [2, 3] not within range of field :$v (2 dimension(s))") add!(ch, dbc)
    end
    # PeriodicDirichlet
    @test_throws ErrorException("components are empty: $(Int)[]") PeriodicDirichlet(:u, face_map, Int[])
    @test_throws ErrorException("components not sorted: [2, 1]") PeriodicDirichlet(:u, face_map, Int[2, 1])
    @test_throws ErrorException("components not unique: [2, 2]") PeriodicDirichlet(:u, face_map, Int[2, 2])
    ## Scalar
    pdbc = PeriodicDirichlet(:s, face_map)
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1]
    pdbc = PeriodicDirichlet(:s, face_map, (x, t) -> 0)
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1]
    pdbc = PeriodicDirichlet(:s, face_map, [1])
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1]
    pdbc = PeriodicDirichlet(:s, face_map, [1, 2])
    @test_throws ErrorException("components [1, 2] not within range of field :s (1 dimension(s))") add!(ConstraintHandler(dh), pdbc)
    pdbc = PeriodicDirichlet(:p, face_map)
    @test_throws ErrorException("Did not find field :p in DofHandler (existing fields: [:s, :v, :z, :sd, :vd]).") add!(ConstraintHandler(dh), pdbc)
    ## Vector
    pdbc = PeriodicDirichlet(:v, face_map)
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1, 2]
    pdbc = PeriodicDirichlet(:v, face_map, (x, t) -> 0 * x)
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1, 2]
    pdbc = PeriodicDirichlet(:v, face_map, rand(2, 2))
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1, 2]
    pdbc = PeriodicDirichlet(:v, face_map, rand(1, 1))
    @test_throws ErrorException("size of rotation matrix does not match the number of components") add!(ConstraintHandler(dh), pdbc)
    pdbc = PeriodicDirichlet(:v, face_map, (x, t) -> 0, [1])
    add!(ConstraintHandler(dh), pdbc)
    @test pdbc.components == [1]
    pdbc = PeriodicDirichlet(:v, face_map, (x, t) -> 0, [2, 3])
    @test_throws ErrorException("components [2, 3] not within range of field :v (2 dimension(s))") add!(ConstraintHandler(dh), pdbc)
    pdbc = PeriodicDirichlet(:v, face_map, rand(2, 2), [2, 3])
    @test_throws ErrorException("components [2, 3] not within range of field :v (2 dimension(s))") add!(ConstraintHandler(dh), pdbc)
end

@testset "node bc" begin
    grid = generate_grid(Triangle, (1, 1))
    addnodeset!(grid, "nodeset", x -> x[2] == -1 || x[1] == -1)
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefTriangle, 1}()^2)
    add!(dh, :p, Lagrange{RefTriangle, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    dbc1 = Dirichlet(:u, getnodeset(grid, "nodeset"), (x, t) -> x, [1, 2])
    # Add type-spec to function, test https://github.com/Ferrite-FEM/Ferrite.jl/issues/1006
    dbc2 = Dirichlet(:p, getnodeset(grid, "nodeset"), (x::Vec, t::Real) -> 0, 1)
    add!(ch, dbc1)
    add!(ch, dbc2)
    close!(ch)
    update!(ch)

    @test ch.prescribed_dofs == collect(1:9)
    @test ch.inhomogeneities == [-1, -1, 1, -1, -1, 1, 0, 0, 0]

    ## test node bc with subsets
    dim = 2
    mesh = generate_grid(QuadraticQuadrilateral, (2, 1))
    addcellset!(mesh, "set1", Set(1))
    addcellset!(mesh, "set2", Set(2))
    addnodeset!(mesh, "bottom", Set(1:5))

    dh = DofHandler(mesh)

    ip_quadratic = Lagrange{RefQuadrilateral, 2}()^dim
    ip_linear = Lagrange{RefQuadrilateral, 1}()
    sdh1 = SubDofHandler(dh, getcellset(mesh, "set1"))
    add!(sdh1, :u, ip_quadratic)
    add!(sdh1, :c, ip_linear)
    sdh2 = SubDofHandler(dh, getcellset(mesh, "set2"))
    add!(sdh2, :u, ip_quadratic)
    close!(dh)

    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getnodeset(mesh, "bottom"), (x, t) -> 1.0, 1))
    add!(ch, Dirichlet(:c, getnodeset(mesh, "bottom"), (x, t) -> 2.0, 1))
    close!(ch)
    update!(ch)

    @test ch.prescribed_dofs == [1, 3, 9, 19, 20, 23, 27]
    @test ch.inhomogeneities == [1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0]

    ## Fields on subdomain
    dim = 2
    mesh = generate_grid(Quadrilateral, (2, 1))
    addcellset!(mesh, "set1", Set(1))
    addcellset!(mesh, "set2", Set(2))

    ip = Lagrange{RefQuadrilateral, 1}()

    dh = DofHandler(mesh)
    sdh1 = SubDofHandler(dh, getcellset(mesh, "set1"))
    add!(sdh1, :u, ip^dim)
    sdh2 = SubDofHandler(dh, getcellset(mesh, "set2"))
    add!(sdh2, :u, ip^dim)
    add!(sdh2, :c, ip)
    close!(dh)

    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(mesh, "bottom"), (x, t) -> 1.0, 1))
    add!(ch, Dirichlet(:c, getfacetset(mesh, "bottom"), (x, t) -> 2.0, 1))
    close!(ch)
    update!(ch)

    @test ch.prescribed_dofs == [1, 3, 9, 13, 14]
    @test ch.inhomogeneities == [1.0, 1.0, 1.0, 2.0, 2.0]
end

@testset "edge bc" begin
    grid = generate_grid(Hexahedron, (1, 1, 1))
    edge = Ferrite.create_edgeset(grid, x -> x[1] ≈ -1.0 && x[3] ≈ -1.0)

    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefHexahedron, 1}()^3)
    add!(dh, :p, Lagrange{RefHexahedron, 1}())
    close!(dh)

    ch = ConstraintHandler(dh)
    dbc1 = Dirichlet(:u, edge, (x, t) -> x, [1, 2, 3])
    add!(ch, dbc1)
    close!(ch)
    update!(ch)

    @test ch.prescribed_dofs == [1, 2, 3, 10, 11, 12]
    @test ch.inhomogeneities == [-1.0, -1.0, -1.0, -1.0, 1.0, -1.0]


    #Shell mesh edge bcs
    nodes = [
        Node{3, Float64}(Vec(0.0, 0.0, 0.0)), Node{3, Float64}(Vec(1.0, 0.0, 0.0)),
        Node{3, Float64}(Vec(1.0, 1.0, 0.0)), Node{3, Float64}(Vec(0.0, 1.0, 0.0)),
        Node{3, Float64}(Vec(2.0, 0.0, 0.0)), Node{3, Float64}(Vec(2.0, 2.0, 0.0)),
    ]

    cells = [Quadrilateral((1, 2, 3, 4)), Quadrilateral((2, 5, 6, 3))]
    grid = Grid(cells, nodes)

    #3d quad with 1st order 2d interpolation
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefQuadrilateral, 2}())
    add!(dh, :θ, Lagrange{RefQuadrilateral, 2}())
    close!(dh)

    edge = Ferrite.create_edgeset(grid, x -> x[2] ≈ 0.0) #bottom edge
    ch = ConstraintHandler(dh)
    dbc1 = Dirichlet(:θ, edge, (x, t) -> (0.0,), [1])
    add!(ch, dbc1)
    close!(ch)
    update!(ch)

    @test ch.prescribed_dofs == [10, 11, 14, 25, 27]
end

@testset "discontinuous ip constraints" begin
    grid = generate_grid(Hexahedron, (1, 1, 1))
    bottom_edge = Ferrite.create_edgeset(grid, x -> x[3] ≈ -1.0)
    dh = DofHandler(grid)
    add!(dh, :u, DiscontinuousLagrange{RefHexahedron, 1}()^3)
    add!(dh, :p, DiscontinuousLagrange{RefHexahedron, 1}())
    close!(dh)

    face_ch = ConstraintHandler(dh)
    face_dbc = Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> x, [1, 2, 3])
    add!(face_ch, face_dbc)
    close!(face_ch)
    update!(face_ch)

    edge_ch = ConstraintHandler(dh)
    edge_dbc = Dirichlet(:u, bottom_edge, (x, t) -> x, [1, 2, 3])
    add!(edge_ch, edge_dbc)
    close!(edge_ch)
    update!(edge_ch)

    @test edge_ch.prescribed_dofs == face_ch.prescribed_dofs == collect(1:12)
    @test edge_ch.inhomogeneities == face_ch.inhomogeneities == reduce(vcat, getcoordinates(grid, 1)[1:4])

    # This can be merged with the continuous test or removed.
    # Shell mesh edge bcs
    nodes = [
        Node{3, Float64}(Vec(0.0, 0.0, 0.0)), Node{3, Float64}(Vec(1.0, 0.0, 0.0)),
        Node{3, Float64}(Vec(1.0, 1.0, 0.0)), Node{3, Float64}(Vec(0.0, 1.0, 0.0)),
        Node{3, Float64}(Vec(2.0, 0.0, 0.0)), Node{3, Float64}(Vec(2.0, 2.0, 0.0)),
    ]

    cells = [Quadrilateral((1, 2, 3, 4)), Quadrilateral((2, 5, 6, 3))]
    grid = Grid(cells, nodes)

    # 3d quad with 1st order 2d interpolation
    dh = DofHandler(grid)
    add!(dh, :u, DiscontinuousLagrange{RefQuadrilateral, 2}())
    add!(dh, :θ, DiscontinuousLagrange{RefQuadrilateral, 2}())
    close!(dh)

    bottom_edge = Ferrite.create_edgeset(grid, x -> x[2] ≈ 0.0)
    edge_ch = ConstraintHandler(dh)
    edge_dbc = Dirichlet(:θ, bottom_edge, (x, t) -> (0.0,), [1])
    add!(edge_ch, edge_dbc)
    close!(edge_ch)
    update!(edge_ch)

    @test edge_ch.prescribed_dofs == [10, 11, 14, 28, 29, 32]
end
#@testset "edge bc mixed grid" begin
#    # Test mesh
#    # 6---7---8---9---10
#    # |   |2 /|   |   |     :u 1:5
#    # | 1 | / | 4 | 5 |     :v 1:2
#    # |   |/ 3|   |   |
#    # 1---2---3---4---5
#    #
#    # |---A---|---B---|
#    #     |---C---|
#    #
#    # Dofs per node (note, depends on push! order below) (:u, [:v])
#    # node nr     1        2      3      4      5      6      7      8       9     10
#    nodedofs = [(1, 5), (2, 6), (11,), (12,), (14,), (4,8), (3,7), (9,10), (13,), (15,)]

#    # Create Grid based on above drawing
#    nodes = [Node{2,Float64}(Vec{2,Float64}((i, j))) for j in 0:1 for i in 0:4]
#    quadcells = [Quadrilateral((i, i+1, i+6, i+5)) for i in [1, 3, 4]]
#    tricells = [Triangle((2,8,7)), Triangle((2,3,8))]
#    cells = [quadcells[1], tricells..., quadcells[2:end]...]
#    cellsets = Dict("onlyuQ" => Set(4:5), "onlyuT" => Set(3:3),
#                    "uandvQ" => Set(1:1), "uandvT" => Set(2:2))
#    facesets = Dict("A" => Set((FaceIndex(1,1), FaceIndex(3,1))),
#                    "B" => Set((FaceIndex(4,1), FaceIndex(5,1))),
#                    "C" => Set((FaceIndex(3,1), FaceIndex(4,1))))
#    grid = Grid(cells, nodes, cellsets=cellsets, facesets=facesets)

#    # Create DofHandler based on grid
#    dim = Ferrite.getspatialdim(grid)  # 2
#    ip_quad = Lagrange{RefQuadrilateral,1}()
#    ip_tria = Lagrange{RefTetrahedron,1}()
#    dh = DofHandler(grid)
#    field_uT = Field(:u, ip_tria)
#    field_uQ = Field(:u, ip_quad)
#    field_vT = Field(:v, ip_tria)
#    field_vQ = Field(:v, ip_quad)

#    # Order important for test to ensure consistent dof ordering
#    add!(dh, FieldHandler([field_uQ, field_vQ], getcellset(grid, "uandvQ")))
#    add!(dh, FieldHandler([field_uT, field_vT], getcellset(grid, "uandvT")))
#    add!(dh, FieldHandler([field_uT], getcellset(grid, "onlyuT")))
#    add!(dh, FieldHandler([field_uQ], getcellset(grid, "onlyuQ")))
#    close!(dh)

#    # Add constraints
#    ch = ConstraintHandler(dh)
#    dA_u = Dirichlet(:u, getfacetset(grid, "A"), (x,t) -> 1.0)
#    dA_v = Dirichlet(:v, getfacetset(grid, "A"), (x,t) -> 2.0)
#    dB_u = Dirichlet(:u, getfacetset(grid, "B"), (x,t) -> 3.0)  # Note, overwrites dA_u on node 3
#    dB_v = Dirichlet(:v, getfacetset(grid, "B"), (x,t) -> 4.0)  # :v not on cells with "B"-faces
#    dC_v = Dirichlet(:v, getfacetset(grid, "C"), (x,t) -> 5.0)  # :v not on cells with "C"-faces
#    dN_u = Dirichlet(:u, Set(10), (x,t) -> 6.0)                # Add on node 10

#    @test_logs min_level=Logging.Warn add!(ch, dA_u)    # No warning should be issued
#    @test_logs min_level=Logging.Warn add!(ch, dA_v)    # No warning should be issued
#    @test_logs min_level=Logging.Warn add!(ch, dB_u)    # No warning should be issued
#    @test_throws ErrorException add!(ch, dB_v)  # Warn about :v not in cells connected with dB_v's faceset
#    @test_throws ErrorException add!(ch, dC_v)  # Warn about :v not in cells connected with dC_v's faceset
#    @test_logs min_level=Logging.Warn add!(ch, dN_u)    # No warning should be issued (add to node)
#    close!(ch)

#    # The full bottom part of the mesh has been prescribed
#    @test sort(ch.prescribed_dofs) == sort(push!([nd[i] for nd in nodedofs[1:5] for i in 1:length(nd)], 15))

#    # Test that the correct dofs have been prescribed
#    update!(ch, 0.0)
#    #                 nodes       N1,  N2,  N1,  N2,  N3,  N4,  N5   N10
#    #                 field       :u,  :u,  :v,  :v,  :u,  :u,  :u   :u
#    #                   dof        1,   2,   5,   6,  11,  12,  14   15
#    @test ch.inhomogeneities == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 6.0]
#    # Note that dB_u overwrite dA_u @ N3, hence the value 3.0 there
#end

@testset "affine constraints" begin

    grid = generate_grid(Line, (10,))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine, 1}())
    close!(dh)

    @testset "nonsymmetric matrix condensation" begin
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [3 => 2.0], 0.0))
        add!(ch, AffineConstraint(2, [4 => 3.0], 0.0))
        close!(ch)

        C, _ = Ferrite.create_constraint_matrix(ch)
        K = sparse(reshape(1.0:(ndofs(dh)^2), ndofs(dh), ndofs(dh)))
        Kcondensed = C' * K * C
        apply!(K, ch)
        @test K[ch.free_dofs, ch.free_dofs] == Kcondensed
    end

    test_acs = [
        # Simple homogeneous constraint
        [AffineConstraint(4, [(7 => 1.0)], 0.0)],
        # Two dofs and inhomogeneity
        [AffineConstraint(2, [(5 => 1.0), (6 => 2.0)], 1.0)],
        # Two linear constraints
        [
            AffineConstraint(2, [9 => 1.0], 0.0),
            AffineConstraint(3, [9 => 1.0], 0.0),
        ],
        #
        [
            AffineConstraint(2, [7 => 3.0, 8 => 1.0], -1.0),
            AffineConstraint(4, [9 => -1.0], 2.0),
        ],
    ]

    for acs in test_acs
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0.0))
        for lc in acs
            add!(ch, lc)
        end
        close!(ch)
        update!(ch, 0.0)
        C, g = Ferrite.create_constraint_matrix(ch)

        # Assemble
        K = allocate_matrix(dh, ch)
        f = zeros(ndofs(dh)); f[end] = 1.0
        Kl = allocate_matrix(dh, ch)
        fl = copy(f)
        assembler = start_assemble(Kl, fl)
        for cell in CellIterator(dh)
            local_matrix = 2.0 * [1 -1; -1 1]
            local_vector = zeros(2)
            K[celldofs(cell), celldofs(cell)] += local_matrix
            # Assemble with local condensation
            apply_assemble!(assembler, ch, celldofs(cell), local_matrix, local_vector)
        end
        fl[end] += 1
        copies = (K = copy(K), f1 = copy(f), f2 = copy(f))

        # Solve by actually condensing the matrix
        ff = C' * (f - K * g)
        KK = C' * K * C
        _aa = KK \ ff
        aa = C * _aa + g

        # Solving by modifying K inplace
        apply!(K, f, ch)
        a = K \ f
        apply!(a, ch)

        # Solve with matrix assembled by local condensation
        al = Kl \ fl
        apply!(al, ch)

        # Solve with extracted RHS data
        rhs = get_rhs_data(ch, copies.K)
        apply!(copies.K, ch)
        apply_rhs!(rhs, copies.f1, ch)
        a_rhs1 = apply!(copies.K \ copies.f1, ch)
        apply_rhs!(rhs, copies.f2, ch)
        a_rhs2 = apply!(copies.K \ copies.f2, ch)

        @test a ≈ aa ≈ al ≈ a_rhs1 ≈ a_rhs2
    end

    # Test nonlinear solution procedure (on linear problem) with affine constraints
    # using standard assembly (i.e. not local condensation)
    @testset "nonlinear" begin
        params = (k = 1.0, f = 1.0, a = 1.0, b = 0.2, tol = 1.0e-10, maxiter = 2)
        grid = generate_grid(Line, (2,)); addfacetset!(grid, "center", x -> x[1] ≈ 0.0)
        dh = DofHandler(grid); add!(dh, :u, Lagrange{RefLine, 1}()); close!(dh)

        function doassemble!(K, r, dh, a, params)
            # Spring elements
            k = params.k
            Ke = [k -k; -k k]
            # Quick and dirty assem
            assembler = start_assemble(K, r)
            for cell in CellIterator(dh)
                ae = a[celldofs(cell)]
                re = Ke * ae
                assemble!(assembler, celldofs(cell), Ke, re)
            end
            r[3] -= params.f # Force on the main dof (right side)
        end

        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "center"), (x, t) -> Vec{1}((0.0,))))
        add!(ch, AffineConstraint(1, [3 => params.a], params.b))
        close!(ch)

        K = allocate_matrix(dh, ch)
        r = zeros(ndofs(dh))
        a = zeros(ndofs(dh))

        # Nonlinear solution
        apply!(a, ch)
        for niter in 0:params.maxiter
            doassemble!(K, r, dh, a, params)
            apply_zero!(K, r, ch)
            norm(r) < params.tol && break
            Δa = -K \ r
            apply_zero!(Δa, ch)
            a .+= Δa
        end
        @test norm(r) < params.tol
        a_nonlinear = copy(a)

        # Linear solution
        fill!(a, NaN) # (not used)
        doassemble!(K, r, dh, a, params)
        f = zero(r); f[end] = params.f
        apply!(K, f, ch)
        a_linear = K \ f
        apply!(a_linear, ch)

        # Analytical comparison
        a3 = (params.f / params.k - params.b) / (1 + params.a)
        a_analytical = [params.a * a3 + params.b; 0.0; a3]
        @test a_linear ≈ a_analytical
        @test a_nonlinear ≈ a_analytical
    end
end

# Rotate -pi/2 around dir
function rotpio2(v, dir = 3)
    v3 = Vec{3}(i -> i <= length(v) ? v[i] : 0.0)
    z = Vec{3}(i -> i == dir ? 1.0 : 0.0)
    rv = Tensors.rotate(v3, z, -pi / 2)
    return typeof(v)(i -> rv[i])
end

@testset "periodic bc: collect_periodic_facets" begin
    # 1D (TODO: Broken)
    # grid = generate_grid(Line, (2,))
    # face_map = collect_periodic_facets(grid)


    # 2D quad grid
    #       3       3
    #   ┌───────┬───────┐
    #   │       │       │
    # 4 │   3   │   4   │ 2
    #   │       │       │
    #   ├───────┼───────┤
    #   │       │       │
    # 4 │   1   │   2   │ 2
    #   │       │       │
    #   └───────┴───────┘
    #       1       1
    for grid in (generate_grid(Quadrilateral, (2, 2)), generate_grid(QuadraticQuadrilateral, (2, 2)))
        correct_map = [
            PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(3, 3), 0x00, true),
            PeriodicFacetPair(FacetIndex(2, 1), FacetIndex(4, 3), 0x00, true),
            PeriodicFacetPair(FacetIndex(1, 4), FacetIndex(2, 2), 0x00, true),
            PeriodicFacetPair(FacetIndex(3, 4), FacetIndex(4, 2), 0x00, true),
        ]

        # Brute force path with no boundary info
        face_map = collect_periodic_facets(grid)
        @test issetequal(face_map, correct_map)

        # Brute force path with boundary info
        face_map = collect_periodic_facets(
            grid,
            union(
                getfacetset(grid, "left"),
                getfacetset(grid, "bottom"),
            ),
            union(
                getfacetset(grid, "right"),
                getfacetset(grid, "top"),
            )
        )
        @test issetequal(face_map, correct_map)

        # Brute force, keeping the mirror/image ordering
        face_map = collect_periodic_facets(
            grid,
            union(
                getfacetset(grid, "right"),
                getfacetset(grid, "top"),
            ),
            union(
                getfacetset(grid, "left"),
                getfacetset(grid, "bottom"),
            )
        )
        @test issetequal(face_map, map(x -> PeriodicFacetPair(x.image, x.mirror, x.rotation, x.mirrored), correct_map))

        # Known pairs with transformation
        face_map = collect_periodic_facets(grid, "left", "right", x -> x - Vec{2}((2.0, 0.0)))
        collect_periodic_facets!(face_map, grid, "bottom", "top", x -> x - Vec{2}((0.0, 2.0)))
        @test issetequal(face_map, correct_map)

        # More advanced transformation by rotation
        face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
        collect_periodic_facets!(face_map, grid, "right", "top", rotpio2)
        @test issetequal(
            face_map, [
                PeriodicFacetPair(FacetIndex(3, 4), FacetIndex(1, 1), 0x00, false),
                PeriodicFacetPair(FacetIndex(1, 4), FacetIndex(2, 1), 0x00, false),
                PeriodicFacetPair(FacetIndex(2, 2), FacetIndex(4, 3), 0x00, false),
                PeriodicFacetPair(FacetIndex(4, 2), FacetIndex(3, 3), 0x00, false),
            ]
        )

        # Rotate and translate
        face_map = collect_periodic_facets(grid, "bottom", "left", x -> rotpio2(x) - Vec{2}((0.0, 2.0)))
        @test issetequal(
            face_map, [
                PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(1, 4), 0x00, true),
                PeriodicFacetPair(FacetIndex(2, 1), FacetIndex(3, 4), 0x00, true),
            ]
        )
    end

    ####################################################################

    # 2D tri grid
    #       2       2
    #   ┌───────┬───────┐
    #   │ \   6 │ \   8 │
    # 3 │   \   │   \   │ 1
    #   │ 5   \ │ 7   \ │
    #   ├───────┼───────┤
    #   │ \   2 │ \   4 │
    # 3 │   \   │   \   │ 1
    #   │ 1   \ │3    \ │
    #   └───────┴───────┘
    #       1       1

    for grid in (generate_grid(Triangle, (2, 2)), generate_grid(QuadraticTriangle, (2, 2)))

        correct_map = [
            PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(6, 2), 0x00, true),
            PeriodicFacetPair(FacetIndex(3, 1), FacetIndex(8, 2), 0x00, true),
            PeriodicFacetPair(FacetIndex(1, 3), FacetIndex(4, 1), 0x00, true),
            PeriodicFacetPair(FacetIndex(5, 3), FacetIndex(8, 1), 0x00, true),
        ]

        # Brute force path with no boundary info
        face_map = collect_periodic_facets(grid)
        @test issetequal(face_map, correct_map)

        # Brute force path with boundary info
        face_map = collect_periodic_facets(
            grid,
            union(
                getfacetset(grid, "left"),
                getfacetset(grid, "bottom"),
            ),
            union(
                getfacetset(grid, "right"),
                getfacetset(grid, "top"),
            )
        )
        @test issetequal(face_map, correct_map)

        # Brute force, keeping the mirror/image ordering
        face_map = collect_periodic_facets(
            grid,
            union(
                getfacetset(grid, "right"),
                getfacetset(grid, "top"),
            ),
            union(
                getfacetset(grid, "left"),
                getfacetset(grid, "bottom"),
            )
        )
        @test issetequal(face_map, map(x -> PeriodicFacetPair(x.image, x.mirror, x.rotation, x.mirrored), correct_map))

        # Known pairs with transformation
        face_map = collect_periodic_facets(grid, "left", "right", x -> x - Vec{2}((2.0, 0.0)))
        collect_periodic_facets!(face_map, grid, "bottom", "top", x -> x - Vec{2}((0.0, 2.0)))
        @test issetequal(face_map, correct_map)

        # More advanced transformation by rotation
        face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
        collect_periodic_facets!(face_map, grid, "right", "top", rotpio2)
        @test issetequal(
            face_map, [
                PeriodicFacetPair(FacetIndex(5, 3), FacetIndex(1, 1), 0x00, false),
                PeriodicFacetPair(FacetIndex(1, 3), FacetIndex(3, 1), 0x00, false),
                PeriodicFacetPair(FacetIndex(4, 1), FacetIndex(8, 2), 0x00, false),
                PeriodicFacetPair(FacetIndex(8, 1), FacetIndex(6, 2), 0x00, false),
            ]
        )

        # Rotate and translate
        face_map = collect_periodic_facets(grid, "bottom", "left", x -> rotpio2(x) - Vec{2}((0.0, 2.0)))
        @test issetequal(
            face_map, [
                PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(1, 3), 0x00, true),
                PeriodicFacetPair(FacetIndex(3, 1), FacetIndex(5, 3), 0x00, true),
            ]
        )
    end

    ####################################################################

    # 3D hex grids
    grid = generate_grid(Hexahedron, (1, 1, 1))
    face_map = collect_periodic_facets(grid)
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(1, 6), 0x00, true),
            PeriodicFacetPair(FacetIndex(1, 2), FacetIndex(1, 4), 0x03, true),
            PeriodicFacetPair(FacetIndex(1, 5), FacetIndex(1, 3), 0x00, true),
        ]
    )

    grid = generate_grid(Hexahedron, (2, 2, 2))
    face_map = collect_periodic_facets(grid, "left", "right", x -> x - Vec{3}((2.0, 0.0, 0.0)))
    collect_periodic_facets!(face_map, grid, "bottom", "top")
    collect_periodic_facets!(face_map, grid, "front", "back")
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 5), FacetIndex(2, 3), 0x00, true),
            PeriodicFacetPair(FacetIndex(3, 5), FacetIndex(4, 3), 0x00, true),
            PeriodicFacetPair(FacetIndex(5, 5), FacetIndex(6, 3), 0x00, true),
            PeriodicFacetPair(FacetIndex(7, 5), FacetIndex(8, 3), 0x00, true),
            PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(5, 6), 0x00, true),
            PeriodicFacetPair(FacetIndex(2, 1), FacetIndex(6, 6), 0x00, true),
            PeriodicFacetPair(FacetIndex(3, 1), FacetIndex(7, 6), 0x00, true),
            PeriodicFacetPair(FacetIndex(4, 1), FacetIndex(8, 6), 0x00, true),
            PeriodicFacetPair(FacetIndex(1, 2), FacetIndex(3, 4), 0x03, true),
            PeriodicFacetPair(FacetIndex(2, 2), FacetIndex(4, 4), 0x03, true),
            PeriodicFacetPair(FacetIndex(5, 2), FacetIndex(7, 4), 0x03, true),
            PeriodicFacetPair(FacetIndex(6, 2), FacetIndex(8, 4), 0x03, true),
        ]
    )

    # Rotation
    grid = generate_grid(Hexahedron, (2, 2, 2))
    face_map = collect_periodic_facets(grid, "left", "front", rotpio2)
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 5), FacetIndex(2, 2), 0x03, false),
            PeriodicFacetPair(FacetIndex(3, 5), FacetIndex(1, 2), 0x03, false),
            PeriodicFacetPair(FacetIndex(5, 5), FacetIndex(6, 2), 0x03, false),
            PeriodicFacetPair(FacetIndex(7, 5), FacetIndex(5, 2), 0x03, false),
        ]
    )

    # Rotation and translation
    grid = generate_grid(Hexahedron, (2, 2, 2))
    face_map = collect_periodic_facets(grid, "front", "left", x -> rotpio2(x) - Vec{3}((0.0, 2.0, 0.0)))
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 2), FacetIndex(1, 5), 0x00, true),
            PeriodicFacetPair(FacetIndex(2, 2), FacetIndex(3, 5), 0x00, true),
            PeriodicFacetPair(FacetIndex(5, 2), FacetIndex(5, 5), 0x00, true),
            PeriodicFacetPair(FacetIndex(6, 2), FacetIndex(7, 5), 0x00, true),
        ]
    )

    # Test with keyword tol
    grid = generate_grid(Hexahedron, (2, 2, 2))
    face_map = collect_periodic_facets(grid, "bottom", "top")
    face_map_TOL = collect_periodic_facets(grid, "bottom", "top"; tol = 1.0e-10)
    @test face_map == face_map_TOL
    collect_periodic_facets!(face_map, grid, "right", "left")
    collect_periodic_facets!(face_map_TOL, grid, "right", "left"; tol = 1.0e-10)
    @test face_map == face_map_TOL

    ####################################################################

    # 3D tetra grid
    grid = generate_grid(Tetrahedron, (1, 1, 1))
    face_map = collect_periodic_facets(grid)
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 4), FacetIndex(4, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(2, 2), FacetIndex(6, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(2, 1), FacetIndex(3, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(5, 1), FacetIndex(4, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(5, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(3, 1), FacetIndex(6, 3), 0x00, true)
        ]
    )

    grid = generate_grid(Tetrahedron, (2, 2, 2))
    face_map = collect_periodic_facets(grid, "left", "right", x -> x - Vec{3}((2.0, 0.0, 0.0)))
    collect_periodic_facets!(face_map, grid, "bottom", "top")
    collect_periodic_facets!(face_map, grid, "front", "back")
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 4), FacetIndex(10, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(2, 2), FacetIndex(12, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(13, 4), FacetIndex(22, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(14, 2), FacetIndex(24, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(25, 4), FacetIndex(34, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(26, 2), FacetIndex(36, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(37, 4), FacetIndex(46, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(38, 2), FacetIndex(48, 1), 0x00, true)
            PeriodicFacetPair(FacetIndex(2, 1), FacetIndex(15, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(5, 1), FacetIndex(16, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(8, 1), FacetIndex(21, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(11, 1), FacetIndex(22, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(26, 1), FacetIndex(39, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(29, 1), FacetIndex(40, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(32, 1), FacetIndex(45, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(35, 1), FacetIndex(46, 3), 0x02, true)
            PeriodicFacetPair(FacetIndex(1, 1), FacetIndex(29, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(3, 1), FacetIndex(30, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(7, 1), FacetIndex(35, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(9, 1), FacetIndex(36, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(13, 1), FacetIndex(41, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(15, 1), FacetIndex(42, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(19, 1), FacetIndex(47, 3), 0x00, true)
            PeriodicFacetPair(FacetIndex(21, 1), FacetIndex(48, 3), 0x00, true)
        ]
    )

    # Rotation
    grid = generate_grid(Tetrahedron, (1, 1, 1))
    face_map = collect_periodic_facets(grid, "left", "front", rotpio2)
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(1, 4), FacetIndex(2, 1), 0x02, false)
            PeriodicFacetPair(FacetIndex(2, 2), FacetIndex(5, 1), 0x00, false)
        ]
    )

    # Rotation and translation
    grid = generate_grid(Tetrahedron, (1, 1, 1))
    face_map = collect_periodic_facets(grid, "front", "left", x -> rotpio2(rotate(x, Vec{3}((1.0, 0.0, 0.0)), 3pi / 2)) - Vec{3}((0.0, 2.0, 0.0)))
    @test issetequal(
        face_map, [
            PeriodicFacetPair(FacetIndex(2, 1), FacetIndex(1, 4), 0x01, true)
            PeriodicFacetPair(FacetIndex(5, 1), FacetIndex(2, 2), 0x01, true)
        ]
    )
end # testset

@testset "periodic bc: dof mapping" begin
    grid = generate_grid(Quadrilateral, (2, 2))

    function get_dof_map(ch)
        m = Dict{Int, Any}()
        for (mdof, b, entries) in zip(ch.prescribed_dofs, ch.inhomogeneities, ch.dofcoefficients)
            if entries !== nothing
                @test b == 0
                if length(entries) == 1
                    idof, weight = first(entries)
                    @test weight == 1
                    m[mdof] = idof
                else
                    m[mdof] = entries
                end
            end
        end
        return m
    end
    function compare_by_dbc(dh, pdbc, dbc1, dbc2)
        ch = ConstraintHandler(dh)
        add!(ch, pdbc)
        close!(ch)
        ch1 = ConstraintHandler(dh)
        add!(ch1, dbc1)
        close!(ch1)
        ch2 = ConstraintHandler(dh)
        add!(ch2, dbc2)
        close!(ch2)
        dof_map = get_dof_map(ch)
        @test issetequal(keys(dof_map), ch1.prescribed_dofs)
        @test issetequal(values(dof_map), ch2.prescribed_dofs)
    end


    #             Distributed dofs
    #       Scalar                Vector
    #  8───────7───────9   15,16───13,14───17,18
    #  │       │       │     │       │       │
    #  │   3   │   4   │     │       │       │
    #  │       │       │     │       │       │
    #  4───────3───────6    7,8─────5,6────11,12
    #  │       │       │     │       │       │
    #  │   1   │   2   │     │       │       │
    #  │       │       │     │       │       │
    #  1───────2───────5    1,2─────3,4─────9,10

    # Scalar
    dh = DofHandler(grid)
    add!(dh, :s, Lagrange{RefQuadrilateral, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "right")
    collect_periodic_facets!(face_map, grid, "bottom", "top")
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 9,
        2 => 7,
        5 => 9,
        4 => 6,
        8 => 9,
    )

    # Rotation
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        8 => 5, # 8 -> 1 -> 5
        4 => 2,
        1 => 5,
    )

    # Rotation and translation
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "bottom", "left", x -> rotpio2(x) - Vec{2}((0.0, 2.0)))
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        # 1 => 1,
        2 => 4,
        5 => 8,
    )

    # Vector
    dh = DofHandler(grid)
    add!(dh, :v, Lagrange{RefQuadrilateral, 1}()^2)
    close!(dh)
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "right")
    collect_periodic_facets!(face_map, grid, "bottom", "top")
    pbc = PeriodicDirichlet(:v, face_map, [1, 2])
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 17, 2 => 18,
        3 => 13, 4 => 14,
        9 => 17, 10 => 18,
        7 => 11, 8 => 12,
        15 => 17, 16 => 18,
    )
    ## Just component #2
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:v, face_map, 2)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        2 => 18,
        4 => 14,
        10 => 18,
        8 => 12,
        16 => 18,
    )

    # Rotation without dof rotation
    face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:v, face_map, [1, 2])
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        15 => 9, # 15 -> 1 -> 9
        16 => 10, # 16 -> 2 -> 10
        7 => 3,
        8 => 4,
        1 => 9,
        2 => 10,
    )

    # Rotation with dof rotation
    face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:v, face_map, rotation_tensor(-π / 2), [1, 2])
    add!(ch, pbc)
    dof_map = get_dof_map(ch)
    correct_dof_map = Dict{Int, Any}(
        15 => [9 => 0, 10 => 1], # 15 -> 2 -> 10
        16 => [9 => -1, 10 => 0], # 16 -> -1 -> -9
        7 => [3 => 0, 4 => 1],
        8 => [3 => -1, 4 => 0],
        1 => [9 => 0, 10 => 1],
        2 => [9 => -1, 10 => 0],
    )
    @test length(dof_map) == length(correct_dof_map)
    for (k, v) in dof_map
        cmap = correct_dof_map[k]
        @test first.(v) == first.(cmap)
        @test last.(v) ≈ last.(cmap)
    end

    # Rotation and translation
    face_map = collect_periodic_facets(grid, "bottom", "left", x -> rotpio2(x) - Vec{2}((0.0, 2.0)))
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:v, face_map, [1, 2])
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        # 1 => 1,
        # 2 => 2,
        3 => 7,
        4 => 8,
        9 => 15,
        10 => 16,
    )

    # Quadratic interpolation
    # 17───19──16──24──22
    #  │       │       │
    # 20   21  18  25  23
    #  │       │       │
    #  4───7───3───14──11
    #  │       │       │
    #  8   9   6   15  13
    #  │       │       │
    #  1───5───2───12──10
    dh = DofHandler(grid)
    add!(dh, :s, Lagrange{RefQuadrilateral, 2}())
    close!(dh)
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "right")
    collect_periodic_facets!(face_map, grid, "bottom", "top")
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 22, # 1 -> 10/17 -> 22
        8 => 13,
        4 => 11,
        20 => 23,
        17 => 22,
        5 => 19,
        2 => 16,
        12 => 24,
        10 => 22,
    )

    # Rotation
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        17 => 10, # 17 -> 1 -> 10
        20 => 5,
        4 => 2,
        8 => 12,
        1 => 10,
    )

    # Rotation and translation
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "bottom", "left", x -> rotpio2(x) - Vec{2}((0.0, 2.0)))
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        # 1 => 1,
        5 => 8,
        2 => 4,
        12 => 20,
        10 => 17,
    )

    # Face rotation with dof rotation
    # 33,34──37,38──31,32──47,48──43,44
    #   │             │             │
    #   │             │             │
    # 39,40  41,42  35,36  49,50  45,46
    #   │             │             │
    #   │             │             │
    #  7,8───13,14───5,6───27,28──21,22
    #   │             │             │
    #   │             │             │
    # 15,16  17,18  11,12  29,30  25,26
    #   │             │             │
    #   │             │             │
    #  1,2────9,10───3,4───23,24──19,20
    dh = DofHandler(grid)
    add!(dh, :v, Lagrange{RefQuadrilateral, 2}()^2)
    close!(dh)
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "bottom", rotpio2)
    pbc = PeriodicDirichlet(:v, face_map, rotation_tensor(-π / 2), [1, 2])
    add!(ch, pbc)
    close!(ch)
    dof_map = get_dof_map(ch)
    correct_dof_map = Dict{Int, Any}(
        33 => [19 => 0, 20 => 1], # 33 -> 2 -> 20
        34 => [19 => -1, 20 => 0], # 34 -> -1 -> -19
        39 => [9 => 0, 10 => 1],
        40 => [9 => -1, 10 => 0],
        7 => [3 => 0, 4 => 1],
        8 => [3 => -1, 4 => 0],
        15 => [23 => 0, 24 => 1],
        16 => [23 => -1, 24 => 0],
        1 => [19 => 0, 20 => 1],
        2 => [19 => -1, 20 => 0],
    )
    @test length(dof_map) == length(correct_dof_map)
    for (k, v) in dof_map
        cmap = correct_dof_map[k]
        @test first.(v) == first.(cmap)
        @test last.(v) ≈ last.(cmap)
    end

    # 3D hex scalar/vector
    grid = generate_grid(Hexahedron, (1, 1, 1))
    face_map = collect_periodic_facets(grid)
    dh = DofHandler(grid)
    add!(dh, :s, Lagrange{RefHexahedron, 1}())
    add!(dh, :v, Lagrange{RefHexahedron, 1}()^2)
    close!(dh)

    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    pbc = PeriodicDirichlet(:v, face_map, [1, 2])
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 7, 2 => 7,
        3 => 7, 4 => 7,
        5 => 7, 6 => 7,
        8 => 7,
        9 => 21, 11 => 21,
        13 => 21, 15 => 21,
        17 => 21, 19 => 21,
        23 => 21,
        10 => 22, 12 => 22,
        14 => 22, 16 => 22,
        18 => 22, 20 => 22,
        24 => 22,
    )

    # Rotation
    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "left", "front", rotpio2)
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 2,
        4 => 2, # 4 -> 1 -> 2
        5 => 6,
        8 => 6, # 8 -> 5 -> 6
    )

    ch = ConstraintHandler(dh)
    face_map = collect_periodic_facets(grid, "front", "left", x -> rotpio2(x) - Vec{3}((0.0, 2.0, 0.0)))
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    @test get_dof_map(ch) == Dict{Int, Int}(
        # 1 => 1,
        # 5 => 5,
        2 => 4,
        6 => 8,
    )

    # Quadratic interpolation
    grid = generate_grid(Hexahedron, (5, 5, 5))
    dh = DofHandler(grid)
    add!(dh, :s, Lagrange{RefHexahedron, 2}())
    add!(dh, :v, Lagrange{RefHexahedron, 2}()^2)
    close!(dh)

    compare_by_dbc(
        dh,
        PeriodicDirichlet(:s, collect_periodic_facets(grid, "left", "right")),
        Dirichlet(:s, getfacetset(grid, "left"), (x, t) -> 0.0),
        Dirichlet(:s, getfacetset(grid, "right"), (x, t) -> 0.0),
    )

    compare_by_dbc(
        dh,
        PeriodicDirichlet(:v, collect_periodic_facets(grid, "left", "right"), [1, 2]),
        Dirichlet(:v, getfacetset(grid, "left"), (x, t) -> [0.0, 0.0], [1, 2]),
        Dirichlet(:v, getfacetset(grid, "right"), (x, t) -> [0.0, 0.0], [1, 2]),
    )

    compare_by_dbc(
        dh,
        PeriodicDirichlet(:v, collect_periodic_facets(grid, "left", "right"), [2]),
        Dirichlet(:v, getfacetset(grid, "left"), (x, t) -> 0.0, [2]),
        Dirichlet(:v, getfacetset(grid, "right"), (x, t) -> 0.0, [2]),
    )

    # 3D tetra scalar
    grid = generate_grid(Tetrahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :s, Lagrange{RefTetrahedron, 1}())
    close!(dh)
    face_map = collect_periodic_facets(grid)
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:s, face_map)
    add!(ch, pbc)
    close!(ch)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 7, 2 => 7, 3 => 7, 4 => 7, 5 => 7, 6 => 7, 8 => 7,
    )

    # 3D tetra vector
    grid = generate_grid(Tetrahedron, (2, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :v, Lagrange{RefTetrahedron, 1}()^2)
    close!(dh)
    face_map = collect_periodic_facets(grid, "left", "right")
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:v, face_map, [1, 2])
    add!(ch, pbc)
    close!(ch)
    @test get_dof_map(ch) == Dict{Int, Int}(
        1 => 17,
        2 => 18,
        9 => 23,
        10 => 24,
        7 => 21,
        8 => 22,
        5 => 19,
        6 => 20,
    )

    # 3D hex vector with dof rotation
    grid = generate_grid(Hexahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :v, Lagrange{RefHexahedron, 1}()^3)
    close!(dh)
    rot = rotation_tensor(Vec{3}((0.0, 1.0, 0.0)), π / 2)
    face_map = collect_periodic_facets(grid, "left", "bottom", x -> rot ⋅ x)
    ch = ConstraintHandler(dh)
    pbc = PeriodicDirichlet(:v, face_map, rot, [1, 2, 3])
    add!(ch, pbc)
    close!(ch)
    dof_map = get_dof_map(ch)
    correct_dof_map = Dict{Int, Any}(
        1 => [4 => 0, 5 => 0, 6 => 1],
        2 => [4 => 0, 5 => 1, 6 => 0],
        3 => [4 => -1, 5 => 0, 6 => 0],
        10 => [7 => 0, 8 => 0, 9 => 1],
        11 => [7 => 0, 8 => 1, 9 => 0],
        12 => [7 => -1, 8 => 0, 9 => 0],
        13 => [4 => 0, 5 => 0, 6 => 1],
        14 => [4 => 0, 5 => 1, 6 => 0],
        15 => [4 => -1, 5 => 0, 6 => 0],
        22 => [7 => 0, 8 => 0, 9 => 1],
        23 => [7 => 0, 8 => 1, 9 => 0],
        24 => [7 => -1, 8 => 0, 9 => 0],
    )
    @test length(dof_map) == length(correct_dof_map)
    for (k, v) in dof_map
        cmap = correct_dof_map[k]
        @test first.(v) == first.(cmap)
        @test last.(v) ≈ last.(cmap)
    end

    for (D, CT, IT) in (
            (2, Quadrilateral, Lagrange{RefQuadrilateral, 1}()),
            (2, Quadrilateral, Lagrange{RefQuadrilateral, 2}()),
            (2, Triangle, Lagrange{RefTriangle, 1}()),
            (2, Triangle, Lagrange{RefTriangle, 2}()),
            (3, Hexahedron, Lagrange{RefHexahedron, 1}()),
            (3, Hexahedron, Lagrange{RefHexahedron, 2}()),
            (3, Tetrahedron, Lagrange{RefTetrahedron, 1}()),
            (3, Tetrahedron, Lagrange{RefTetrahedron, 2}()),
        )
        grid = generate_grid(CT, ntuple(i -> 5, D))
        dh = DofHandler(grid)
        add!(dh, :s, IT)
        add!(dh, :v, IT^D)
        close!(dh)

        # Scalar
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:s, collect_periodic_facets(grid, "left", "right")),
            Dirichlet(:s, getfacetset(grid, "left"), (x, t) -> 0),
            Dirichlet(:s, getfacetset(grid, "right"), (x, t) -> 0),
        )
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:s, collect_periodic_facets(grid, "right", "left")),
            Dirichlet(:s, getfacetset(grid, "right"), (x, t) -> 0),
            Dirichlet(:s, getfacetset(grid, "left"), (x, t) -> 0),
        )
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:s, collect_periodic_facets(grid, "bottom", "top")),
            Dirichlet(:s, getfacetset(grid, "bottom"), (x, t) -> 0),
            Dirichlet(:s, getfacetset(grid, "top"), (x, t) -> 0),
        )
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:s, collect_periodic_facets(grid, "top", "bottom")),
            Dirichlet(:s, getfacetset(grid, "top"), (x, t) -> 0),
            Dirichlet(:s, getfacetset(grid, "bottom"), (x, t) -> 0),
        )
        if D == 3
            compare_by_dbc(
                dh,
                PeriodicDirichlet(:s, collect_periodic_facets(grid, "front", "back")),
                Dirichlet(:s, getfacetset(grid, "front"), (x, t) -> 0),
                Dirichlet(:s, getfacetset(grid, "back"), (x, t) -> 0),
            )
            compare_by_dbc(
                dh,
                PeriodicDirichlet(:s, collect_periodic_facets(grid, "back", "front")),
                Dirichlet(:s, getfacetset(grid, "back"), (x, t) -> 0),
                Dirichlet(:s, getfacetset(grid, "front"), (x, t) -> 0),
            )
        end

        # Vector
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:v, collect_periodic_facets(grid, "left", "right"), collect(1:D)),
            Dirichlet(:v, getfacetset(grid, "left"), (x, t) -> fill(0.0, D), collect(1:D)),
            Dirichlet(:v, getfacetset(grid, "right"), (x, t) -> fill(0.0, D), collect(1:D)),
        )
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:v, collect_periodic_facets(grid, "right", "left"), [D - 1]),
            Dirichlet(:v, getfacetset(grid, "right"), (x, t) -> 0, [D - 1]),
            Dirichlet(:v, getfacetset(grid, "left"), (x, t) -> 0, [D - 1]),
        )
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:v, collect_periodic_facets(grid, "bottom", "top"), [1, 2]),
            Dirichlet(:v, getfacetset(grid, "bottom"), (x, t) -> [0.0, 0.0], [1, 2]),
            Dirichlet(:v, getfacetset(grid, "top"), (x, t) -> [0.0, 0.0], [1, 2]),
        )
        compare_by_dbc(
            dh,
            PeriodicDirichlet(:v, collect_periodic_facets(grid, "top", "bottom"), [D]),
            Dirichlet(:v, getfacetset(grid, "top"), (x, t) -> 0, [D]),
            Dirichlet(:v, getfacetset(grid, "bottom"), (x, t) -> 0, [D]),
        )
        if D == 3
            compare_by_dbc(
                dh,
                PeriodicDirichlet(:v, collect_periodic_facets(grid, "front", "back"), 1:D),
                Dirichlet(:v, getfacetset(grid, "front"), (x, t) -> fill(0.0, D), 1:D),
                Dirichlet(:v, getfacetset(grid, "back"), (x, t) -> fill(0.0, D), 1:D),
            )
            compare_by_dbc(
                dh,
                PeriodicDirichlet(:v, collect_periodic_facets(grid, "back", "front"), D),
                Dirichlet(:v, getfacetset(grid, "back"), (x, t) -> 0, D),
                Dirichlet(:v, getfacetset(grid, "front"), (x, t) -> 0, D),
            )
        end
    end

end # testset

@testset "periodic bc: legacy facet pairs" begin
    # The legacy constructor, which takes facetset name pairs, also locks the corners with
    # a Dirichlet constraint. Check that this gives the same constraints as the
    # `collect_periodic_facets` constructor with a Dirichlet on the corners added after.
    function get_constraints(ch)
        return Dict(
            d => (ch.inhomogeneities[i], ch.dofcoefficients[i] === nothing ? nothing : sort(ch.dofcoefficients[i]))
                for (i, d) in pairs(ch.prescribed_dofs)
        )
    end
    function compare_with_legacy(grid, ip, facet_pairs; f = nothing, components = nothing)
        dh = DofHandler(grid)
        add!(dh, :u, ip)
        close!(dh)
        # Legacy
        ch_legacy = ConstraintHandler(dh)
        pdbc = PeriodicDirichlet(:u, facet_pairs, f, components)
        @test_deprecated r"legacy code for PeriodicDirichlet" add!(ch_legacy, pdbc)
        close!(ch_legacy)
        # Explicit corners
        facet_map = collect_periodic_facets(grid, facet_pairs[1]...)
        for facet_pair in facet_pairs[2:end]
            collect_periodic_facets!(facet_map, grid, facet_pair...)
        end
        corners = Set(i for (i, n) in pairs(getnodes(grid)) if all(x -> abs(x) ≈ 1, get_node_coordinate(n)))
        @test length(corners) == 2^Ferrite.getspatialdim(grid)
        n = components === nothing ? 1 : length(components)
        g = f === nothing ? (x, t) -> (n == 1 ? 0.0 : zeros(n)) : f
        ch = ConstraintHandler(dh)
        add!(ch, PeriodicDirichlet(:u, facet_map, f, components))
        add!(ch, Dirichlet(:u, corners, g, components))
        close!(ch)
        @test get_constraints(ch_legacy) == get_constraints(ch)
        return
    end

    # 2D, scalar
    grid = generate_grid(Quadrilateral, (3, 3))
    ip = Lagrange{RefQuadrilateral, 1}()
    compare_with_legacy(grid, ip, ["left" => "right", "bottom" => "top"])
    # 2D, vector, all and some components
    compare_with_legacy(grid, ip^2, ["left" => "right", "bottom" => "top"]; components = [1, 2])
    compare_with_legacy(grid, ip^2, ["left" => "right", "bottom" => "top"]; components = [2])
    # 2D, inhomogeneous
    compare_with_legacy(grid, ip, ["left" => "right", "bottom" => "top"]; f = (x, t) -> x[1] + 2x[2])
    # 3D
    grid = generate_grid(Hexahedron, (2, 2, 2))
    compare_with_legacy(grid, Lagrange{RefHexahedron, 1}(), ["left" => "right", "bottom" => "top", "front" => "back"])
end # testset

@testset "Affine constraints with master dofs that are prescribed" begin
    grid = generate_grid(Quadrilateral, (2, 2))
    dh = DofHandler(grid); add!(dh, :u, Lagrange{RefQuadrilateral, 1}()); close!(dh)

    #  8───7───9
    #  │   │   │
    #  4───3───6
    #  │   │   │
    #  1───2───5

    ke = [
        1.0   -0.25  -0.5   -0.25
        -0.25   1.0   -0.25  -0.5
        -0.5   -0.25   1.0   -0.25
        -0.25  -0.5   -0.25   1.0
    ]
    fe = rand(4)

    @testset "affine constraints before/after Dirichlet" begin
        # Construct two ConstraintHandler's which should result in the same end result.

        ## Ordering of constraints for first ConstraintHandler:
        ##  1. DBC left: u1 = u4 = u8 = 0
        ##  2. DBC right: u5 = u6 = u9 = 1
        ##  3. Periodic bottom/top: u1 = u8, u2 = u7, u5 = u9
        ## meaning that u1 = 0 and u5 = 1 are overwritten by 3 and we end up with
        ##  u1 = u8 = 0
        ##  u2 = u7
        ##  u4 = 0
        ##  u5 = u9 = 1
        ##  u6 = 1
        ##  u8 = 0
        ##  u9 = 1
        ## where the inhomogeneity of u1 and u5 have to be resolved at runtime.
        ch1 = ConstraintHandler(dh)
        add!(ch1, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0))
        add!(ch1, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> 1))
        add!(ch1, PeriodicDirichlet(:u, collect_periodic_facets(grid, "bottom", "top")))
        close!(ch1)
        update!(ch1, 0)

        ## Ordering of constraints for second ConstraintHandler:
        ##  1. Periodic bottom/top: u1 = u8, u2 = u7, u5 = u9
        ##  2. DBC left: u1 = u4 = u8 = 0
        ##  3. DBC right: u5 = u6 = u9 = 1
        ## meaning that u1 = u8 and u5 = u9 are overwritten by 2 and 3 and we end up with
        ##  u1 = 0
        ##  u2 = u7
        ##  u4 = 0
        ##  u5 = 1
        ##  u6 = 1
        ##  u8 = 0
        ##  u9 = 1
        ch2 = ConstraintHandler(dh)
        add!(ch2, PeriodicDirichlet(:u, collect_periodic_facets(grid, "bottom", "top")))
        add!(ch2, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0))
        add!(ch2, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> 1))
        close!(ch2)
        update!(ch2, 0)

        K1 = allocate_matrix(dh, ch1)
        f1 = zeros(ndofs(dh))
        a1 = start_assemble(K1, f1)
        K2 = allocate_matrix(dh, ch2)
        f2 = zeros(ndofs(dh))
        a2 = start_assemble(K2, f2)

        for cell in CellIterator(dh)
            assemble!(a1, celldofs(cell), ke, fe)
            assemble!(a2, celldofs(cell), ke, fe)
        end

        # Equivalent assembly
        @test K1 == K2
        @test f1 == f2

        # Equivalence after apply!
        apply!(K1, f1, ch1)
        apply!(K2, f2, ch2)
        @test K1 == K2
        @test f1 == f2
        @test apply!(K1 \ f1, ch1) ≈ apply!(K2 \ f2, ch2)
    end # subtestset

    @testset "time dependence" begin
        ## Pure Dirichlet
        ch1 = ConstraintHandler(dh)
        add!(ch1, Dirichlet(:u, getfacetset(grid, "top"), (x, t) -> 3.0t + 2.0))
        add!(ch1, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> 1.5t + 1.0))
        add!(ch1, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 1.0t))
        add!(ch1, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> 2.0t))
        close!(ch1)
        ## Dirichlet with corresponding AffineConstraint on dof 2 and 7
        ch2 = ConstraintHandler(dh)
        add!(ch2, AffineConstraint(7, [8 => 1.0, 9 => 1.0], 2.0))
        add!(ch2, AffineConstraint(2, [1 => 0.5, 5 => 0.5], 1.0))
        add!(ch2, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 1.0t))
        add!(ch2, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> 2.0t))
        close!(ch2)

        K1 = allocate_matrix(dh, ch1)
        f1 = zeros(ndofs(dh))
        K2 = allocate_matrix(dh, ch2)
        f2 = zeros(ndofs(dh))

        for t in (1.0, 2.0)
            update!(ch1, t)
            update!(ch2, t)
            a1 = start_assemble(K1, f1)
            a2 = start_assemble(K2, f2)
            for cell in CellIterator(dh)
                assemble!(a1, celldofs(cell), ke, fe)
                assemble!(a2, celldofs(cell), ke, fe)
            end
            @test K1 == K2
            @test f1 == f2
            apply!(K1, f1, ch1)
            apply!(K2, f2, ch2)
            @test K1 == K2
            @test f1 == f2
            @test K1 \ f1 ≈ K2 \ f2
        end

    end # subtestset


    # Below we test if the untangling in close! can untangle the following system:
    #
    # u1 = u2 + u5
    # u2 = u3 + 4*u10 + 4.0
    # u9 = 3*u2 - 2.0
    #
    # A * u_c = C * u_f + g
    # | 1  -1  ⋅ | |u1|   |1  ⋅||u5|   | 1.0|
    # | ⋅   1  ⋅ | |u2| = |⋅  1||u3| + | 4.0|
    # | ⋅  -3  1 | |u9|   |⋅  ⋅|        |-2.0|
    #
    # Solving this system we get
    # |u1|   |1  1||u5|   | 5.0|
    # |u2| = |0  1||u3| + | 4.0|
    # |u9|   |0  3|       |10.0|

    @testset "untangle constraints" begin
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [2 => 1.0, 5 => 1.0], 1.0))
        add!(ch, AffineConstraint(2, [3 => 1.0], 4.0))
        add!(ch, AffineConstraint(9, [2 => 3.0], -2.0))
        close!(ch)

        correct_dc = [
            [Pair(3, 1.0), Pair(5, 1.0)],
            [Pair(3, 1.0)],
            [Pair(3, 3.0)],
        ]
        correct_inhomogeneities = [5.0, 4.0, 10.0]

        @test ch.dofcoefficients == correct_dc
        @test ch.inhomogeneities ≈ correct_inhomogeneities

        # Chain through a Dirichlet dof: the Dirichlet master is kept and its (time
        # dependent) value enters the inhomogeneity in update!
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 2.0 * t))
        ldof = first(ch.prescribed_dofs)
        @test ldof ∉ (6, 7, 9)
        add!(ch, AffineConstraint(9, [6 => 1.0, ldof => 1.0], 0.0))
        add!(ch, AffineConstraint(6, [7 => 2.0, ldof => 1.0], 1.0))
        close!(ch)
        update!(ch, 1.0)
        i9, i6 = ch.dofmapping[9], ch.dofmapping[6]
        @test ch.dofcoefficients[i9] == [ldof => 2.0, 7 => 2.0]
        @test ch.dofcoefficients[i6] == [7 => 2.0, ldof => 1.0] # not tangled: untouched
        @test ch.inhomogeneities[i9] ≈ 1.0 + 2 * 2.0
        @test ch.inhomogeneities[i6] ≈ 1.0 + 2.0
    end # subtestset

    @testset "untangle edge cases" begin
        # A constraint that simplifies to a constant must still be substituted:
        # u1 = u2, u2 = u3 - 2 u4, u3 = u7 + 10, u4 = 0.5 u7 + 2  =>  u2 = 6, u1 = 6
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [2 => 1.0], 0.0))
        add!(ch, AffineConstraint(2, [3 => 1.0, 4 => -2.0], 0.0))
        add!(ch, AffineConstraint(3, [7 => 1.0], 10.0))
        add!(ch, AffineConstraint(4, [7 => 0.5], 2.0))
        close!(ch)
        @test ch.dofcoefficients[1:2] == [[], []]
        @test ch.inhomogeneities[1:2] ≈ [6.0, 6.0]

        # Coefficient vectors shared between constraints (or with the user) are not modified
        entries = [3 => 1.0]
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, entries, 0.0))
        add!(ch, AffineConstraint(2, entries, 0.0))
        add!(ch, AffineConstraint(3, [4 => 1.0], 5.0))
        close!(ch)
        @test entries == [3 => 1.0]
        @test ch.dofcoefficients[1:2] == [[4 => 1.0], [4 => 1.0]]
        @test ch.inhomogeneities[1:2] ≈ [5.0, 5.0]

        # Duplicate masters are summed, zero coefficients are dropped
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [2 => 1.0, 5 => 1.0, 2 => 3.0], 0.0))
        add!(ch, AffineConstraint(2, [5 => -0.25, 6 => 1.0], 0.0))
        close!(ch)
        @test ch.dofcoefficients[1] == [6 => 4.0]

        # Solvable self loop: u1 = 0.5 u1 + u2 + 1  =>  u1 = 2 u2 + 2
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [1 => 0.5, 2 => 1.0], 1.0))
        close!(ch)
        @test ch.dofcoefficients[1] == [2 => 2.0]
        @test ch.inhomogeneities[1] ≈ 2.0

        # Non-Int index type
        ch = ConstraintHandler(Float64, Int32, dh)
        add!(ch, AffineConstraint(Int32(1), [Int32(2) => 1.0], 1.0))
        add!(ch, AffineConstraint(Int32(2), [Int32(3) => 2.0], 1.0))
        close!(ch)
        @test ch.dofcoefficients[1] == [Int32(3) => 2.0]
        @test ch.dofcoefficients[1] isa Vector{Pair{Int32, Float64}}
        @test ch.inhomogeneities[1] ≈ 2.0
    end # subtestset

    # Cyclic constraints are solvable when they are not redundant:
    # u1 = 2 u2 + 1, u2 = u1 + u7 + 1  =>  u1 = -2 u7 - 3, u2 = -u7 - 2
    @testset "untangle cyclic constraints" begin
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [2 => 2.0], 1.0))
        add!(ch, AffineConstraint(2, [1 => 1.0, 7 => 1.0], 1.0))
        close!(ch)
        @test ch.dofcoefficients == [[7 => -2.0], [7 => -1.0]]
        @test ch.inhomogeneities ≈ [-3.0, -2.0]

        # Large sparse cycles, with and without an external master. Each ring has
        # u_i = 0.5 u_{i+1} + b, so all slaves equal 2b. Also check the promoted
        # sparse factorization for Float32 and preservation of the stored types.
        n = 128
        ring_dh = DofHandler(generate_grid(Line, (n,)))
        add!(ring_dh, :u, Lagrange{RefLine, 1}())
        close!(ring_dh)
        for T in (Float32, Float64), with_master in (false, true)
            ring_ch = ConstraintHandler(T, Int32, ring_dh)
            for i in 1:n
                entries = [Int32(mod1(i + 1, n)) => T(0.5)]
                with_master && push!(entries, Int32(n + 1) => one(T))
                add!(ring_ch, AffineConstraint(Int32(i), entries, one(T)))
            end
            close!(ring_ch)
            @test ring_ch.inhomogeneities ≈ fill(T(2), n)
            expected = with_master ? [Int32(n + 1) => T(2)] : Pair{Int32, T}[]
            @test all(c -> first.(c) == first.(expected), ring_ch.dofcoefficients)
            @test all(c -> last.(c) ≈ last.(expected), ring_ch.dofcoefficients)
            @test all(c -> c isa Vector{Pair{Int32, T}}, ring_ch.dofcoefficients)
        end

        # Singular large cycles must report the same error as small cycles.
        ring_ch = ConstraintHandler(ring_dh)
        for i in 1:n
            add!(ring_ch, AffineConstraint(i, [mod1(i + 1, n) => 1.0], 0.0))
        end
        @test_throws ArgumentError close!(ring_ch)
    end # subtestset

    @testset "ill defined constraints error on close!" begin
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [1 => 1.0], 0.0))
        @test_throws ArgumentError close!(ch)

        # redundant cycle: u1 = 2 u2, u2 = u1 / 2
        ch = ConstraintHandler(dh)
        add!(ch, AffineConstraint(1, [2 => 2.0], 0.0))
        add!(ch, AffineConstraint(2, [1 => 0.5], 0.0))
        @test_throws ArgumentError close!(ch)
    end # subtestset

end # testset

@testset "condense_rhs! with prescribed master dofs" begin
    function test_condense_rhs(ch)
        f = rand(ndofs(ch.dh))
        fc = condense_rhs!(copy(f), ch)
        C, _ = Ferrite.create_constraint_matrix(ch)
        @test fc[ch.free_dofs] ≈ C' * f
        @test all(iszero, fc[ch.prescribed_dofs])
        # (C' * f) ⋅ v == f ⋅ (C * v), where C * v is given by `apply_zero!`
        v = rand(ndofs(ch.dh))
        v[ch.prescribed_dofs] .= 0
        @test fc ⋅ v ≈ f ⋅ apply_zero!(copy(v), ch)
        return
    end

    # Hanging nodes with masters on the Dirichlet boundary, #1436
    forest = ForestBWG(generate_grid(Quadrilateral, (4, 4)), 5)
    refine!(forest, [1, 2, 5])
    balanceforest!(forest)
    grid = creategrid(forest)
    dh = close!(add!(DofHandler(grid), :u, Lagrange{RefQuadrilateral, 1}()))
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), Returns(0.0)))
    add!(ch, ConformityConstraint(:u))
    close!(ch)
    # Make sure that some master dof is prescribed
    @test any(c -> c !== nothing && any(((d, _),) -> haskey(ch.dofmapping, d), c), ch.dofcoefficients)
    test_condense_rhs(ch)

    # Chain of affine constraints ending in a Dirichlet dof, added in different orders
    dh = close!(add!(DofHandler(generate_grid(Line, (9,))), :u, Lagrange{RefLine, 1}()))
    acs = [
        AffineConstraint(2, [5 => 0.5], 0.0),
        AffineConstraint(5, [7 => 2.0, 1 => 1.0], 0.0),
        AffineConstraint(7, [9 => 3.0], 0.0),
    ]
    for order in ([1, 2, 3], [3, 2, 1])
        ch = ConstraintHandler(dh)
        foreach(ac -> add!(ch, ac), acs[order])
        add!(ch, Dirichlet(:u, getfacetset(dh.grid, "left"), Returns(0.0)))
        close!(ch)
        test_condense_rhs(ch)
    end

    # Only homogeneous affine constraints are supported
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint(2, [5 => 0.5], 1.0))
    close!(ch)
    @test_throws ErrorException condense_rhs!(rand(ndofs(dh)), ch)
end

@testset "AffineConstraint without constrained dof" begin
    grid = generate_grid(Line, (8,))
    dh = DofHandler(grid); add!(dh, :u, Lagrange{RefLine, 1}()); close!(dh)

    # Same as an AffineConstraint when the eliminated dof is preferred
    ch1 = ConstraintHandler(dh)
    add!(ch1, AffineConstraint(1, [2 => 2.0, 3 => 1.0], 1.0)); close!(ch1)
    ch2 = ConstraintHandler(dh)
    add!(ch2, AffineConstraint([1 => 1.0, 2 => -2.0, 3 => -1.0], 1.0; prefer = 1)); close!(ch2)
    @test ch1.prescribed_dofs == ch2.prescribed_dofs
    @test ch1.dofcoefficients == ch2.dofcoefficients
    @test ch1.inhomogeneities == ch2.inhomogeneities

    # Already constrained dofs are skipped, also when preferred
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), x -> 2.0))
    add!(ch, AffineConstraint([1 => 1.0, 2 => 1.0, 3 => 1.0], 6.0; prefer = 1))
    close!(ch)
    @test 1 in ch.prescribed_dofs && length(ch.prescribed_dofs) == 2
    u = zeros(ndofs(dh)); u[2] = 1.5; apply!(u, ch)
    @test u[1] ≈ 2 && u[1] + u[2] + u[3] ≈ 6

    # Short rows first: u1 = 0 is eliminated before u1 + u2 = 0
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint([1 => 1.0, 2 => 1.0], 1.0))
    add!(ch, AffineConstraint([1 => 2.0], 1.0))
    close!(ch)
    @test ch.prescribed_dofs == [1, 2]
    u = zeros(ndofs(dh)); apply!(u, ch)
    @test u[1:2] ≈ [0.5, 0.5]

    # Cyclic pivots are untangled: u1 + u2 = 1, u1 - u2 = 0
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint([1 => 1.0, 2 => 1.0], 1.0))
    add!(ch, AffineConstraint([1 => 1.0, 2 => -1.0], 0.0))
    close!(ch)
    u = zeros(ndofs(dh)); apply!(u, ch)
    @test u[1:2] ≈ [0.5, 0.5]

    # Duplicates merged, zeros dropped, threshold pivoting
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint([4 => 1.0, 5 => 1.0e-3, 4 => 1.0, 6 => 0.0], 2.0))
    @test ch.unpivoted_constraints[1].entries == [4 => 2.0, 5 => 1.0e-3]
    close!(ch)
    @test ch.prescribed_dofs == [4]

    # Redundant / inconsistent / no free dof
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint([1 => 1.0, 1 => -1.0], 0.0)); close!(ch)
    @test isempty(ch.prescribed_dofs)
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint([1 => 1.0, 1 => -1.0], 1.0))
    @test_throws ArgumentError close!(ch)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), x -> 0.0))
    add!(ch, AffineConstraint(2, [3 => 1.0], 0.0))
    add!(ch, AffineConstraint([1 => 1.0, 2 => 1.0], 1.0))
    @test_throws ArgumentError close!(ch)

    # Argument checks
    @test_throws ArgumentError AffineConstraint([1 => 1.0, 2 => 1.0], 1.0; prefer = 3)
    @test_throws ArgumentError AffineConstraint{Float64, Int}(1, [2 => 1.0], 1.0, 2)
    @test_throws ArgumentError add!(ConstraintHandler(dh), AffineConstraint([ndofs(dh) + 1 => 1.0], 1.0))
    @test_throws ArgumentError add!(ConstraintHandler(dh), AffineConstraint([0 => 1.0], 1.0))
    # A preferred dof with a small coefficient is not used
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint([1 => 1.0, 2 => 0.05], 1.0; prefer = 2))
    close!(ch)
    @test ch.prescribed_dofs == [1]
end

@testset "AffineConstraint without constrained dof: zero mean on periodic Poisson" begin
    grid = generate_grid(Quadrilateral, (8, 8))
    ip = Lagrange{RefQuadrilateral, 1}()
    dh = DofHandler(grid); add!(dh, :u, ip); close!(dh)
    cv = CellValues(QuadratureRule{RefQuadrilateral}(2), ip)
    function doassemble(K)
        f = zeros(ndofs(dh)); w = zeros(ndofs(dh))
        assembler = start_assemble(K, f)
        ke = zeros(4, 4); fe = zeros(4)
        for cell in CellIterator(dh)
            reinit!(cv, cell)
            fill!(ke, 0); fill!(fe, 0)
            for qp in 1:getnquadpoints(cv)
                dΩ = getdetJdV(cv, qp)
                x = spatial_coordinate(cv, qp, getcoordinates(cell))
                for i in 1:4
                    δu = shape_value(cv, qp, i)
                    fe[i] += sinpi(x[1]) * cospi(x[2]) * δu * dΩ
                    w[celldofs(cell)[i]] += δu * dΩ
                    for j in 1:4
                        ke[i, j] += shape_gradient(cv, qp, i) ⋅ shape_gradient(cv, qp, j) * dΩ
                    end
                end
            end
            assemble!(assembler, celldofs(cell), ke, fe)
        end
        return K, f, w
    end
    _, _, w = doassemble(allocate_matrix(dh))
    ch = ConstraintHandler(dh)
    add!(ch, PeriodicDirichlet(:u, collect_periodic_facets(grid)))
    # ∫ u dΩ = 0, i.e. w ⋅ u = 0 with w_i = ∫ N_i dΩ
    add!(ch, AffineConstraint([i => w[i] for i in 1:ndofs(dh)], 0.0))
    close!(ch)
    K, f, _ = doassemble(allocate_matrix(dh, ch))
    K0 = copy(K); f0 = copy(f)
    apply!(K, f, ch)
    u = K \ f
    apply!(u, ch)
    @test abs(w ⋅ u) < 1.0e-12
    # Periodic constraints are untouched (single master each) and only one dense row added
    lens = sort(length.(ch.dofcoefficients))
    @test lens[end] == length(ch.free_dofs) && all(==(1), lens[1:(end - 1)])
    # The eliminated dof is not periodic
    @test count(!isnothing, ch.dofcoefficients) == length(ch.prescribed_dofs)
    # Weak form holds for constraint-satisfying test functions: C' (K u - f) = 0
    C, _ = Ferrite.create_constraint_matrix(ch)
    @test norm(C' * (K0 * u - f0)) < 1.0e-10
    @test norm(u) > 0.01
end

@testset "local application of bc" begin
    grid = generate_grid(Quadrilateral, (5, 5))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefQuadrilateral, 1}())
    close!(dh)
    # Dirichlet BC
    ch_dbc = ConstraintHandler(dh)
    add!(ch_dbc, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0))
    add!(ch_dbc, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> 1))
    close!(ch_dbc)
    update!(ch_dbc, 0)
    # Dirichlet BC as affine constraints
    ch_ac = ConstraintHandler(dh)
    for (dof, value) in zip(ch_dbc.prescribed_dofs, ch_dbc.inhomogeneities)
        add!(ch_ac, AffineConstraint(dof, Pair{Int, Float64}[], value))
    end
    close!(ch_ac)
    update!(ch_ac, 0)
    # Periodic constraints (non-local couplings) #
    ch_p = ConstraintHandler(dh)
    # TODO: Order matters, but probably shouldn't, see Ferrite-FEM/Ferrite.jl#530
    face_map = collect_periodic_facets(grid, getfacetset(grid, "bottom"), getfacetset(grid, "top"))
    add!(ch_p, PeriodicDirichlet(:u, face_map))
    add!(ch_p, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0))
    add!(ch_p, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> 1))
    close!(ch_p)
    update!(ch_p, 0)

    function element!(ke, fe, cv, k, b)
        fill!(ke, 0)
        fill!(fe, 0)
        for qp in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, qp)
            for i in 1:getnbasefunctions(cv)
                ϕi = shape_value(cv, qp, i)
                fe[i] += (ϕi * b) * dΩ
                for j in 1:getnbasefunctions(cv)
                    ∇ϕi = shape_gradient(cv, qp, i)
                    ∇ϕj = shape_gradient(cv, qp, j)
                    ke[i, j] += (∇ϕi ⋅ (k * ∇ϕj)) * dΩ
                end
            end
        end
    end

    for azero in (nothing, false, true)

        S = allocate_matrix(dh)
        f = zeros(ndofs(dh))

        K_dbc_standard = copy(S)
        f_dbc_standard = copy(f)
        assembler_dbc_standard = start_assemble(K_dbc_standard, f_dbc_standard)
        K_dbc_ch = copy(S)
        f_dbc_ch = copy(f)
        assembler_dbc_ch = start_assemble(K_dbc_ch, f_dbc_ch)
        K_dbc_local = copy(S)
        f_dbc_local = copy(f)
        assembler_dbc_local = start_assemble(K_dbc_local, f_dbc_local)

        S = allocate_matrix(dh, ch_ac)

        K_ac_standard = copy(S)
        f_ac_standard = copy(f)
        assembler_ac_standard = start_assemble(K_ac_standard, f_ac_standard)
        K_ac_ch = copy(S)
        f_ac_ch = copy(f)
        assembler_ac_ch = start_assemble(K_ac_ch, f_ac_ch)
        K_ac_local = copy(S)
        f_ac_local = copy(f)
        assembler_ac_local = start_assemble(K_ac_local, f_ac_local)

        S = allocate_matrix(dh, ch_p)

        K_p_standard = copy(S)
        f_p_standard = copy(f)
        assembler_p_standard = start_assemble(K_p_standard, f_p_standard)
        K_p_ch = copy(S)
        f_p_ch = copy(f)
        assembler_p_ch = start_assemble(K_p_ch, f_p_ch)
        # K_p_local = copy(S)
        # f_p_local = copy(f)
        # assembler_p_local = start_assemble(K_p_local, f_p_local)

        ke = zeros(ndofs_per_cell(dh), ndofs_per_cell(dh))
        fe = zeros(ndofs_per_cell(dh))
        cv = CellValues(QuadratureRule{RefQuadrilateral}(2), Lagrange{RefQuadrilateral, 1}())

        for cell in CellIterator(dh)
            reinit!(cv, cell)
            global_dofs = celldofs(cell)
            element!(ke, fe, cv, cellid(cell), 1 / cellid(cell))
            # Standard application
            assemble!(assembler_dbc_standard, global_dofs, ke, fe)
            assemble!(assembler_ac_standard, global_dofs, ke, fe)
            assemble!(assembler_p_standard, global_dofs, ke, fe)
            # Assemble with ConstraintHandler
            let apply_f! = azero === nothing ? apply_assemble! :
                    (args...) -> apply_assemble!(args...; apply_zero = azero)
                let ke = copy(ke), fe = copy(fe)
                    apply_f!(assembler_dbc_ch, ch_dbc, global_dofs, ke, fe)
                end
                let ke = copy(ke), fe = copy(fe)
                    apply_f!(assembler_ac_ch, ch_ac, global_dofs, ke, fe)
                end
                let ke = copy(ke), fe = copy(fe)
                    apply_f!(assembler_p_ch, ch_p, global_dofs, ke, fe)
                end
            end
            # Assemble after apply_local!
            let apply_f! = azero === nothing ? apply_local! :
                    (args...) -> apply_local!(args...; apply_zero = azero)
                let ke = copy(ke), fe = copy(fe)
                    apply_f!(ke, fe, global_dofs, ch_dbc)
                    assemble!(assembler_dbc_local, global_dofs, ke, fe)
                end
                let ke = copy(ke), fe = copy(fe)
                    apply_f!(ke, fe, global_dofs, ch_ac)
                    assemble!(assembler_ac_local, global_dofs, ke, fe)
                end
                let ke = copy(ke), fe = copy(fe)
                    if cellid(cell) in first.(getfacetset(grid, "bottom"))
                        # Throws for all cells on the image boundary
                        @test_throws ErrorException apply_f!(ke, fe, global_dofs, ch_p)
                    else
                        # Should not throw otherwise
                        apply_f!(ke, fe, global_dofs, ch_p)
                    end
                    # assemble!(assembler_p_local, ch_p, global_dofs, ke, fe)
                end
            end
        end

        # apply! for the standard ones
        let apply_f! = azero === true ? apply_zero! : apply!
            apply_f!(K_dbc_standard, f_dbc_standard, ch_dbc)
            apply_f!(K_ac_standard, f_ac_standard, ch_ac)
            apply_f!(K_p_standard, f_p_standard, ch_p)
        end

        fdofs = free_dofs(ch_dbc)
        fdofs′ = free_dofs(ch_ac)
        @test fdofs == fdofs′

        # Everything should be identical now for free entries
        @test K_dbc_standard[fdofs, fdofs] ≈ K_dbc_ch[fdofs, fdofs] ≈ K_dbc_local[fdofs, fdofs] ≈
            K_ac_standard[fdofs, fdofs] ≈ K_ac_ch[fdofs, fdofs] ≈ K_ac_local[fdofs, fdofs]
        @test f_dbc_standard[fdofs] ≈ f_dbc_ch[fdofs] ≈ f_dbc_local[fdofs] ≈
            f_ac_standard[fdofs] ≈ f_ac_ch[fdofs] ≈ f_ac_local[fdofs]
        fdofs_p = free_dofs(ch_p)
        @test K_p_standard[fdofs_p, fdofs_p] ≈ K_p_ch[fdofs_p, fdofs_p]
        @test f_p_standard[fdofs_p] ≈ f_p_ch[fdofs_p]

        # For prescribed dofs the matrices will be diagonal, but different
        pdofs = ch_dbc.prescribed_dofs
        @test isdiag(K_dbc_standard[pdofs, pdofs])
        @test isdiag(K_dbc_ch[pdofs, pdofs])
        @test isdiag(K_dbc_local[pdofs, pdofs])
        @test isdiag(K_ac_standard[pdofs, pdofs])
        @test isdiag(K_ac_ch[pdofs, pdofs])
        @test isdiag(K_ac_local[pdofs, pdofs])
        pdofs_p = ch_p.prescribed_dofs
        @test isdiag(K_p_standard[pdofs_p, pdofs_p])
        @test isdiag(K_p_ch[pdofs_p, pdofs_p])

        # No coupling between constraints (no post-solve apply! needed) so this should
        # compute the inhomogeneities correctly
        scale = azero === true ? 0 : 1
        @test f_dbc_standard[pdofs] ./ diag(K_dbc_standard[pdofs, pdofs]) ≈ scale * ch_dbc.inhomogeneities
        @test f_dbc_ch[pdofs] ./ diag(K_dbc_ch[pdofs, pdofs]) ≈ scale * ch_dbc.inhomogeneities
        @test f_dbc_local[pdofs] ./ diag(K_dbc_local[pdofs, pdofs]) ≈ scale * ch_dbc.inhomogeneities
        @test f_ac_standard[pdofs] ./ diag(K_ac_standard[pdofs, pdofs]) ≈ scale * ch_ac.inhomogeneities
        @test f_ac_ch[pdofs] ./ diag(K_ac_ch[pdofs, pdofs]) ≈ scale * ch_ac.inhomogeneities
        @test f_ac_local[pdofs] ./ diag(K_ac_local[pdofs, pdofs]) ≈ scale * ch_ac.inhomogeneities

        # Test the solutions
        u_dbc = K_dbc_standard \ f_dbc_standard
        u_p = (azero === true ? apply_zero! : apply!)(K_p_standard \ f_p_standard, ch_p)
        if azero === true
            @test norm(u_dbc) ≈ 0.06401424182205259
            @test norm(u_p) ≈ 0.02672553850330505
        else
            @test norm(u_dbc) ≈ 3.8249286998373586
            @test norm(u_p) ≈ 3.7828270430540893
        end
        # VTKGridFile("local_application_azero_$(azero)", grid) do vtk
        #     write_solution(vtk, dh, u_dbc, "_dbc")
        #     write_solution(vtk, dh, u_p, "_p")
        # end
        @test K_dbc_standard \ f_dbc_standard ≈ K_dbc_ch \ f_dbc_ch ≈ K_dbc_local \ f_dbc_local ≈
            K_ac_standard \ f_ac_standard ≈ K_ac_ch \ f_ac_ch ≈ K_ac_local \ f_ac_local
        let apply_f! = azero === true ? apply_zero! : apply!
            @test apply_f!(K_p_standard \ f_p_standard, ch_p) ≈ apply_f!(K_p_ch \ f_p_ch, ch_p)
        end
    end
end # testset

@testset "atomic local constraint condensation" begin
    grid = generate_grid(Line, (2,))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint(1, [3 => 1.0], 0.0))
    close!(ch)

    dofs = celldofs(dh, 1)
    K = AtomicProbeArray(zeros(3, 3))
    f = AtomicProbeArray(zeros(3))
    assembler = AtomicApplyAssembler(K, f)
    apply_assemble!(assembler, ch, dofs, ones(2, 2), ones(2))

    @test !isempty(K.atomics)
    @test !isempty(f.atomics)
    @test all(K.atomics)
    @test all(f.atomics)
end

@testset "Sparsity pattern without constrained dofs" begin
    grid = generate_grid(Triangle, (5, 5))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefTriangle, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0))
    close!(ch)
    Kfull = allocate_matrix(dh, ch)
    K = allocate_matrix(dh, ch; keep_constrained = false)
    # Pattern tests
    nonzero_edges = Set(
        (i, j) for d in 1:getncells(grid)
            for (i, j) in Iterators.product(celldofs(dh, d), celldofs(dh, d))
    )
    zero_edges = setdiff(Set(Iterators.product(1:ndofs(dh), 1:ndofs(dh))), nonzero_edges)
    for (i, j) in zero_edges
        @test Base.isstored(K, i, j) == Base.isstored(Kfull, i, j) == false
    end
    for (i, j) in nonzero_edges
        if i != j && (haskey(ch.dofmapping, i) || haskey(ch.dofmapping, j))
            @test !Base.isstored(K, i, j)
        else
            @test Base.isstored(K, i, j)
        end
        @test Base.isstored(Kfull, i, j)
    end
    # Assembly
    afull = start_assemble(Kfull)
    a = start_assemble(K)
    Kc = copy(K)
    ac = start_assemble(Kc, zeros(ndofs(dh)))
    for cell in CellIterator(dh)
        ke = rand(ndofs_per_cell(dh), ndofs_per_cell(dh))
        assemble!(afull, celldofs(cell), ke)
        kec = copy(ke)
        apply_local!(kec, rand(ndofs_per_cell(dh)), celldofs(cell), ch)
        assemble!(a, celldofs(cell), kec)
        apply_assemble!(ac, ch, celldofs(cell), ke, rand(ndofs_per_cell(dh)))
    end
    apply!(Kfull, ch)
    fd = free_dofs(ch)
    pd = ch.prescribed_dofs
    @test K ≈ Kc
    @test K[fd, fd] ≈ Kc[fd, fd] ≈ Kfull[fd, fd]
    for d in ch.prescribed_dofs
        K[d, d] = Kc[d, d] = Kfull[d, d] = 1
    end
    @test K ≈ Kc ≈ Kfull
end # testset

@testset "keep_constrained = false with affine constraints" begin
    # Regression test for https://github.com/Ferrite-FEM/Ferrite.jl/issues/1470: the
    # entries that local condensation writes to for master dofs in other cells must be in
    # the pattern also when the constrained dofs are eliminated from it.
    function assemble_poisson(dh, ch, cv; keep_constrained)
        K = allocate_matrix(dh, ch; keep_constrained)
        f = zeros(ndofs(dh))
        assembler = start_assemble(K, f)
        n = ndofs_per_cell(dh)
        Ke = zeros(n, n)
        fe = zeros(n)
        for cell in CellIterator(dh)
            reinit!(cv, cell)
            fill!(Ke, 0)
            fill!(fe, 0)
            for qp in 1:getnquadpoints(cv)
                dΩ = getdetJdV(cv, qp)
                for i in 1:n
                    fe[i] += shape_value(cv, qp, i) * dΩ
                    for j in 1:n
                        Ke[i, j] += shape_gradient(cv, qp, i) ⋅ shape_gradient(cv, qp, j) * dΩ
                    end
                end
            end
            apply_assemble!(assembler, ch, celldofs(cell), Ke, fe)
        end
        return K, f
    end
    function compare_keep_constrained(dh, ch, cv)
        K, f = assemble_poisson(dh, ch, cv; keep_constrained = true)
        Kc, fc = assemble_poisson(dh, ch, cv; keep_constrained = false)
        free = setdiff(1:ndofs(dh), ch.prescribed_dofs)
        @test Kc[free, free] ≈ K[free, free]
        @test fc[free] ≈ f[free]
        # Rows and columns of constrained dofs only store the diagonal
        for d in ch.prescribed_dofs
            @test Base.isstored(Kc, d, d)
            @test all(i -> i == d || !Base.isstored(Kc, i, d), 1:ndofs(dh))
            @test all(j -> j == d || !Base.isstored(Kc, d, j), 1:ndofs(dh))
        end
        # Same solution
        u = K \ f
        apply!(u, ch)
        uc = Kc \ fc
        apply!(uc, ch)
        @test uc ≈ u
        return
    end

    # 1D: periodic-style constraint between the two boundary dofs, which are not in the
    # same cell, and a Dirichlet condition on an interior dof
    grid = generate_grid(Line, (3,))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine, 1}())
    close!(dh)
    slave = only(setdiff(celldofs(dh, 1), celldofs(dh, 2)))
    master = only(setdiff(celldofs(dh, 3), celldofs(dh, 2)))
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint(slave, [master => 1.0], 0.0))
    add!(ch, Dirichlet(:u, Set([2]), x -> 0.0))
    close!(ch)
    compare_keep_constrained(dh, ch, CellValues(QuadratureRule{RefLine}(2), Lagrange{RefLine, 1}()))

    # 2D: periodic boundary conditions
    grid = generate_grid(Quadrilateral, (4, 4))
    for ip in (Lagrange{RefQuadrilateral, 1}(), Lagrange{RefQuadrilateral, 2}())
        dh = DofHandler(grid)
        add!(dh, :u, ip)
        close!(dh)
        ch = ConstraintHandler(dh)
        add!(ch, PeriodicDirichlet(:u, collect_periodic_facets(grid, "left", "right")))
        add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), x -> 0.0))
        close!(ch)
        compare_keep_constrained(dh, ch, CellValues(QuadratureRule{RefQuadrilateral}(3), ip))
    end
end

@testset "apply!(::Symmetric, ...)" begin
    # Specifically this test that values below the diagonal of K2::Symmetric aren't touched
    # and that the missing values are instead taken from above the diagonal.
    grid = generate_grid(Line, (2,))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), x -> 1))
    close!(ch)
    K1 = rand(3, 3); K1 = sparse(K1'K1)
    K2 = copy(K1); K2[2:3, 1] .= 42; K2[3, 2] = NaN; K2 = Symmetric(K2)
    @test K1 == K2
    f1 = Float64[1, 2, 3]
    f2 = copy(f1)
    apply!(K1, f1, ch)
    apply!(K2, f2, ch)
    @test K1 == K2
    @test f1 == f2
    # Error for affine constraints
    ch = ConstraintHandler(dh)
    add!(ch, AffineConstraint(1, [3 => 1.0], 1.0))
    close!(ch)
    @test_throws ErrorException("condensation of ::Symmetric matrix not supported") apply!(K2, f2, ch)
end


# --- ConformityConstraint: hanging-node constraints on non-conforming (AMR) grids ---
@testset "ConformityConstraint subdomain guard" begin
    # Subdomains (fields not living on the whole grid) are not supported with conformity
    # constraints yet: the hanging/master node lookup assumes every vertex carries a dof.
    # Requesting one must throw a descriptive error instead of crashing in close!(ch) with
    # `AffineConstraint(0, ...)` (BoundsError at isconstrained[0]).
    grid = generate_grid(Quadrilateral, (2, 2))
    forest = ForestBWG(grid, 3)
    Ferrite.AMR.refine_octant!(forest.cells[1], forest.cells[1].leaves[1])
    Ferrite.AMR.balanceforest!(forest)
    transferred_grid = Ferrite.AMR.creategrid(forest)
    ip = Lagrange{RefQuadrilateral, 1}()

    # partial coverage through a plain SubDofHandler
    dh = DofHandler(transferred_grid)
    sdh = SubDofHandler(dh, Ferrite.OrderedSet(1:(getncells(transferred_grid) - 1)))
    add!(sdh, :u, ip)
    close!(dh)
    ch = ConstraintHandler(dh)
    @test_throws ArgumentError add!(ch, ConformityConstraint(:u))

    # partial coverage through the documented L2Projector set kwarg
    @test_throws ArgumentError L2Projector(ip, transferred_grid; set = Ferrite.OrderedSet(1:(getncells(transferred_grid) - 1)))

    # full coverage split over two SubDofHandlers is legitimate and must keep working
    dh2 = DofHandler(transferred_grid)
    half = getncells(transferred_grid) ÷ 2
    sdh1 = SubDofHandler(dh2, Ferrite.OrderedSet(1:half))
    add!(sdh1, :u, ip)
    sdh2 = SubDofHandler(dh2, Ferrite.OrderedSet((half + 1):getncells(transferred_grid)))
    add!(sdh2, :u, ip)
    close!(dh2)
    ch2 = ConstraintHandler(dh2)
    add!(ch2, ConformityConstraint(:u))
    close!(ch2)
    @test length(ch2.prescribed_dofs) == length(transferred_grid.conformity_info)

    # ... but the same field at *different* interpolations on different SubDofHandlers must
    # be rejected: `find_field` only reports the first match, so the linear-Lagrange guard
    # would otherwise pass on the linear subdomain and leave the higher-order dofs of the
    # other one silently unconstrained.
    dh3 = DofHandler(transferred_grid)
    sdh3a = SubDofHandler(dh3, Ferrite.OrderedSet(1:half))
    add!(sdh3a, :u, ip)
    sdh3b = SubDofHandler(dh3, Ferrite.OrderedSet((half + 1):getncells(transferred_grid)))
    add!(sdh3b, :u, Lagrange{RefQuadrilateral, 2}())
    close!(dh3)
    ch3 = ConstraintHandler(dh3)
    @test_throws ArgumentError add!(ch3, ConformityConstraint(:u))
end

@testset "ConformityConstraint fallbacks and vector fields" begin
    # warn-and-skip on a conforming grid
    grid = generate_grid(Quadrilateral, (2, 2))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefQuadrilateral, 1}())
    close!(dh)
    ch = ConstraintHandler(dh)
    @test_logs (:warn, r"conforming grid") add!(ch, ConformityConstraint(:u))

    # a non-conforming grid with two hanging nodes
    forest = ForestBWG(generate_grid(Quadrilateral, (2, 2)), 3)
    Ferrite.refine!(forest, [1])
    Ferrite.balanceforest!(forest)
    ncgrid = Ferrite.AMR.creategrid(forest)
    @test Ferrite.get_coordinate_type(ncgrid) == Vec{2, Float64}
    nhanging = length(ncgrid.conformity_info)
    @test nhanging == 2

    # only linear Lagrange (and vectorizations) are supported
    dh2 = DofHandler(ncgrid)
    add!(dh2, :u, Lagrange{RefQuadrilateral, 2}())
    close!(dh2)
    ch2 = ConstraintHandler(dh2)
    @test_throws ArgumentError add!(ch2, ConformityConstraint(:u))

    # vector-valued field: one affine constraint per component per hanging node
    dhv = DofHandler(ncgrid)
    add!(dhv, :u, Lagrange{RefQuadrilateral, 1}()^2)
    close!(dhv)
    chv = ConstraintHandler(dhv)
    add!(chv, ConformityConstraint(:u))
    close!(chv)
    @test length(chv.prescribed_dofs) == 2 * nhanging
    pdofs = Set(chv.prescribed_dofs)
    for (i, d) in pairs(chv.prescribed_dofs)
        dc = chv.dofcoefficients[i]
        # edge midpoint: average of the 2 edge endpoints, componentwise
        @test dc !== nothing && length(dc) == 2
        @test all(p -> p.second ≈ 0.5, dc)
        # the sibling component dof of the same hanging vertex is constrained as well
        partner = isodd(d) ? d + 1 : d - 1
        @test partner in pdofs
    end
end

@testset "ConformityConstraint multiple fields" begin
    # unit test for the per-field coverage guard: a hanging vertex (or one of its masters)
    # that maps to dof 0 (field absent there) must be rejected.
    ci = Dict(3 => [1, 2])
    @test Ferrite.AMR._has_uncovered_hanging_vertex(ci, [10, 11, 12]) == false
    @test Ferrite.AMR._has_uncovered_hanging_vertex(ci, [10, 11, 0]) == true  # hanging uncovered
    @test Ferrite.AMR._has_uncovered_hanging_vertex(ci, [0, 11, 12]) == true  # master uncovered

    # a non-conforming grid with two hanging nodes
    forest = ForestBWG(generate_grid(Quadrilateral, (2, 2)), 3)
    Ferrite.refine!(forest, [1])
    Ferrite.balanceforest!(forest)
    ncgrid = Ferrite.AMR.creategrid(forest)
    nhanging = length(ncgrid.conformity_info)
    @test nhanging == 2
    ip = Lagrange{RefQuadrilateral, 1}()

    # collect the global dofs belonging to a given field
    fielddofs(dh, name) = mapreduce(union!, dh.subdofhandlers; init = Set{Int}()) do sdh
        name in sdh.field_names || return Set{Int}()
        r = Ferrite.dof_range(sdh, name)
        Set{Int}(d for c in sdh.cellset for d in celldofs(dh, c)[r])
    end

    # two scalar fields on the whole grid: each field is constrained independently and only
    # against dofs of its own field (regression for the global-vs-local field index).
    dh = DofHandler(ncgrid)
    add!(dh, :u, ip)
    add!(dh, :p, ip)
    close!(dh)
    udofs = fielddofs(dh, :u)
    pdofs = fielddofs(dh, :p)
    @test isempty(intersect(udofs, pdofs))

    ch = ConstraintHandler(dh)
    add!(ch, ConformityConstraint(:u))
    add!(ch, ConformityConstraint(:p))
    close!(ch)
    @test length(ch.prescribed_dofs) == 2 * nhanging
    @test count(in(udofs), ch.prescribed_dofs) == nhanging
    @test count(in(pdofs), ch.prescribed_dofs) == nhanging
    # every constrained dof and all its masters live in the same field
    for (i, d) in pairs(ch.prescribed_dofs)
        fieldset = d in udofs ? udofs : pdofs
        @test all(p -> p.first in fieldset, ch.dofcoefficients[i])
    end

    # constraining only one field must leave the other field's dofs untouched
    chu = ConstraintHandler(dh)
    add!(chu, ConformityConstraint(:u))
    close!(chu)
    @test length(chu.prescribed_dofs) == nhanging
    @test all(in(udofs), chu.prescribed_dofs)
    @test isempty(intersect(Set(chu.prescribed_dofs), pdofs))

    # Taylor–Hood-like mix: vector displacement + scalar pressure, both linear
    dhth = DofHandler(ncgrid)
    add!(dhth, :u, ip^2)
    add!(dhth, :p, ip)
    close!(dhth)
    chth = ConstraintHandler(dhth)
    add!(chth, ConformityConstraint(:u))
    add!(chth, ConformityConstraint(:p))
    close!(chth)
    # 2 displacement components + 1 pressure per hanging node
    @test length(chth.prescribed_dofs) == 3 * nhanging
    @test count(in(fielddofs(dhth, :u)), chth.prescribed_dofs) == 2 * nhanging
    @test count(in(fielddofs(dhth, :p)), chth.prescribed_dofs) == nhanging
end
