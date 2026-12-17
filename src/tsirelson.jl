import .Moment

"""
    bound_tsirelson(
        CG::Array{T,N},
        scenario::Tuple,
        level::Union{Integer,String},
        dimension::Union{Integer,NTuple{N,Integer}} = 0,
        is_complex::Bool = true,
        povm::Bool = true,
        ranks::Vector{<:Vector{<:Vector{<:Integer}}} = Vector{Vector{Int}}[];
        verbose::Bool = false,
        dualize::Bool = false,
        solver = Hypatia.Optimizer{T},
        solver_attributes = Pair[])

Upper bounds the Tsirelson bound of a multipartite Bell funcional `CG`, written in Collins-Gisin notation.
Computes by default the infinite-dimensional bound using the NPA hierarchy. If the optional argument `dimension` is given it uses instead the NV hierarchy. In that case three more optional arguments can be given: `is_complex` determines whether to optimize over complex or real Hilbert spaces, `povm` determines whether to optimize over POVMs or projectors, and `ranks` determines the ranks of the projectors. The common arguments are:
`scenario` is a tuple detailing the number of inputs and outputs, in the order (oa, ob, ..., ia, ib, ...).
`level` is an integer or a string like "1 + A B +ABC" determining the level of the hierarchy.
`verbose` determines whether solver output is printed.
`dualize` determines whether the dual problem is solved instead. WARNING: This is critical for performance, and the correct choice depends on the solver.
"""
function bound_tsirelson(
    CG::Array{T,N},
    scenario::Tuple,
    level::Union{Integer,String},
    dimension::Union{Integer,NTuple{N,Integer}} = 0,
    is_complex::Bool = true,
    povm::Bool = true,
    ranks::Vector{<:Vector{<:Vector{<:Integer}}} = Vector{Vector{Int}}[];
    verbose::Bool = false,
    dualize::Bool = false,
    solver = Hypatia.Optimizer{_solver_type(T)},
    solver_attributes = Pair[]
) where {T<:Number,N}
    @assert length(scenario) == 2N
    sT = _solver_type(T)
    CG = convert(AbstractArray{sT}, CG)

    level_int, additional = Moment.parse_level(Val(N), level)
    if N == 2 && level_int == 1 && dimension == 0
        if isempty(additional)
            return _bound_tsirelson_manual(CG, scenario, false; verbose, dualize = !dualize, solver, solver_attributes)
        elseif additional == [[1, 1]] && max(scenario[3], scenario[4]) ≥ 3 #heuristic for when it's faster
            return _bound_tsirelson_manual(CG, scenario, true; verbose, dualize = !dualize, solver, solver_attributes)
        end
    end
    outs = scenario[1:N]
    ins = scenario[N+1:2N]
    max_length = 2 * max(level_int, maximum(length.(additional); init = 0))
    return if dimension == 0
        _npa(CG, Moment.Projector, Val(max_length), outs, ins, level_int, additional; verbose, solver, solver_attributes, dualize)
    else
        _nv(CG, is_complex ? Complex{sT} : sT, Moment.Projector, Val(max_length), outs, ins, level_int, additional, dimension, povm, ranks; verbose, solver, solver_attributes, dualize)
    end
end
export bound_tsirelson

"""
    bound_tsirelson(
        FC::Array{T,N},
        level::Union{Integer,String},
        dimension::Union{Integer,NTuple{N,Integer}} = 0,
        is_complex::Bool = true,
        povm::Bool = true,
        ranks::Vector{<:Vector{<:Vector{<:Integer}}} = Vector{Vector{Int}}[];
        verbose::Bool = false,
        dualize::Bool = false,
        solver = Hypatia.Optimizer{T},
        solver_attributes = Pair[])

Upper bounds the Tsirelson bound of a multipartite Bell funcional `FC`, written in correlation notation.
Computes by default the infinite-dimensional bound using the NPA hierarchy. If the optional argument `dimension` is given it uses instead the NV hierarchy. In that case three more optional arguments can be given: `is_complex` determines whether to optimize over complex or real Hilbert spaces, `povm` determines whether to optimize over POVMs or projectors, and `ranks` determines the ranks of the projectors. The common arguments are:
`level` is an integer or a string like "1 + A B +ABC" determining the level of the hierarchy.
`verbose` determines whether solver output is printed.
`dualize` determines whether the dual problem is solved instead. WARNING: This is critical for performance, and the correct choice depends on the solver.
"""
function bound_tsirelson(
    FC::Array{T,N},
    level::Union{Integer,String},
    dimension::Union{Integer,NTuple{N,Integer}} = 0,
    is_complex::Bool = true,
    povm::Bool = true,
    ranks::Vector{<:Vector{<:Vector{<:Integer}}} = Vector{Vector{Int}}[];
    verbose::Bool = false,
    dualize::Bool = false,
    solver = Hypatia.Optimizer{_solver_type(T)},
    solver_attributes = Pair[]
) where {T<:Number,N}
    sT = _solver_type(T)
    FC = convert(AbstractArray{sT}, FC)
    level_int, additional = Moment.parse_level(Val(N), level)
    if N == 2 && level_int == 1 && dimension == 0
        if isempty(additional)
            return _bound_tsirelson_manual(FC, false; verbose, dualize = !dualize, solver, solver_attributes)
        elseif additional == [[1, 1]]
            return _bound_tsirelson_manual(FC, true; verbose, dualize = !dualize, solver, solver_attributes)
        end
    end
    outs = ntuple(_ -> 2, Val(N))
    ins = size(FC) .- 1

    max_length = 2 * max(level_int, maximum(length.(additional); init = 0))
    return if dimension == 0
        _npa(FC, Moment.Observable, Val(max_length), outs, ins, level_int, additional; verbose, solver, solver_attributes, dualize)
    else
        _nv(FC, is_complex ? Complex{sT} : sT, Moment.Observable, Val(max_length), outs, ins, level_int, additional, dimension, povm, ranks; verbose, solver, solver_attributes, dualize)
    end
end

function _npa(
    functional::Array{T,N},
    ::Type{O},
    ::Val{M},
    outs::NTuple{N,<:Integer},
    ins::NTuple{N,<:Integer},
    level_int::Int,
    additional::Vector{Vector{Int}};
    verbose,
    solver,
    solver_attributes,
    dualize
) where {T<:AbstractFloat,N,M,O<:Moment.Operator}
    model = JuMP.GenericModel{T}()
    MonomialType = Moment.Monomial{N,Moment.OperatorSequence{M,O}}
    S = Moment.generate_sequences(MonomialType, outs, ins, level_int, additional)
    monomial_dict, Γ_basis, _ = Moment.moment_matrix(S)
    number_monomials = length(monomial_dict)
    JuMP.@variable(model, var[1:number_monomials-1])
    dΓ = size(Γ_basis[1], 1)
    Γ = Matrix{typeof(1 * first(var))}(undef, dΓ, dΓ)
    for i ∈ eachindex(Γ)
        Γ[i] = 0
    end
    Γ .+= Γ_basis[1]
    for i ∈ 2:number_monomials
        _jump_muladd!(Γ, Γ_basis[i], var[i-1])
    end
    JuMP.@constraint(model, Symmetric(Γ) ∈ JuMP.PSDCone())

    behaviour_op = Moment.behaviour_operator(eltype(S), outs, ins)
    behaviour = Array{typeof(1 * first(var)),N}(undef, size(behaviour_op))
    behaviour[1] = 1
    for i ∈ 2:length(behaviour)
        behaviour[i] = var[monomial_dict[behaviour_op[i]]-1]
    end
    objective = dot(functional, behaviour)
    JuMP.@objective(model, Max, objective)
    dualize && (solver = Dualization.dual_optimizer(solver; coefficient_type = _solver_type(T)))
    _set_optimizer(model, solver, solver_attributes, verbose)
    JuMP.optimize!(model)
    JuMP.is_solved_and_feasible(model) || @warn JuMP.raw_status(model)
    return JuMP.objective_value(model)::T, JuMP.value(behaviour)::Array{T,N}
end

function _jump_muladd!(G, A::SA.SparseMatrixCSC, jumpvar)
    for j ∈ 1:size(A, 2)
        for k ∈ SA.nzrange(A, j)
            JuMP.add_to_expression!(G[SA.rowvals(A)[k], j], SA.nonzeros(A)[k], jumpvar)
        end
    end
    return G
end

function _jump_muladd!(G, A::AbstractMatrix, jumpvar)
    for j ∈ 1:size(G, 2), i ∈ 1:j
        JuMP.add_to_expression!(G[i, j], A[i, j], jumpvar)
    end
    return G
end

function _bound_tsirelson_manual(
    CG::Matrix{T},
    scenario::Tuple,
    include_ab::Bool;
    verbose,
    dualize,
    solver,
    solver_attributes
) where {T<:AbstractFloat}
    oa, ob, ia, ib = scenario
    alice_ops = ia * (oa - 1)
    bob_ops = ib * (ob - 1)
    dq1 = 1 + alice_ops + bob_ops
    dq1ab = dq1 + alice_ops * bob_ops
    model = JuMP.GenericModel{T}()
    dΓ = include_ab ? dq1ab : dq1
    JuMP.@variable(model, Γ[1:dΓ, 1:dΓ] in JuMP.PSDCone())
    ## normalization constraints
    JuMP.@constraint(model, Γ[1, 1] == 1)
    for i ∈ 2:dq1
        JuMP.@constraint(model, Γ[1, i] == Γ[i, i])
    end
    ## q1 orthogonality constraints
    aind(a, x) = 1 + a + (x - 1) * (oa - 1)
    for x ∈ 1:ia, a1 ∈ 1:oa-1, a2 ∈ a1+1:oa-1
        JuMP.@constraint(model, Γ[aind(a1, x), aind(a2, x)] == 0)
    end
    bind(b, y) = 1 + alice_ops + b + (y - 1) * (ob - 1)
    for y ∈ 1:ib, b1 ∈ 1:ob-1, b2 ∈ b1+1:ob-1
        JuMP.@constraint(model, Γ[bind(b1, y), bind(b2, y)] == 0)
    end

    alice_marginal = Γ[1, 2:alice_ops+1]
    bob_marginal = Γ[1, alice_ops+2:dq1]
    correlation = Γ[2:alice_ops+1, alice_ops+2:dq1]
    behaviour = [Γ[1, 1] bob_marginal'; alice_marginal correlation]

    if include_ab
        ## first line of q1ab
        JuMP.@constraint(model, Γ[1, dq1+1:dq1ab] .== vec(correlation'))

        ## more normalization
        for i ∈ dq1+1:dq1ab
            JuMP.@constraint(model, Γ[1, i] == Γ[i, i])
        end

        function abind(a, b, x, y)
            apos = a + (x - 1) * (oa - 1)
            bpos = b + (y - 1) * (ob - 1)
            return dq1 + bpos + (apos - 1) * bob_ops
        end

        ## q1 × q1ab orthogonality constraints
        for x ∈ 1:ia
            for a1 ∈ 1:oa-1, a2 ∈ a1+1:oa-1, y ∈ 1:ib, b ∈ 1:ob-1
                JuMP.@constraint(model, Γ[aind(a1, x), abind(a2, b, x, y)] == 0)
                JuMP.@constraint(model, Γ[aind(a2, x), abind(a1, b, x, y)] == 0)
            end
        end
        for y ∈ 1:ib
            for b1 ∈ 1:ob-1, b2 ∈ b1+1:ob-1, x ∈ 1:ia, a ∈ 1:oa-1
                JuMP.@constraint(model, Γ[bind(b1, y), abind(a, b2, x, y)] == 0)
                JuMP.@constraint(model, Γ[bind(b2, y), abind(a, b1, x, y)] == 0)
            end
        end

        ## q1 × q1ab self equality constraints
        for x ∈ 1:ia, a ∈ 1:oa-1, y ∈ 1:ib, b ∈ 1:ob-1
            JuMP.@constraint(model, Γ[aind(a, x), abind(a, b, x, y)] == Γ[1, abind(a, b, x, y)])
        end
        for y ∈ 1:ib, b ∈ 1:ob-1, x ∈ 1:ia, a ∈ 1:oa-1
            JuMP.@constraint(model, Γ[bind(b, y), abind(a, b, x, y)] == Γ[1, abind(a, b, x, y)])
        end

        ## q1 × q1ab cross equality constraints
        for x1 ∈ 1:ia, x2 ∈ x1+1:ia
            for a1 ∈ 1:oa-1, a2 ∈ 1:oa-1, y ∈ 1:ib, b ∈ 1:ob-1
                JuMP.@constraint(model, Γ[aind(a1, x1), abind(a2, b, x2, y)] == Γ[aind(a2, x2), abind(a1, b, x1, y)])
            end
        end
        for y1 ∈ 1:ib, y2 ∈ y1+1:ib
            for b1 ∈ 1:ob-1, b2 ∈ 1:ob-1, x ∈ 1:ia, a ∈ 1:oa-1
                JuMP.@constraint(model, Γ[bind(b1, y1), abind(a, b2, x, y2)] == Γ[bind(b2, y2), abind(a, b1, x, y1)])
            end
        end

        ## q1ab × q1ab cross equality constraints
        for x ∈ 1:ia, a ∈ 1:oa-1
            for y1 ∈ 1:ib, y2 ∈ y1+1:ib, b1 ∈ 1:ob-1, b2 ∈ 1:ob-1
                JuMP.@constraint(
                    model,
                    Γ[abind(a, b1, x, y1), abind(a, b2, x, y2)] == Γ[bind(b1, y1), abind(a, b2, x, y2)]
                )
            end
        end
        for y ∈ 1:ib, b ∈ 1:ob-1
            for x1 ∈ 1:ia, x2 ∈ x1+1:ia, a1 ∈ 1:oa-1, a2 ∈ 1:oa-1
                JuMP.@constraint(
                    model,
                    Γ[abind(a1, b, x1, y), abind(a2, b, x2, y)] == Γ[aind(a1, x1), abind(a2, b, x2, y)]
                )
            end
        end

        ## q1ab × q1ab orthogonality constraints
        for x ∈ 1:ia, a1 ∈ 1:oa-1, a2 ∈ a1+1:oa-1
            for y1 ∈ 1:ib, y2 ∈ 1:ib, b1 ∈ 1:ob-1, b2 ∈ 1:ob-1
                JuMP.@constraint(model, Γ[abind(a1, b1, x, y1), abind(a2, b2, x, y2)] == 0)
            end
        end
        for y ∈ 1:ib, b1 ∈ 1:ob-1, b2 ∈ b1+1:ob-1
            for x1 ∈ 1:ia, x2 ∈ 1:ia, a1 ∈ 1:oa-1, a2 ∈ 1:oa-1
                JuMP.@constraint(model, Γ[abind(a1, b1, x1, y), abind(a2, b2, x2, y)] == 0)
            end
        end
    end

    objective = dot(CG, behaviour)
    JuMP.@objective(model, Max, objective)
    dualize && (solver = Dualization.dual_optimizer(solver; coefficient_type = _solver_type(T)))
    _set_optimizer(model, solver, solver_attributes, verbose)
    JuMP.optimize!(model)
    JuMP.is_solved_and_feasible(model) || @warn JuMP.raw_status(model)
    return JuMP.objective_value(model)::T, JuMP.value(behaviour)::Matrix{T}
end

function _bound_tsirelson_manual(
    FC::Matrix{T},
    include_ab::Bool;
    verbose,
    dualize,
    solver,
    solver_attributes
) where {T<:AbstractFloat}
    ia, ib = size(FC) .- 1
    dq1 = 1 + ia + ib
    dq1ab = dq1 + ia * ib
    model = JuMP.GenericModel{T}()
    dΓ = include_ab ? dq1ab : dq1
    JuMP.@variable(model, Γ[1:dΓ, 1:dΓ] in JuMP.PSDCone())
    ## normalization constraints
    for i ∈ 1:dq1
        JuMP.@constraint(model, Γ[i, i] == 1)
    end

    alice_marginal = Γ[1, 2:ia+1]
    bob_marginal = Γ[1, ia+2:dq1]
    correlation = Γ[2:ia+1, ia+2:dq1]
    behaviour = [Γ[1, 1] bob_marginal'; alice_marginal correlation]

    if include_ab
        ## first line of ab
        JuMP.@constraint(model, vec(correlation') .== Γ[1, dq1+1:dq1ab])

        ## more normalization
        for i ∈ dq1+1:dq1ab
            JuMP.@constraint(model, Γ[i, i] == 1)
        end

        f(x, y) = dq1 + y + (x - 1) * ib
        ## q1 × q1ab self equality constraints
        for x ∈ 1:ia, y ∈ 1:ib
            JuMP.@constraint(model, Γ[1+x, f(x, y)] == Γ[1, 1+ia+y])
        end
        for y ∈ 1:ib, x ∈ 1:ia
            JuMP.@constraint(model, Γ[1+ia+y, f(x, y)] == Γ[1, 1+x])
        end

        ## q1 × q1ab cross equality constraints
        for x1 ∈ 1:ia, x2 ∈ x1+1:ia, y ∈ 1:ib
            JuMP.@constraint(model, Γ[1+x1, f(x2, y)] == Γ[1+x2, f(x1, y)])
        end
        for y1 ∈ 1:ib, y2 ∈ y1+1:ib, x ∈ 1:ia
            JuMP.@constraint(model, Γ[1+ia+y1, f(x, y2)] == Γ[1+ia+y2, f(x, y1)])
        end

        ## q1ab × q1ab cross equality constraints
        for x ∈ 1:ia
            for y1 ∈ 1:ib, y2 ∈ y1+1:ib
                JuMP.@constraint(model, Γ[f(x, y1), f(x, y2)] == Γ[1+ia+y1, 1+ia+y2])
            end
        end
        for y ∈ 1:ib
            for x1 ∈ 1:ia, x2 ∈ x1+1:ia
                JuMP.@constraint(model, Γ[f(x1, y), f(x2, y)] == Γ[1+x1, 1+x2])
            end
        end
    end

    objective = dot(FC, behaviour)
    JuMP.@objective(model, Max, objective)
    dualize && (solver = Dualization.dual_optimizer(solver; coefficient_type = _solver_type(T)))
    _set_optimizer(model, solver, solver_attributes, verbose)
    JuMP.optimize!(model)
    JuMP.is_solved_and_feasible(model) || @warn JuMP.raw_status(model)
    return JuMP.objective_value(model)::T, JuMP.value(behaviour)::Matrix{T}
end

function _nv(
    functional::Array{R,N},
    ::Type{T},
    ::Type{O},
    ::Val{M},
    outs::NTuple{N,<:Integer},
    ins::NTuple{N,<:Integer},
    level_int::Int,
    additional::Vector{Vector{Int}},
    dimension::Union{Integer,NTuple{N,<:Integer}},
    povm::Bool,
    ranks::Vector{<:Vector{<:Vector{<:Integer}}};
    verbose,
    solver,
    solver_attributes,
    dualize
) where {R<:AbstractFloat,T,N,M,O<:Moment.Operator}
    model = JuMP.GenericModel{R}()
    MonomialType = Moment.Monomial{N,Moment.OperatorSequence{M,O}}
    sequences = Moment.generate_sequences(MonomialType, outs, ins, level_int, additional)
    dims = isa(dimension, Integer) ? ntuple(_ -> dimension, Val(N)) : dimension
    ranks = isempty(ranks) ? [[ones(Int, outs[n] - 1) for x ∈ 1:ins[n]] for n ∈ 1:N] : ranks
    for n ∈ 1:N, x ∈ 1:ins[n]
        sum(ranks[n][x]) > dims[n]^(1+povm) && error("Dimension incompatible with ranks.")
    end
    id = filter(x -> !isspace(x), string(R, T, N, O, level_int, additional, outs, ins, dims, povm, ranks)) * ".jls"
    filename = joinpath(tempdir(), id)
    basis = if isfile(filename)
        Serialization.deserialize(filename)
    else
        fresh_basis = build_nv_basis(T, sequences, outs, ins, dims, povm, ranks)
        Serialization.serialize(filename, fresh_basis)
        fresh_basis
    end
    monomial_dict, _, order = Moment.moment_matrix(sequences)
    λ, U = eigen(Hermitian(sum(basis)))
    zeroeigs = 0
    for λᵢ ∈ λ
        λᵢ > sqrt(eps()) && break
        zeroeigs += 1
    end
    V = U[:,zeroeigs + 1:end]
    reduced_basis = if zeroeigs == 0
        basis
    else
        [V'*Γᵢ*V for Γᵢ ∈ basis]
    end
    nvars = length(basis)
    JuMP.@variable(model, x[1:nvars])
    JuMP.@constraint(model, sum(x) == 1)
    Γ̂ = Matrix{typeof(1 * first(x))}(undef, size(reduced_basis[1]))
    for i ∈ eachindex(Γ̂)
        Γ̂[i] = 0
    end
    for (xᵢ, Γ̂ᵢ) ∈ zip(x, reduced_basis)
        _jump_muladd!(Γ̂, Γ̂ᵢ, xᵢ)
    end
    psd_cone, wrapper, = _sdp_parameters(T <: Complex)
    JuMP.@constraint(model, wrapper(Γ̂) ∈ psd_cone)
    # Γ = V * Hermitian(Γ̂) * V', but JuMP is extremely inefficient in computing it
    Γ = if zeroeigs == 0
        Γ̂
    else
        Γ̃ = Matrix{typeof(1 * first(x))}(undef, size(basis[1]))
        for i ∈ eachindex(Γ̃)
            Γ̃[i] = 0
        end
        for (xᵢ, Γ̃ᵢ) ∈ zip(x, basis)
            _jump_muladd!(Γ̃, Γ̃ᵢ, xᵢ)
        end
        Γ̃
    end
    behaviour_op = Moment.behaviour_operator(eltype(sequences), outs, ins)
    behaviour = Array{typeof(1 * first(x)),N}(undef, size(behaviour_op))
    for i ∈ 1:length(behaviour)
        behaviour[i] = Γ[order[monomial_dict[behaviour_op[i]]]...]
    end
    objective = dot(functional, behaviour)
    JuMP.@objective(model, Max, objective)
    dualize && (solver = Dualization.dual_optimizer(solver; coefficient_type = R))
    _set_optimizer(model, solver, solver_attributes, verbose)
    JuMP.optimize!(model)
    JuMP.is_solved_and_feasible(model) || @warn JuMP.raw_status(model)
    return JuMP.objective_value(model)::R, JuMP.value(behaviour)::Array{R,N}
end

function trivec(mat::AbstractMatrix{T}) where {T}
    d = size(mat, 1)
    dim = T <: Real ? div(d * (d + 1), 2) : d^2
    vec = Vector{real(T)}(undef, dim)
    return trivec!(vec, mat)
end

function trivec!(vec::AbstractVector{T}, mat::AbstractMatrix{T}) where {T<:Real}
    d = size(mat, 1)
    k = 0
    @inbounds for j ∈ 1:d, i ∈ 1:j
        k += 1
        vec[k] = mat[i, j]
    end
    return vec
end

function trivec!(vec::AbstractVector{T}, mat::AbstractMatrix{Complex{T}}) where {T<:Real}
    d = size(mat, 1)
    k = 0
    @inbounds for j ∈ 1:d
        for i ∈ 1:j-1
            k += 1
            vec[k] = real(mat[i, j])
            k += 1
            vec[k] = imag(mat[i, j])
        end
        k += 1
        vec[k] = real(mat[j, j])
    end
    return vec
end

function sample_moment_matrix(
    ::Type{T},
    sequences::Vector{Moment.Monomial{N,Moment.OperatorSequence{M,O}}},
    outs::NTuple{N,<:Integer},
    ins::NTuple{N,<:Integer},
    dims::NTuple{N,<:Integer},
    povm::Bool,
    ranks::Vector{<:Vector{<:Vector{<:Integer}}}
) where {T,N,M,O<:Moment.Operator}
    d = prod(dims)
    dbefore = [prod(dims[i] for i ∈ 1:n; init=1)^(povm+1) for n ∈ 0:N-1]
    dafter = [prod(dims[i] for i ∈ n:N; init=1)^(povm+1) for n ∈ 2:N+1]
    ψ = random_state_ket(T, d)
    if povm
        ψ = kron(ket(1, d), ψ)
        perm = [isodd(i) ? div(i+1,2) : div(i,2) + N for i ∈ 1:2N]
        ψ = permute_systems(ψ, perm, [dims..., dims...])
    end
    extradims = povm ? dims : dims .* 0 .+ 1
    A = [[Vector{Matrix{T}}(undef, outs[n]) for x ∈ 1:ins[n]] for n ∈ 1:N]
    if O <: Moment.Observable
        for n ∈ 1:N, x ∈ 1:ins[n]
            ed = extradims[n]
            V = random_isometry(T, dims[n] * ed, ranks[n][x][1] * ed)
            A[n][x][1] = kron(I(dbefore[n]), 2V*V' - I, I(dafter[n]))
        end
    else
        for n ∈ 1:N, x ∈ 1:ins[n]
            r = ranks[n][x]
            ed = extradims[n]
            V = random_isometry(T, dims[n] * ed, sum(r) * ed)
            for a ∈ 1:outs[n] - 1
                Va = view(V, :, r[a]*(a-1)*ed + 1:r[a]*a*ed)
                A[n][x][a] = kron(I(dbefore[n]), Va*Va', I(dafter[n]))
            end
        end
    end
    temp = similar(ψ)
    res = similar(ψ)
    G = Matrix{T}(undef, length(ψ), length(sequences))
    for i ∈ 1:length(sequences)
        res .= ψ
        s = sequences[i]
        for n ∈ 1:N
            for op ∈ length(s[n]):-1:1
                x, a = Moment.input_output(s[n][op])
                mul!(temp, A[n][x][a], res)
                res, temp = temp, res
            end
        end
        G[:, i] .= res
    end
    return G
end

function build_nv_basis(
    ::Type{T},
    sequences::Vector{Moment.Monomial{N,Moment.OperatorSequence{M,O}}},
    outs::NTuple{N,<:Integer},
    ins::NTuple{N,<:Integer},
    dims::NTuple{N,<:Integer},
    povm::Bool,
    ranks::Vector{<:Vector{<:Vector{<:Integer}}}
) where {T,N,M,O}
    G₀ = sample_moment_matrix(T, sequences, outs, ins, dims, povm, ranks)
    Γ₀ = real(G₀'G₀)
    dΓ = size(Γ₀, 1)
    max_rank = div(dΓ * (dΓ + 1), 2)
    Γ = typeof(Γ₀)[]
    bigΓ = typeof(trivec(Γ₀))[]
    old_length = 0
    new_length = 1
    actual_rank = 0
    while actual_rank == old_length && old_length != max_rank
        # exponentially increasing intervals, only need log(actual_rank) calls to rank()
        for i ∈ old_length+1:new_length
            Gᵢ = sample_moment_matrix(T, sequences, outs, ins, dims, povm, ranks)
            Γᵢ = real(Gᵢ'Gᵢ)
            push!(Γ, Γᵢ)
            push!(bigΓ, trivec(Γᵢ))
        end
        actual_rank = rank(stack(bigΓ))
        old_length = new_length
        new_length = min(2 * old_length, max_rank)
    end
    resize!(Γ, actual_rank)
    return Γ
end
