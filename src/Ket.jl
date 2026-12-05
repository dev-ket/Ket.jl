"""
Toolbox for quantum information, nonlocality, and entanglement.
"""
module Ket

using LinearAlgebra
import LinearAlgebra.checksquare

import Combinatorics
import Dualization
import GenericLinearAlgebra
import Hypatia
import JuMP
import FiniteFields
import Primes
import SparseArrays as SA
import Serialization

const MOI = JuMP.MOI

"""
    Measurement{T}

Alias for `Vector{<:AbstractMatrix{T}}`
"""
const Measurement{T} = Vector{<:AbstractMatrix{T}}

#extract from T the kind of float to be used in conic solvers
_solver_type(::Type{T}) where {T<:Number} = float(real(T))

# unified function for solver choice
function _set_optimizer(model, solver, solver_attributes, verbose)
    JuMP.set_optimizer(model, solver)
    JuMP.set_attributes(model, solver_attributes...)
    verbose || JuMP.set_silent(model)
end

_rtol(::Type{T}) where {T<:Number} = sqrt(_eps(T))
function _eps(::Type{T}) where {T<:Number}
    if real(T) <: AbstractFloat
        return eps(real(T))
    else
        return zero(real(T))
    end
end

include("basic.jl")
include("channels.jl")
include("entanglement.jl")
include("entropy.jl")
include("games.jl")
include("incompatibility.jl")
include("measurements.jl")
include("multilinear.jl")
include("nonlocal.jl")
include("norms.jl")
include("parameterizations.jl")
include("random.jl")
include("seesaw.jl")
include("sic-povm.jl")
include("states.jl")
include("moment.jl")
include("tsirelson.jl")

end # module Ket
