"""
Lennard-Jones NVT Metropolis Monte Carlo simulation.
"""

using Random
using StaticArrays

"""
    LJParams

Parameters for Lennard-Jones Monte Carlo simulation.

Fields:
- σ, ϵ: Global parameters (for backward compatibility, single-component default)
- σ_types, ϵ_types: Per-type parameters for multicomponent (empty if single-component)
- rc, rc2: Cutoff distance and squared cutoff
- β: Inverse temperature (1/T)
- max_disp: Maximum displacement for MC moves
- use_lrc: Enable long-range corrections
- lrc_u_per_particle, lrc_p: Precomputed LRC values
- lj_model: :truncated (default) or :shifted
- apply_impulsive_correction: Add impulsive virial correction to reported pressure (reporting only)
- u_rc: Precomputed u(rc) for shifted potential
- n_types: Number of component types (1 if single-component)
- σ_mix, ϵ_mix: Mixing tables (σ_ab, ϵ_ab) for Lorentz-Berthelot: σ_ab = (σ_a + σ_b)/2, ϵ_ab = sqrt(ϵ_a * ϵ_b)
"""
struct LJParams
    σ::Float64  # Global σ (backward compatibility)
    ϵ::Float64  # Global ϵ (backward compatibility)
    rc::Float64
    rc2::Float64
    β::Float64
    max_disp::Float64
    use_lrc::Bool
    lrc_u_per_particle::Float64
    lrc_p::Float64
    lj_model::Symbol  # :truncated or :shifted
    apply_impulsive_correction::Bool
    u_rc::Float64
    # Multicomponent support
    n_types::Int
    σ_types::Vector{Float64}  # Per-type σ values (empty if n_types == 1)
    ϵ_types::Vector{Float64}  # Per-type ϵ values (empty if n_types == 1)
    σ_mix::Matrix{Float64}    # Mixing table: σ_mix[type_i, type_j] = σ_ab (symmetric)
    ϵ_mix::Matrix{Float64}    # Mixing table: ϵ_mix[type_i, type_j] = ϵ_ab (symmetric)
end

"""
    LJState

State of the Lennard-Jones Monte Carlo simulation.
"""
mutable struct LJState
    N::Int
    L::Float64
    pos::Matrix{Float64}          # 3 x N, column = particle
    types::Vector{Int}            # type[i] = type ID of particle i (1-based)
    rng::Xoshiro                  # concrete RNG type
    cl::CellList                  # cell list
    scratch_dr::MVector{3,Float64} # reused displacement vector
    accepted::Int
    attempted::Int
end

"""
    lj_potential(r2, p::LJParams)

Compute Lennard-Jones potential at squared distance `r2`.
For :truncated (default): u(r) = 4ϵ[(σ/r)^12 - (σ/r)^6] for r < rc, 0 otherwise
For :shifted: u_shift(r) = u(r) - u(rc) for r < rc, 0 otherwise
Returns 0.0 if r2 >= rc2.
"""
@inline function lj_potential(r2::Float64, p::LJParams)
    if r2 >= p.rc2 || r2 <= 0.0
        return 0.0
    end
    σ2_over_r2 = (p.σ * p.σ) / r2
    σ6_over_r6 = σ2_over_r2 * σ2_over_r2 * σ2_over_r2
    σ12_over_r12 = σ6_over_r6 * σ6_over_r6
    u_unshifted = 4.0 * p.ϵ * (σ12_over_r12 - σ6_over_r6)
    
    if p.lj_model == :shifted
        return u_unshifted - p.u_rc
    else  # :truncated (default)
        return u_unshifted
    end
end

"""
    _compute_mixing_tables(σ_types::Vector{Float64}, ϵ_types::Vector{Float64})

Compute Lorentz-Berthelot mixing tables: σ_ab = (σ_a + σ_b)/2, ϵ_ab = sqrt(ϵ_a * ϵ_b).
Returns (σ_mix, ϵ_mix) as symmetric matrices.
"""
function _compute_mixing_tables(σ_types::Vector{Float64}, ϵ_types::Vector{Float64})
    n_types = length(σ_types)
    @assert length(ϵ_types) == n_types "σ_types and ϵ_types must have same length"
    
    σ_mix = zeros(Float64, n_types, n_types)
    ϵ_mix = zeros(Float64, n_types, n_types)
    
    for i in 1:n_types
        for j in 1:n_types
            # Lorentz-Berthelot mixing rules
            σ_mix[i, j] = 0.5 * (σ_types[i] + σ_types[j])  # σ_ab = (σ_a + σ_b)/2
            ϵ_mix[i, j] = sqrt(ϵ_types[i] * ϵ_types[j])    # ϵ_ab = sqrt(ϵ_a * ϵ_b)
        end
    end
    
    return σ_mix, ϵ_mix
end

"""
    LJParams(σ, ϵ, rc, rc2, β, max_disp, use_lrc, lrc_u_per_particle, lrc_p,
             lj_model, apply_impulsive_correction, u_rc)

Backward-compatible constructor: single-component default.
Creates LJParams with n_types=1, empty σ_types/ϵ_types, and identity mixing tables.
"""
function LJParams(σ::Float64, ϵ::Float64, rc::Float64, rc2::Float64, β::Float64,
                  max_disp::Float64, use_lrc::Bool, lrc_u_per_particle::Float64,
                  lrc_p::Float64, lj_model::Symbol, apply_impulsive_correction::Bool,
                  u_rc::Float64)
    # Single-component default: create 1x1 mixing tables
    σ_mix = fill(σ, 1, 1)  # σ_11 = σ
    ϵ_mix = fill(ϵ, 1, 1)  # ϵ_11 = ϵ
    
    return LJParams(σ, ϵ, rc, rc2, β, max_disp, use_lrc, lrc_u_per_particle, lrc_p,
                    lj_model, apply_impulsive_correction, u_rc,
                    1, Float64[], Float64[], σ_mix, ϵ_mix)
end

"""
    LJParams(; σ_types=[1.0], ϵ_types=[1.0], rc=2.5, T=1.0, max_disp=0.1,
             use_lrc=false, lj_model=:truncated, apply_impulsive_correction=false)

Constructor with explicit per-type parameters.
If σ_types and ϵ_types are length 1, behaves as single-component.
Otherwise, creates multicomponent parameters with Lorentz-Berthelot mixing.
"""
function LJParams(; σ_types::Vector{Float64}=[1.0], ϵ_types::Vector{Float64}=[1.0],
                  rc::Float64=2.5, T::Float64=1.0, max_disp::Float64=0.1,
                  use_lrc::Bool=false, lj_model::Symbol=:truncated,
                  apply_impulsive_correction::Bool=false)
    n_types = length(σ_types)
    @assert length(ϵ_types) == n_types "σ_types and ϵ_types must have same length"
    @assert n_types >= 1 "Must have at least 1 type"
    
    # Validate lj_model
    if lj_model != :truncated && lj_model != :shifted
        throw(ArgumentError("lj_model must be :truncated or :shifted, got :$lj_model"))
    end
    
    rc2 = rc * rc
    β = 1.0 / T
    
    # Compute mixing tables
    σ_mix, ϵ_mix = _compute_mixing_tables(σ_types, ϵ_types)
    
    # For backward compatibility: global σ/ϵ are from first type (or average if multiple)
    σ_global = n_types == 1 ? σ_types[1] : sum(σ_types) / n_types
    ϵ_global = n_types == 1 ? ϵ_types[1] : sum(ϵ_types) / n_types
    
    # Compute LRC if requested (using average σ/ϵ for now, per-type LRC is complex)
    lrc_u_per_particle = 0.0
    lrc_p = 0.0
    if use_lrc
        # For multicomponent, LRC should ideally be per-type, but we use average for now
        # TODO: Implement proper multicomponent LRC
        ρ_avg = 0.0  # Will be computed from system density
        lrc_u_per_particle = 0.0  # Placeholder, computed later from actual density
        lrc_p = 0.0  # Placeholder
    end
    
    # Compute u(rc) for shifted potential (using average σ/ϵ)
    inv_rc2 = 1.0 / (rc * rc)
    σ2_avg = σ_global * σ_global
    invr2 = σ2_avg / (rc * rc)
    invr6 = invr2 * invr2 * invr2
    invr12 = invr6 * invr6
    u_rc = 4.0 * ϵ_global * (invr12 - invr6)
    
    # Store types only if multicomponent (empty for backward compatibility)
    σ_types_stored = n_types == 1 ? Float64[] : σ_types
    ϵ_types_stored = n_types == 1 ? Float64[] : ϵ_types
    
    return LJParams(σ_global, ϵ_global, rc, rc2, β, max_disp, use_lrc,
                    lrc_u_per_particle, lrc_p, lj_model, apply_impulsive_correction, u_rc,
                    n_types, σ_types_stored, ϵ_types_stored, σ_mix, ϵ_mix)
end

"""
    init_fcc(; N::Int=864, ρ::Float64=0.8, T::Float64=1.0, rc::Float64=2.5,
             max_disp::Float64=0.1, seed::Int=1234, use_lrc::Bool=false,
             lj_model::Symbol=:truncated, apply_impulsive_correction::Bool=false,
             types::Union{Vector{Int}, Nothing}=nothing)

Initialize FCC lattice at density ρ and return (params::LJParams, st::LJState).
Requires N divisible by 4 and N/4 to be a perfect cube.
If use_lrc=true, precomputes long-range tail corrections for energy and pressure.
If types is provided, assigns particle types (must be length N, values 1..n_types).
"""
function init_fcc(; N::Int=864, ρ::Float64=0.8, T::Float64=1.0, rc::Float64=2.5,
                  max_disp::Float64=0.1, seed::Int=1234, use_lrc::Bool=false,
                  lj_model::Symbol=:truncated, apply_impulsive_correction::Bool=false,
                  types::Union{Vector{Int}, Nothing}=nothing)
    # Validate lj_model
    if lj_model != :truncated && lj_model != :shifted
        throw(ArgumentError("lj_model must be :truncated or :shifted, got :$lj_model"))
    end
    
    if N % 4 != 0
        throw(ArgumentError("N must be divisible by 4 for FCC lattice, got N=$N"))
    end
    
    n_uc = N ÷ 4  # number of unit cells
    nx = round(Int, cbrt(n_uc))
    if nx * nx * nx != n_uc
        throw(ArgumentError("N/4 must be a perfect cube for FCC lattice, got N=$N, N/4=$n_uc"))
    end
    
    # Compute box length from density
    V = N / ρ
    L = cbrt(V)
    
    # FCC lattice: 4 particles per unit cell at positions (0,0,0), (0.5,0.5,0), (0.5,0,0.5), (0,0.5,0.5)
    # Unit cell spacing
    a = L / nx
    
    # Allocate positions (3 x N)
    pos = zeros(Float64, 3, N)
    
    idx = 1
    @inbounds for k in 0:(nx-1)
        for j in 0:(nx-1)
            for i in 0:(nx-1)
                # Unit cell origin
                x0 = i * a
                y0 = j * a
                z0 = k * a
                
                # 4 particles in unit cell
                pos[1, idx] = x0
                pos[2, idx] = y0
                pos[3, idx] = z0
                idx += 1
                
                pos[1, idx] = x0 + 0.5 * a
                pos[2, idx] = y0 + 0.5 * a
                pos[3, idx] = z0
                idx += 1
                
                pos[1, idx] = x0 + 0.5 * a
                pos[2, idx] = y0
                pos[3, idx] = z0 + 0.5 * a
                idx += 1
                
                pos[1, idx] = x0
                pos[2, idx] = y0 + 0.5 * a
                pos[3, idx] = z0 + 0.5 * a
                idx += 1
            end
        end
    end
    
    # Wrap all positions to [0, L)
    scratch = MVector{3,Float64}(0.0, 0.0, 0.0)
    @inbounds for i in 1:N
        scratch[1] = pos[1, i]
        scratch[2] = pos[2, i]
        scratch[3] = pos[3, i]
        wrap!(scratch, L)
        pos[1, i] = scratch[1]
        pos[2, i] = scratch[2]
        pos[3, i] = scratch[3]
    end
    
    # Compute long-range corrections if requested
    lrc_u_per_particle = 0.0
    lrc_p = 0.0
    if use_lrc
        lrc_u_per_particle = compute_lrc_energy_per_particle(ρ, rc)
        lrc_p = compute_lrc_pressure(ρ, rc)
    end
    
    # Compute u(rc) for shifted potential (even if not using it, for consistency)
    # u(rc) = 4ε[(σ/rc)^12 - (σ/rc)^6], with σ=ε=1
    inv_rc2 = 1.0 / (rc * rc)
    inv_rc6 = inv_rc2 * inv_rc2 * inv_rc2
    inv_rc12 = inv_rc6 * inv_rc6
    u_rc = 4.0 * (inv_rc12 - inv_rc6)  # σ=ε=1
    
    # Default to single type (backward compatibility)
    if types === nothing
        types = fill(1, N)  # All particles are type 1
    else
        @assert length(types) == N "types must have length N"
        n_types_used = maximum(types)
        @assert minimum(types) >= 1 "type IDs must be >= 1"
        # Note: Will create parameters with enough types
    end
    
    # Create parameters (single-component by default, unless types provided)
    # For now, use single-component default (backward compatibility)
    params = LJParams(1.0, 1.0, rc, rc*rc, 1.0/T, max_disp, use_lrc, lrc_u_per_particle, lrc_p,
                      lj_model, apply_impulsive_correction, u_rc)
    
    # Create cell list
    cl = CellList(N, L, rc)
    
    # Initialize state (with types)
    rng = Xoshiro(seed)
    scratch_dr = MVector{3,Float64}(0.0, 0.0, 0.0)
    st = LJState(N, L, pos, copy(types), rng, cl, scratch_dr, 0, 0)
    
    # Rebuild cell list
    rebuild_cells!(st)
    
    return (params, st)
end

"""
    init_simple(; N::Int=108, ρ::Float64=0.8, T::Float64=1.0, rc::Float64=2.5,
                max_disp::Float64=0.1, seed::Int=1234, use_lrc::Bool=false,
                lj_model::Symbol=:truncated, apply_impulsive_correction::Bool=false,
                types::Union{Vector{Int}, Nothing}=nothing)

Initialize a simple cubic grid (or random positions) at density ρ for any N.
Returns (params::LJParams, st::LJState).

Works for any N (not restricted to perfect cubes).
"""
function init_simple(; N::Int=108, ρ::Float64=0.8, T::Float64=1.0, rc::Float64=2.5,
                     max_disp::Float64=0.1, seed::Int=1234, use_lrc::Bool=false,
                     lj_model::Symbol=:truncated, apply_impulsive_correction::Bool=false,
                     types::Union{Vector{Int}, Nothing}=nothing)
    # Validate lj_model
    if lj_model != :truncated && lj_model != :shifted
        throw(ArgumentError("lj_model must be :truncated or :shifted, got :$lj_model"))
    end
    
    # Compute box length from density
    V = N / ρ
    L = cbrt(V)
    
    # Allocate positions (3 x N)
    pos = zeros(Float64, 3, N)
    
    # Try to place particles in a simple cubic grid
    # Find the largest cube that fits N particles
    n_per_side = round(Int, cbrt(N))
    n_grid = n_per_side * n_per_side * n_per_side
    
    rng = Xoshiro(seed)
    
    if n_grid <= N
        # Use grid for first n_grid particles, random for the rest
        spacing = L / n_per_side
        idx = 1
        
        # Place particles on grid
        @inbounds for k in 0:(n_per_side-1)
            for j in 0:(n_per_side-1)
                for i in 0:(n_per_side-1)
                    if idx <= N
                        pos[1, idx] = (i + 0.5) * spacing
                        pos[2, idx] = (j + 0.5) * spacing
                        pos[3, idx] = (k + 0.5) * spacing
                        idx += 1
                    end
                end
            end
        end
        
        # Place remaining particles randomly
        for i in idx:N
            pos[1, i] = rand(rng) * L
            pos[2, i] = rand(rng) * L
            pos[3, i] = rand(rng) * L
        end
    else
        # Just place all particles randomly
        for i in 1:N
            pos[1, i] = rand(rng) * L
            pos[2, i] = rand(rng) * L
            pos[3, i] = rand(rng) * L
        end
    end
    
    # Wrap all positions to [0, L)
    scratch = MVector{3,Float64}(0.0, 0.0, 0.0)
    @inbounds for i in 1:N
        scratch[1] = pos[1, i]
        scratch[2] = pos[2, i]
        scratch[3] = pos[3, i]
        wrap!(scratch, L)
        pos[1, i] = scratch[1]
        pos[2, i] = scratch[2]
        pos[3, i] = scratch[3]
    end
    
    # Compute long-range corrections if requested
    lrc_u_per_particle = 0.0
    lrc_p = 0.0
    if use_lrc
        lrc_u_per_particle = compute_lrc_energy_per_particle(ρ, rc)
        lrc_p = compute_lrc_pressure(ρ, rc)
    end
    
    # Compute u(rc) for shifted potential (even if not using it, for consistency)
    # u(rc) = 4ε[(σ/rc)^12 - (σ/rc)^6], with σ=ε=1
    inv_rc2 = 1.0 / (rc * rc)
    inv_rc6 = inv_rc2 * inv_rc2 * inv_rc2
    inv_rc12 = inv_rc6 * inv_rc6
    u_rc = 4.0 * (inv_rc12 - inv_rc6)  # σ=ε=1
    
    # Default to single type (backward compatibility)
    if types === nothing
        types = fill(1, N)  # All particles are type 1
    else
        @assert length(types) == N "types must have length N"
        n_types_used = maximum(types)
        @assert minimum(types) >= 1 "type IDs must be >= 1"
        # Note: Will create parameters with enough types
    end
    
    # Create parameters (single-component by default, unless types provided)
    # For now, use single-component default (backward compatibility)
    params = LJParams(1.0, 1.0, rc, rc*rc, 1.0/T, max_disp, use_lrc, lrc_u_per_particle, lrc_p,
                      lj_model, apply_impulsive_correction, u_rc)
    
    # Create cell list
    cl = CellList(N, L, rc)
    
    # Initialize state (with types)
    scratch_dr = MVector{3,Float64}(0.0, 0.0, 0.0)
    st = LJState(N, L, pos, copy(types), rng, cl, scratch_dr, 0, 0)
    
    # Rebuild cell list
    rebuild_cells!(st)
    
    return (params, st)
end

"""
    local_energy(i::Int, st::LJState, p::LJParams)::Float64

Compute the local energy for particle i (sum over neighbors within rc).
Must be allocation-free. Uses st.scratch_dr.
Computes cell from actual position (does not rely on cell_of[i] being current).
Uses mixed parameters if multicomponent (type information from st.types).
"""
function local_energy(i::Int, st::LJState, p::LJParams)::Float64
    energy = 0.0
    N = st.N
    L = st.L
    rc2 = p.rc2
    ncell = st.cl.ncell
    pos = st.pos
    types = st.types
    dr = st.scratch_dr
    use_mixed = p.n_types > 1
    
    # Get particle i position and type
    pix = pos[1, i]
    piy = pos[2, i]
    piz = pos[3, i]
    type_i = types[i]
    
    # Compute particle i's current cell from actual position
    x_wrapped = pix - L * floor(pix / L)
    y_wrapped = piy - L * floor(piy / L)
    z_wrapped = piz - L * floor(piz / L)
    i_cell_idx = get_cell(x_wrapped, y_wrapped, z_wrapped, L, ncell)
    
    # Convert to 3D cell indices
    k = ((i_cell_idx - 1) % ncell) + 1
    j = (((i_cell_idx - 1) ÷ ncell) % ncell) + 1
    i_cell = ((i_cell_idx - 1) ÷ (ncell * ncell)) + 1
    
    # Check all 27 neighboring cells (including self)
    @inbounds for di in -1:1
        for dj in -1:1
            for dk in -1:1
                cell_i = ((i_cell - 1 + di + ncell) % ncell) + 1
                cell_j = ((j - 1 + dj + ncell) % ncell) + 1
                cell_k = ((k - 1 + dk + ncell) % ncell) + 1
                
                neighbor_cell = cell_index(cell_i, cell_j, cell_k, ncell)
                
                # Iterate through particles in this cell (linked list)
                # Note: cell list may be slightly stale, but we verify distances
                pj = st.cl.head[neighbor_cell]
                while pj > 0
                    if pj != i
                        # Compute distance vector (no allocation)
                        dr[1] = pos[1, pj] - pix
                        dr[2] = pos[2, pj] - piy
                        dr[3] = pos[3, pj] - piz
                        
                        # Apply minimum image convention
                        minimum_image!(dr, L)
                        
                        r2 = dr[1]*dr[1] + dr[2]*dr[2] + dr[3]*dr[3]
                        
                        if r2 < rc2 && r2 > 0.0
                            type_j = types[pj]
                            # Use mixed parameters for multicomponent
                            if use_mixed
                                energy += lj_pair_u_from_r2_mixed(r2, type_i, type_j, p)
                            else
                                # Single-component backward compatibility
                                energy += lj_potential(r2, p)
                            end
                        end
                    end
                    pj = st.cl.next[pj]
                end
            end
        end
    end
    
    return energy
end

"""
    AdaptiveAcceptanceParams

Mutable structure to hold adaptive acceptance tuning parameters.
"""
mutable struct AdaptiveAcceptanceParams
    max_disp::Float64      # Current max displacement (can be adjusted)
    max_dlnV::Float64      # Current max volume change (can be adjusted)
    target_acceptance::Float64  # Target acceptance rate (default 0.45)
    adjust_every::Int      # Adjust parameters every N sweeps/moves
    particle_accepted::Int
    particle_attempted::Int
    volume_accepted::Int
    volume_attempted::Int
end

function AdaptiveAcceptanceParams(;
    max_disp::Float64=0.1,
    max_dlnV::Float64=0.01,
    target_acceptance::Float64=0.45,
    adjust_every::Int=50
)
    return AdaptiveAcceptanceParams(
        max_disp, max_dlnV, target_acceptance, adjust_every,
        0, 0, 0, 0
    )
end

"""
    reset!(acc::AdaptiveAcceptanceParams)

Reset acceptance counters.
"""
function reset!(acc::AdaptiveAcceptanceParams)
    acc.particle_accepted = 0
    acc.particle_attempted = 0
    acc.volume_accepted = 0
    acc.volume_attempted = 0
    return nothing
end

"""
    adjust_parameters!(acc::AdaptiveAcceptanceParams; min_factor::Float64=0.1, max_factor::Float64=2.0)

Adjust max_disp and max_dlnV based on current acceptance rates to target ~45%.
"""
function adjust_parameters!(acc::AdaptiveAcceptanceParams; min_factor::Float64=0.1, max_factor::Float64=2.0)
    target = acc.target_acceptance
    
    # Adjust max_disp based on particle acceptance
    if acc.particle_attempted > 0
        particle_acc = Float64(acc.particle_accepted) / Float64(acc.particle_attempted)
        if particle_acc > 0.0
            # If acceptance is too high, increase max_disp; if too low, decrease it
            # When acc > target: factor > 1 (increase max_disp)
            # When acc < target: factor < 1 (decrease max_disp)
            # When acc = target: factor = 1 (no change)
            factor = particle_acc / target
            # Clamp factor to prevent extreme changes
            factor = max(min_factor, min(max_factor, factor))
            acc.max_disp *= factor
        end
        # If acceptance is 0, don't adjust (might be initial state or bad starting point)
    end
    
    # Adjust max_dlnV based on volume acceptance
    if acc.volume_attempted > 0
        volume_acc = Float64(acc.volume_accepted) / Float64(acc.volume_attempted)
        if volume_acc > 0.0
            factor = volume_acc / target
            factor = max(min_factor, min(max_factor, factor))
            acc.max_dlnV *= factor
        end
    end
    
    # Reset counters after adjustment
    reset!(acc)
    return nothing
end

"""
    mc_trial!(st::LJState, p::LJParams; max_disp_override::Float64=-1.0)

Perform one Monte Carlo trial move.
Does NOT modify cell list. Assumes cell list will be rebuilt periodically in sweep!.
Returns true if accepted, false if rejected.
Must be allocation-free.
"""
function mc_trial!(st::LJState, p::LJParams; max_disp_override::Float64=-1.0)::Bool
    N = st.N
    L = st.L
    pos = st.pos
    
    # Select random particle
    i = rand(st.rng, 1:N)
    
    # Store old position
    x_old = pos[1, i]
    y_old = pos[2, i]
    z_old = pos[3, i]
    
    # Compute old local energy
    Eold = local_energy(i, st, p)
    
    # Use override if provided, otherwise use p.max_disp
    max_disp = max_disp_override > 0.0 ? max_disp_override : p.max_disp
    
    # Generate trial displacement (cube of size max_disp)
    dx = (rand(st.rng) - 0.5) * 2.0 * max_disp
    dy = (rand(st.rng) - 0.5) * 2.0 * max_disp
    dz = (rand(st.rng) - 0.5) * 2.0 * max_disp
    
    # Apply trial move
    @inbounds begin
        pos[1, i] = x_old + dx
        pos[2, i] = y_old + dy
        pos[3, i] = z_old + dz
    end
    
    # Wrap position
    dr = st.scratch_dr
    @inbounds begin
        dr[1] = pos[1, i]
        dr[2] = pos[2, i]
        dr[3] = pos[3, i]
    end
    wrap!(dr, L)
    @inbounds begin
        pos[1, i] = dr[1]
        pos[2, i] = dr[2]
        pos[3, i] = dr[3]
    end
    
    # Compute new local energy (cell list may be stale but positions are current)
    Enew = local_energy(i, st, p)
    
    # Metropolis acceptance criterion
    ΔE = Enew - Eold
    accepted = false
    if ΔE <= 0.0 || rand(st.rng) < exp(-p.β * ΔE)
        accepted = true
    else
        # Reject: restore old position (cell list unchanged, so still valid)
        @inbounds begin
            pos[1, i] = x_old
            pos[2, i] = y_old
            pos[3, i] = z_old
        end
    end
    
    return accepted
end

"""
    sweep!(st::LJState, p::LJParams; rebuild_every::Int=-1, max_disp_override::Float64=-1.0, 
          acc_params::Union{AdaptiveAcceptanceParams, Nothing}=nothing)::Float64

Perform N trial moves (one sweep).
Returns acceptance ratio for that sweep.
Rebuilds cell list at start and every rebuild_every trials (default: rebuild_every = st.N, i.e. once per sweep).
Keep allocation-free inside the per-trial loop.

If acc_params is provided, tracks acceptance and can adjust max_disp adaptively.
"""
function sweep!(st::LJState, p::LJParams; rebuild_every::Int=-1, max_disp_override::Float64=-1.0,
                acc_params::Union{AdaptiveAcceptanceParams, Nothing}=nothing)::Float64
    N = st.N
    n_accepted = 0
    
    # Use adaptive max_disp if provided
    current_max_disp = max_disp_override > 0.0 ? max_disp_override : 
                       (acc_params !== nothing ? acc_params.max_disp : p.max_disp)
    
    # Default: rebuild once per sweep (rebuild_every = N)
    if rebuild_every == -1
        rebuild_every = N
    end
    
    # Rebuild cell list at start of sweep
    rebuild_cells!(st)
    
    @inbounds for trial in 1:N
        accepted = mc_trial!(st, p; max_disp_override=current_max_disp)
        if accepted
            n_accepted += 1
            st.accepted += 1
        end
        st.attempted += 1
        
        # Track acceptance for adaptive tuning
        if acc_params !== nothing
            if accepted
                acc_params.particle_accepted += 1
            end
            acc_params.particle_attempted += 1
        end
        
        # Rebuild cells periodically if requested
        if trial % rebuild_every == 0 && trial < N
            rebuild_cells!(st)
        end
    end
    
    return Float64(n_accepted) / Float64(N)
end

# total_energy, total_virial, and pressure moved to Observables.jl

"""
    volume_trial!(st::LJState, p::LJParams; max_dlnV::Float64=0.01, Pext::Float64=1.0)::Bool

Perform one isotropic volume trial move for NPT Monte Carlo.
Returns true if accepted, false if rejected.
On reject, restores old positions and L.
"""
function volume_trial!(st::LJState, p::LJParams; max_dlnV::Float64=0.01, Pext::Float64=1.0)::Bool
    N = st.N
    L_old = st.L
    V_old = L_old * L_old * L_old
    lnV_old = log(V_old)
    pos = st.pos
    
    # Store old positions
    pos_old = copy(pos)
    
    # Compute old total energy
    U_old = total_energy(st, p)
    
    # Propose new volume: lnV' = lnV + (rand() - 0.5) * 2 * max_dlnV
    dlnV = (rand(st.rng) - 0.5) * 2.0 * max_dlnV
    lnV_new = lnV_old + dlnV
    V_new = exp(lnV_new)
    L_new = cbrt(V_new)
    scale = L_new / L_old
    
    # Scale all positions by L_new/L_old and wrap
    @inbounds for i in 1:N
        pos[1, i] = pos[1, i] * scale
        pos[2, i] = pos[2, i] * scale
        pos[3, i] = pos[3, i] * scale
    end
    
    # Wrap all positions to [0, L_new)
    scratch = st.scratch_dr
    @inbounds for i in 1:N
        scratch[1] = pos[1, i]
        scratch[2] = pos[2, i]
        scratch[3] = pos[3, i]
        wrap!(scratch, L_new)
        pos[1, i] = scratch[1]
        pos[2, i] = scratch[2]
        pos[3, i] = scratch[3]
    end
    
    # Update box length
    st.L = L_new
    
    # Compute new total energy
    U_new = total_energy(st, p)
    
    # Metropolis acceptance criterion for NPT:
    # acc = exp[-β(ΔU + Pext*(V' - V)) + (N+1)*ln(V'/V)]
    # N from scaling the coordinates (V^N) plus 1 because the trial is uniform in ln V, not V
    # (dV = V dlnV); Frenkel & Smit, Sec. 5.4.
    ΔU = U_new - U_old
    ΔV = V_new - V_old
    β = p.β
    log_acc = -β * (ΔU + Pext * ΔV) + (N + 1) * (lnV_new - lnV_old)
    
    accepted = false
    if log_acc >= 0.0 || rand(st.rng) < exp(log_acc)
        accepted = true
        # Update cell list for new box size (recreate with new L)
        st.cl = CellList(N, L_new, st.cl.rc)
        rebuild_cells!(st)
    else
        # Reject: restore old positions and L
        copyto!(pos, pos_old)
        st.L = L_old
    end
    
    return accepted
end

"""
    run_npt!(st::LJState, p::LJParams; nsweeps::Int=1000, Pext::Float64=1.0,
             max_disp::Float64=-1.0, max_dlnV::Float64=0.01, vol_move_every::Int=10,
             adaptive::Bool=true, target_acceptance::Float64=0.45, adjust_every::Int=50)

Run NPT Monte Carlo simulation.
Runs NVT sweeps and attempts one volume move every vol_move_every sweeps.
Returns (particle_acceptance, volume_acceptance, densities, energies).

If adaptive=true, adjusts max_disp and max_dlnV to maintain target_acceptance (default 0.45).
"""
function run_npt!(
    st::LJState,
    p::LJParams;
    nsweeps::Int=1000,
    Pext::Float64=1.0,
    max_disp::Float64=-1.0,
    max_dlnV::Float64=0.01,
    vol_move_every::Int=10,
    adaptive::Bool=true,
    target_acceptance::Float64=0.45,
    adjust_every::Int=50
)
    if max_disp < 0.0
        max_disp = p.max_disp
    end
    
    # Initialize adaptive parameters if requested
    acc_params = adaptive ? AdaptiveAcceptanceParams(
        max_disp=max_disp,
        max_dlnV=max_dlnV,
        target_acceptance=target_acceptance,
        adjust_every=adjust_every
    ) : nothing
    
    # Track acceptance (for return value)
    particle_accepted = 0
    particle_attempted = 0
    volume_accepted = 0
    volume_attempted = 0
    
    # Track observables
    densities = Float64[]
    energies = Float64[]
    N = st.N
    
    for sweep_idx in 1:nsweeps
        # Use adaptive max_disp if enabled
        current_max_disp = acc_params !== nothing ? acc_params.max_disp : max_disp
        
        # NVT sweep
        sweep_acc = sweep!(st, p; max_disp_override=current_max_disp, acc_params=acc_params)
        particle_accepted += Int(round(sweep_acc * N))
        particle_attempted += N
        
        # Volume move every vol_move_every sweeps
        if sweep_idx % vol_move_every == 0
            current_max_dlnV = acc_params !== nothing ? acc_params.max_dlnV : max_dlnV
            vol_acc = volume_trial!(st, p; max_dlnV=current_max_dlnV, Pext=Pext)
            if vol_acc
                volume_accepted += 1
                if acc_params !== nothing
                    acc_params.volume_accepted += 1
                end
            end
            volume_attempted += 1
            if acc_params !== nothing
                acc_params.volume_attempted += 1
            end
            
            # Sample observables after volume move
            ρ = N / (st.L * st.L * st.L)
            E = total_energy(st, p)
            push!(densities, ρ)
            push!(energies, E)
        end
        
        # Adjust parameters adaptively if enabled
        if acc_params !== nothing && sweep_idx % adjust_every == 0 && sweep_idx > 0
            adjust_parameters!(acc_params)
        end
    end
    
    particle_acceptance = particle_attempted > 0 ? Float64(particle_accepted) / Float64(particle_attempted) : 0.0
    volume_acceptance = volume_attempted > 0 ? Float64(volume_accepted) / Float64(volume_attempted) : 0.0
    
    return (particle_acceptance, volume_acceptance, densities, energies)
end
