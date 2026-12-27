"""
Pressure identities of the atom-only LJ code, in a box with rc ≤ L/2:
 - shifted LJ: the virial pressure is -∂U/∂V, configuration by configuration, with no cutoff term;
 - truncated LJ: the free-energy (volume perturbation) pressure is virial + impulsive term
   (Frenkel & Smit, Eq. 3.2.8);
 - NPT volume moves (MC and MD barostat) sample V^N exp(-βPV): for an ideal gas ⟨V⟩ = (N+1)T/P.
"""

using Test
using MolSim

# Mean and standard error from non-overlapping blocks
function block_mean_se(x::Vector{Float64}; nblocks::Int=20)
    k = length(x) ÷ nblocks
    b = [sum(@view x[(i-1)*k+1:i*k]) / k for i in 1:nblocks]
    m = sum(b) / nblocks
    return m, sqrt(sum(abs2, b .- m) / (nblocks - 1) / nblocks)
end

# Energies of the configuration of `st` scaled to V(1+e) and V(1-e); `st` is left unchanged
function scaled_energies(st, p, e::Float64)
    pos0 = copy(st.pos); L0 = st.L
    U = map((1, -1)) do sg
        c = cbrt(1 + sg * e)
        st.pos .= pos0 .* c; st.L = L0 * c
        st.cl = MolSim.MC.CellList(st.N, st.L, st.cl.rc); MolSim.MC.rebuild_cells!(st)
        MolSim.MC.total_energy(st, p)
    end
    st.pos .= pos0; st.L = L0
    st.cl = MolSim.MC.CellList(st.N, L0, st.cl.rc); MolSim.MC.rebuild_cells!(st)
    return U
end

@testset "Impulsive term: LJ value of Frenkel & Smit Eq. 3.2.8" begin
    ρ, rc = 0.5, 2.5
    u_rc = 4 * (rc^-12 - rc^-6)
    @test MolSim.MC.impulsive_pressure(ρ, rc, u_rc, 1.0) ≈ (8π / 3) * ρ^2 * (rc^-9 - rc^-3) rtol=1e-12
    @test MolSim.MC.impulsive_pressure(ρ, rc, u_rc, 1.0) < 0
end

@testset "Shifted LJ: P_virial = ρT - ∂U/∂V, impulse flag has no effect" begin
    T = 2.0; rc = 1.7
    p, st = MolSim.MC.init_fcc(N=108, ρ=0.5, T=T, rc=rc, max_disp=0.2, seed=54321,
                               lj_model=:shifted, apply_impulsive_correction=false)
    pf, _ = MolSim.MC.init_fcc(N=108, ρ=0.5, T=T, rc=rc, max_disp=0.2, seed=54321,
                               lj_model=:shifted, apply_impulsive_correction=true)
    for _ in 1:200; MolSim.MC.sweep!(st, p); end
    e = 1e-6
    for _ in 1:20
        for _ in 1:5; MolSim.MC.sweep!(st, p); end
        V = st.L^3
        Up, Um = scaled_energies(st, p, e)
        P = MolSim.MC.pressure(st, p, T)
        @test P ≈ st.N * T / V - (Up - Um) / (2e * V) atol=1e-4
        @test MolSim.MC.pressure(st, pf, T) == P
    end
end

@testset "Truncated LJ: P_FEP = P_virial + impulse" begin
    T = 2.0; rc = 1.7; N = 108; e = 1e-3
    p, st = MolSim.MC.init_fcc(N=N, ρ=0.5, T=T, rc=rc, max_disp=0.2, seed=12345,
                               lj_model=:truncated, apply_impulsive_correction=true)
    for _ in 1:500; MolSim.MC.sweep!(st, p); end
    V = st.L^3
    Pvir = Float64[]; Pcor = Float64[]; xp = Float64[]; xm = Float64[]
    for _ in 1:4000
        MolSim.MC.sweep!(st, p)
        a, b = MolSim.MC.pressure_virial_corrected(st, p, T)
        push!(Pvir, a); push!(Pcor, b)
        U0 = MolSim.MC.total_energy(st, p)
        Up, Um = scaled_energies(st, p, e)
        push!(xp, exp(-(Up - U0) / T)); push!(xm, exp(-(Um - U0) / T))
    end
    @test MolSim.MC.pressure(st, p, T) ≈ Pcor[end] rtol=1e-12
    # linearize each ln⟨x⟩ about its mean so that the paired difference can be blocked
    mp, mm = sum(xp) / length(xp), sum(xm) / length(xm)
    Pfep = N * T / V .+ T .* ((log(mp) .+ (xp .- mp) ./ mp) .- (log(mm) .+ (xm .- mm) ./ mm)) ./ (2e * V)
    d, se = block_mean_se(Pfep .- Pcor)
    d0, se0 = block_mean_se(Pfep .- Pvir)
    @info "truncated LJ, rc=1.7" P_FEP_minus_corrected=(d, se) P_FEP_minus_virial=(d0, se0)
    @test abs(d) < 3se
    @test d0 < -5se0          # the uncorrected virial is too high, so the term is negative
end

@testset "NPT weight: ideal gas ⟨V⟩ = (N+1)T/P" begin
    N = 4; T = 1.0; P = 0.01                     # small N: exponent N instead of N+1 is 20% low
    ideal = MolSim.MC.LJParams(1.0, 0.0, 1.0, 1.0, 1 / T, 0.1, false, 0.0, 0.0, :truncated, false, 0.0)
    V_exact = (N + 1) * T / P

    _, st = MolSim.MC.init_fcc(N=N, ρ=N / V_exact, T=T, rc=1.0, seed=7)
    V = [(MolSim.MC.volume_trial!(st, ideal; max_dlnV=1.0, Pext=P); st.L^3) for _ in 1:40_000]
    m, se = block_mean_se(V)
    @info "ideal gas NPT, MC" V=m se V_exact
    @test abs(m - V_exact) < 3se
    @test se < 0.03 * V_exact                    # resolves the 20% error of the wrong weight

    md = MolSim.MC.init_md_state(copy(st.pos), T, st.rng); md.L = st.L
    V = [(MolSim.MC.volume_trial_md!(md, ideal, T, P, 1.0, md.rng); fill!(md.vel, 0.0); md.L^3) for _ in 1:40_000]
    m, se = block_mean_se(V)
    @info "ideal gas NPT, MD barostat" V=m se V_exact
    @test abs(m - V_exact) < 3se
    @test se < 0.03 * V_exact
end
