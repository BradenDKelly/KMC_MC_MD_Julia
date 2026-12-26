"""
Slow NVT ↔ NPT consistency of the atom-only LJ code (enable with MOLSIM_SLOW_TESTS=1).
NPT at P* = the NVT virial pressure must return ⟨P_virial⟩ = P* (an identity of the V^N exp(-βPV)
weight at any N) and the NVT density. Shifted LJ, rc ≤ L/2, block errors; the error of P* enters
through the NPT fluctuation formulas ∂⟨x⟩/∂P = -β cov(x, V).
"""

using Test
using MolSim

function npt_block_mean_se(x::Vector{Float64}; nblocks::Int=40)
    k = length(x) ÷ nblocks
    b = [sum(@view x[(i-1)*k+1:i*k]) / k for i in 1:nblocks]
    m = sum(b) / nblocks
    return m, sqrt(sum(abs2, b .- m) / (nblocks - 1) / nblocks)
end

@testset "NPT-NVT consistency (shifted LJ) [SLOW]" begin
    N = 256; ρ = 0.5; T = 2.0; rc = 2.5; nsweeps = 20_000
    new(seed) = MolSim.MC.init_fcc(N=N, ρ=ρ, T=T, rc=rc, max_disp=0.25, seed=seed, lj_model=:shifted)

    p, st = new(11111)
    @test rc <= st.L / 2
    for _ in 1:2000; MolSim.MC.sweep!(st, p); end
    P_nvt = [(MolSim.MC.sweep!(st, p); MolSim.MC.pressure(st, p, T)) for _ in 1:nsweeps]
    P0, seP0 = npt_block_mean_se(P_nvt)

    p, st = new(22222)
    dens = Float64[]; pres = Float64[]; vol = Float64[]
    for s in 1:nsweeps+2000
        MolSim.MC.sweep!(st, p)
        MolSim.MC.volume_trial!(st, p; max_dlnV=0.05, Pext=P0)
        s > 2000 || continue
        V = st.L^3
        push!(vol, V); push!(dens, N / V); push!(pres, MolSim.MC.pressure(st, p, T))
    end
    r, ser = npt_block_mean_se(dens)
    P1, seP1 = npt_block_mean_se(pres)
    mV = sum(vol) / length(vol)
    drdP = -sum((dens .- r) .* (vol .- mV)) / length(vol) / T
    se_r = hypot(ser, drdP * seP0)
    @info "NPT-NVT, shifted LJ" P_NVT=(P0, seP0) P_NPT=(P1, seP1) ρ_NPT=(r, ser) se_ρ_total=se_r
    @test abs(P1 - P0) < 3seP1               # P0 is the imposed pressure here, so it has no error
    @test abs(r - ρ) < 3se_r
end
