# NPT eKMC with rejection-free local moves of every molecule (SolventLocalMoves). A volume move rescales all COMs, so
# every stored candidate energy must be rebuilt: the candidates are checked against the brute-force energy difference
# (LJ, Ewald, SPME), and ρ, U, P against Metropolis NPT on the rigid LJ diatomic fluid.
using Test, Random
using MolSim
const MCn = MolSim.MC

npt_within3σ(a, ea, b, eb) = abs(a - b) <= 3 * sqrt(ea^2 + eb^2)

"Largest |stored candidate ΔE − brute-force total-energy difference| over the first `nm` movers."
function npt_candidate_error(S, ek, sys, ff, nm)
    U0 = MCn.total_energy(sys, ff); err = 0.0
    for ii in 1:nm, j in eachindex(S.kinds)
        i = S.mols[ii]
        stored = S.cu[j, ii] + S.cr_u[j, ii] - ek.phi[i]
        MCn._slm_save!(S, sys, i); MCn._slm_place!(S, sys, i, ii, j)
        ΔU = MCn.total_energy(sys, ff) - U0
        MCn._slm_restore!(S, sys, i)
        err = max(err, abs(stored - ΔU))
    end
    MCn.total_energy(sys, ff)                                    # reciprocal state back at the current pose
    return err, abs(U0)
end

function npt_diatomic(N, ρ, T, seed)
    sites = zeros(3, 2); sites[1, 1] = -0.3; sites[1, 2] = 0.3
    tmpl = MCn.RigidTemplate("LJ2", sites, [1, 1], [0.0, 0.0], [1.0, 1.0])
    # cut-and-shifted, no tail: the virial pressure is exact, so <P> = P* in Metropolis NPT too
    ff = MCn.SiteForceField([1.0], [1.0]; rc=2.5, coulomb=:none, shift_lj=true, use_lrc=false)
    sys = MCn.RigidSystem([tmpl], fill(1, N), cbrt(N / ρ), 1 / T, Xoshiro(seed)); MCn.random_rigid_system!(sys, ff)
    return ff, sys
end

@testset "NPT eKMC + local moves: candidate energies are current after volume moves" begin
    ff, sys = npt_diatomic(32, 0.3, 2.5, 9)
    systems = Any[("LJ diatomic", sys, ff)]
    α = MCn.ewald_alpha_for(4.5, 1e-5)
    m = MCn.spce_model(; α_per_angstrom=α, rc_angstrom=4.5, coulomb=:ewald)
    for (name, attach!) in (("SPC/E Ewald", (s, f) -> MCn.attach_ewald!(s, f; rtol=1e-5, precision=:double)),
                            ("SPC/E SPME", (s, f) -> MCn.attach_pme!(s, f; K=16, order=4)))
        s = MCn.RigidSystem([m.template], fill(1, 30), cbrt(30 / 0.0334) / m.σ_angstrom, m.ϵ_kelvin / 300.0, Xoshiro(4))
        MCn.random_rigid_system!(s, m.ff); MCn.minimize_rigid!(s, m.ff; nsteps=200); attach!(s, m.ff)
        push!(systems, (name, s, m.ff))
    end
    for (name, s, f) in systems
        @testset "$name" begin
            V0 = s.L^3
            r = MCn.init_rigid_ekmc_run(s, f; events=400, sample_every=1, block_events=100, Pext=0.5, max_dV=0.03 * V0,
                                        vol_every_events=20, vol_equil_moves=5, local_solvent=true,
                                        solvent_nu=MCn.estimate_relocation_rate(deepcopy(s), f; events=200) / s.n_mol,
                                        mc_δ=0.1, mc_δθ=0.3)
            # stop on an event with a volume move: the candidates then come straight from the post-move rebuild
            MCn.advance_rigid_ekmc!(r, s, f; until=400)
            @test r.vol_moves == 20 && s.L^3 != V0
            err, scale = npt_candidate_error(r.slmoves, r.ek, s, f, 6)
            @test err <= 1e-9 * max(1.0, scale)
            @test MCn.slm_check!(r.slmoves, s, f) <= 1e-9 * max(1.0, scale)
        end
    end
end

@testset "Rigid LJ diatomic NPT: Metropolis MC vs eKMC + local moves (ρ, U, P, Eq. A.132 μ)" begin
    # state point and MC settings of the stock NPT test in test_rigid_molecules.jl
    N = 32; T = 4.0; Pext = 1.0
    ff, sys = npt_diatomic(N, 0.3, T, 3)
    st = MCn.RigidMCStats()
    for _ in 1:600
        for _ in 1:N
            MCn.mc_translate!(sys, ff, rand(sys.rng, 1:N), 0.2, st); MCn.mc_rotate!(sys, ff, rand(sys.rng, 1:N), 0.5, st)
        end
        MCn.mc_volume_trial!(sys, ff, Pext, 0.1, st; U_current=MCn.total_energy(sys, ff))
    end
    mc = MCn.run_rigid_mc!(deepcopy(sys), ff; sweeps=4000, δ=0.2, δθ=0.5, Pext=Pext, max_dlnV=0.1, vol_every=1,
                           sample_every=1, block_size=100, widom_template=1, widom_per_sample=50)
    ν = MCn.estimate_relocation_rate(deepcopy(sys), ff; events=20_000) / N
    events = 1_500_000; veq = 200; every = 10 * N; burn = veq * every + events ÷ 5
    ek = @test_logs min_level=Base.CoreLogging.Warn MCn.run_rigid_ekmc!(sys, ff; events=events, Pext=Pext, max_dV=0.05 * sys.L^3,
            vol_every_events=every, vol_equil_moves=veq, burnin_events=burn, sample_every=10,
            block_events=(events - burn) ÷ 25, debug_check_every=events ÷ 10, local_solvent=true, solvent_nu=ν,
            mc_δ=0.2, mc_δθ=0.5)
    M(x) = MCn.mean(x); E(x) = MCn.stderr(x)
    μ_mc, eμ_mc = -T * log(M(mc.widomV) / M(mc.V)), T * E(mc.widomV) / M(mc.widomV)
    μ_ek = T * log(M(ek.RNV) * M(ek.V)); eμ_ek = T * sqrt((E(ek.RNV) / M(ek.RNV))^2 + (E(ek.V) / M(ek.V))^2)
    @info "LJ diatomic NPT + local moves" M(mc.rho) E(mc.rho) M(ek.rho) M(mc.U) E(mc.U) M(ek.U) E(ek.U) M(ek.P) E(ek.P) E(mc.P) μ_mc eμ_mc μ_ek eμ_ek ek.slmoves.n_move ek.relocations
    @test sum(ek.slmoves.n_move) > events ÷ 10 && ek.relocations > events ÷ 10
    @test abs(M(ek.P) - Pext) <= 3 * E(mc.P)                     # controller residual, as in the stock NPT test
    @test npt_within3σ(M(mc.rho), E(mc.rho), M(ek.rho), E(ek.rho))
    @test npt_within3σ(M(mc.U), E(mc.U), M(ek.U), E(ek.U))
    @test npt_within3σ(μ_mc, eμ_mc, μ_ek, eμ_ek)
end
