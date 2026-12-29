#=
SPC/E water at 300 K and 1 bar, N = 500: Metropolis NPT vs NPT eKMC with the production moves (relocations +
rejection-free local moves of every water, SolventLocalMoves; volume control by the Newton + Robbins–Monro rule).
Model of the solute runs: site cut-off 10 Å, 100 kT overlap cap, LJ truncated with tail correction.

Pressure route: the Metropolis chain samples the truncated (unshifted) LJ with U_tail(V), whose pressure is
P_vir + P_impulsive + U_tail/V. With g(r_c) = 1, P_impulsive + U_tail/V = the virial-route tail (Allen & Tildesley Eq. 2.137), so the
eKMC controller must use tail_route = :virial (the GROMACS DispCorr = EnerPres convention). The Metropolis <P> printed
below with the same route is the check: it must equal P_ext.

Usage: julia -t n --project=. dev/water_npt.jl prep coulomb seed outdir
       julia -t n --project=. dev/water_npt.jl mc|local coulomb seed outdir amount wall_seconds
  coulomb = rf | ewald | pme;  amount = production sweeps (mc) or events (local)
Continues from its checkpoint; exits 0 with "DONE" when complete, or after wall_seconds with the state saved.
Env: NPT_N (500), NPT_PREP_NVT (1000 sweeps), NPT_PREP_NPT (3000 sweeps), NPT_VOL_EVERY (events, 5000), NPT_VOL_EQUIL (500 moves).
=#
using MolSim, Random, Printf, Dates, Serialization, StaticArrays
# NPT_DEVICE=cuda (local mode): pair rows, candidate bank and, with PME, the mesh gathers on the GPU (environment with CUDA);
# output and checkpoint get the suffix _cuda. Device state is never serialized: detached around checkpoints.
const NPT_DEVICE = Symbol(get(ENV, "NPT_DEVICE", "none"))
NPT_DEVICE in (:none, :cpu, :cuda) || error("NPT_DEVICE must be none, cpu or cuda")
NPT_DEVICE === :cuda && @eval using CUDA
const MCm = MolSim.MC

mode = ARGS[1]; elec = Symbol(ARGS[2]); seed = parse(Int, ARGS[3]); outdir = ARGS[4]
mode in ("prep", "mc", "local") || error("mode must be prep, mc or local")
elec in (:rf, :ewald, :pme) || error("coulomb must be rf, ewald or pme")
envint(k, d) = parse(Int, get(ENV, k, string(d)))
mkpath(outdir)
T_K = 300.0; P_bar = 1.0; N = envint("NPT_N", 500)
coulomb = elec === :pme ? :ewald : elec
αkw = coulomb === :ewald ? (; α_per_angstrom=MCm.solute_alpha(:ewald, nothing)) : (;)
m = MCm.spce_solute_model(:methanol_flex; rc_angstrom=10.0, cutoff=:site, coulomb=coulomb, epsilon_rf=Inf, αkw...)
ff = first(MCm.kT_overlap_cap(m.ff, m.templates, T_K / m.ϵ_kelvin; U_kT=100.0))
T = T_K / m.ϵ_kelvin; β = 1 / T
kB = 1.3806488e-23; NA = 6.02214129e23
kJ = m.ϵ_kelvin * kB * NA / 1000
P_unit = m.ϵ_kelvin * kB / (m.σ_angstrom * 1e-10)^3                       # Pa per reduced pressure
atm = P_unit / 101325.0; Pext = P_bar * 1e5 / P_unit
gcm3 = 18.0153 / NA / (m.σ_angstrom * 1e-8)^3
δ = 0.3 / m.σ_angstrom; δθ = 0.3; dlnV = 0.02
save(f, x) = (open(io -> serialize(io, x), f * ".tmp", "w"); mv(f * ".tmp", f; force=true))
attach!(s) = elec === :ewald ? MCm.attach_ewald!(s, ff; rtol=1e-5) :
             elec === :pme ? MCm.attach_pme!(s, ff; rtol=1e-5, spacing=1.2 / m.σ_angstrom, order=4) : nothing
base = "N$(N)_$(elec)_seed$(seed)"
startfile = joinpath(outdir, "start_$(base).jls")

if mode == "prep"
    isfile(startfile) && (println("prep: $startfile exists"); exit(0))
    sys = MCm.RigidSystem(m.templates, fill(1, N), cbrt(N * gcm3), β, Xoshiro(seed))     # 1.000 g/cm³
    MCm.random_rigid_system!(sys, ff); MCm.minimize_rigid!(sys, ff; nsteps=500); attach!(sys)
    t0 = time()
    MCm.run_rigid_mc!(sys, ff; sweeps=envint("NPT_PREP_NVT", 1000), δ=δ, δθ=δθ, sample_every=100)
    r = MCm.run_rigid_mc!(sys, ff; sweeps=envint("NPT_PREP_NPT", 3000), δ=δ, δθ=δθ, Pext=Pext, max_dlnV=dlnV, sample_every=10,
                          block_size=max(1, envint("NPT_PREP_NPT", 3000) ÷ 100))
    save(startfile, sys)
    @printf("prep %s: %.0f s, rho blocks (g/cm3): %s\n", base, time() - t0, join(round.(r.rho.block_means .* gcm3; digits=4), " "))
    exit(0)
end

amount = parse(Int, ARGS[5]); wall = parse(Float64, ARGS[6]); t_start = time()
mode == "local" || NPT_DEVICE === :none || error("NPT_DEVICE is for local mode")
sfx = NPT_DEVICE === :none ? "" : "_$(NPT_DEVICE)"
ck = joinpath(outdir, "$(mode)_$(base)$(sfx).jls"); out = joinpath(outdir, "$(mode)_$(base)$(sfx).txt")
isfile(ck * ".final") && (println("DONE (already complete)"); exit(0))
elapsed() = time() - t_start
se(x) = sqrt(sum(abs2, x .- sum(x) / length(x)) / (length(x) - 1) / length(x))
io = open(out, "a")
println(io, "# $(Dates.now()) host=$(gethostname()) threads=$(Threads.nthreads()) mode=$mode coulomb=$elec seed=$seed amount=$amount tail_route=virial")
flush(io)

if mode == "mc"
    # one block per run_rigid_mc! call: the chain state between calls is only `sys`, so blocks can be checkpointed
    nblk = 50; per = amount ÷ nblk
    if isfile(ck)
        sys, B, cpu = open(deserialize, ck)
    else
        sys = open(deserialize, startfile); sys.rng = Xoshiro(1000seed + 1); B = NTuple{4,Float64}[]; cpu = 0.0
    end
    constE = MCm.wolf_constant_energy(sys, ff)
    while length(B) < nblk && elapsed() + (isempty(B) ? 0.0 : 1.2 * cpu / length(B)) < wall
        t0 = time()
        blk = MCm.run_rigid_mc!(sys, ff; sweeps=per, δ=δ, δθ=δθ, Pext=Pext, max_dlnV=dlnV, sample_every=5, block_size=per ÷ 5, tail_route=:virial)
        push!(B, ((blk.U.block_means[1] + constE / N) * kJ, blk.P.block_means[1] * atm, blk.rho.block_means[1] * gcm3, blk.stats.vol_acc / blk.stats.vol_att))
        global cpu += time() - t0
        save(ck, (sys, B, cpu))
        @printf(io, "# block %d/%d  %d sweeps  cpu %.0f s  U %.3f  P %.0f atm  rho %.4f  acc_v %.2f\n", length(B), nblk, per, cpu, B[end]...); flush(io)
    end
    if length(B) == nblk
        U, P, ρ = (getindex.(B, k) for k in 1:3)
        @printf(io, "RESULT NPT mc %s seed=%d sweeps=%d cpu_s=%.0f  rho=%.5f ± %.5f g/cm3  U/N=%.4f ± %.4f kJ/mol  P=%.1f ± %.1f atm (target %.2f)\n",
                elec, seed, amount, cpu, sum(ρ) / nblk, se(ρ), sum(U) / nblk, se(U), sum(P) / nblk, se(P), Pext * atm)
        mv(ck, ck * ".final"; force=true)
    end
else
    every = envint("NPT_VOL_EVERY", 5000); veq = envint("NPT_VOL_EQUIL", 500)
    burn = veq * every + amount ÷ 10
    burn < amount ÷ 2 || error("burn-in ($burn events) exceeds half of the run ($amount)")
    if isfile(ck)
        sys, r, cpu = open(deserialize, ck)
    else
        sys = open(deserialize, startfile); sys.rng = Xoshiro(1000seed + 3); cpu = 0.0
        r = MCm.init_rigid_ekmc_run(sys, ff; events=amount, sample_every=10, block_events=(amount - burn) ÷ 25, Pext=Pext,
                                    max_dV=dlnV * sys.L^3, vol_every_events=every, vol_equil_moves=veq, burnin_events=burn,
                                    tail_route=:virial, mc_δ=δ, mc_δθ=δθ, local_solvent=true, solvent_nu=exp(β * (-29.5 / kJ)),
                                    debug_check_every=1_000_000)
    end
    constE = MCm.wolf_constant_energy(sys, ff)
    function dev_attach!()
        NPT_DEVICE === :none && return nothing
        S = r.slmoves
        MCm.attach_device_pairs!(sys, ff; backend=NPT_DEVICE, precision=:double, max_poses=length(S.kinds) * length(S.mols) + 1)
        sys.recip isa MCm.PMERecip && MCm.pme_attach_device!(sys.recip, sys; backend=NPT_DEVICE)
        MCm.slm_attach_device!(S, sys, ff)
        return nothing
    end
    function dev_detach!()
        sys.dev = nothing; r.slmoves.dbase = 0
        r.slmoves.crP === nothing || (r.slmoves.crP.dev = nothing)
        sys.recip isa MCm.PMERecip && (sys.recip.dev = nothing; sys.recip.backend = :cpu)
        return nothing
    end
    dev_attach!()
    while r.ev < amount && elapsed() < wall
        t0 = time(); e0 = r.ev
        MCm.advance_rigid_ekmc!(r, sys, ff; wall_seconds=min(1800.0, wall - elapsed()))
        dt = time() - t0; global cpu += dt
        dev_detach!(); save(ck, (sys, r, cpu)); r.ev < amount && dev_attach!()
        @printf(io, "# checkpoint ev %d of %d  cpu %.0f s  %.0f ev/s  vol_moves %d  rho now %.4f\n", r.ev, amount, cpu, (r.ev - e0) / dt, r.vol_moves, N / sys.L^3 * gcm3); flush(io)
    end
    if r.ev >= amount
        q = MCm.rigid_ekmc_results(r); M = MCm.ratio_mean; E = MCm.ratio_jackknife_stderr
        eμ = T * sqrt((E(q.RNV) / M(q.RNV))^2 + (E(q.V) / M(q.V))^2) * kJ
        # raw μ (interaction part); E_const and tail are added in the analysis exactly as for the NVT runs (JOURNAL 116)
        @printf(io, "RESULT NPT local %s seed=%d events=%d cpu_s=%.0f  rho=%.5f ± %.5f g/cm3  U/N=%.4f ± %.4f kJ/mol  P=%.1f ± %.1f atm (target %.2f)  mu_A132_raw=%.3f ± %.3f kJ/mol  vol_moves=%d relocations=%d local=%d\n",
                elec, seed, amount, cpu, M(q.rho) * gcm3, E(q.rho) * gcm3, (M(q.U) + constE / N) * kJ, E(q.U) * kJ, M(q.P) * atm, E(q.P) * atm,
                Pext * atm, T * log(M(q.RNV) * M(q.V)) * kJ, eμ, r.vol_moves, r.n_reloc, sum(r.slmoves.n_move))
        println(io, "# rho blocks: ", join(round.(q.rho.block_means .* gcm3; digits=4), " "))
        println(io, "# P blocks (atm): ", join(round.(q.P.block_means .* atm; digits=0), " "))
        mv(ck, ck * ".final"; force=true)
    end
end
close(io)
