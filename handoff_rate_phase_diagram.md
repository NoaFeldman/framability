# Handoff: simulability phase diagrams from kinks of the framability rate

Written 2026-12-17 at the end of the Rydberg-chain chat. Its goal now applies to other models.

## Goal

Make a "simulability phase diagram" of a model: the lines in parameter space
where the optimised framability rate mu*(L) changes sharply (a kink, i.e. a
jump in the slope), even where the rate never reaches zero. A line counts
only if it survives as d_ext grows (4 -> 8 -> 12). Lines that move with
d_ext as the finite-clock cost predicts are artefacts of a finite frame.

Hard rules (also in memory):
- The rate measures how hard the WHOLE system is to simulate. Never call it a
  two-site or bond-local quantity that cannot see many-body physics. Noa has
  corrected this three times.
- D = S (x) S with the same S on both sites. Use complex frames (the default).
- Submit scripts never check job counts or queue budget. A guard against
  starting a second driver is fine.
- Global CLAUDE.md applies: write the code only and do not run it unless asked.
  Use full Slurm pipelines (worker, collect, .slurm.sh array <= 200, submit
  driver, git add + sbatch commands). If results are missing from disk, stop
  and ask for scp.

## Recipe (worked out on the Rydberg chain)

| Stage | What | Rydberg files to copy from |
|---|---|---|
| 1. Coarse map | grid at stride 2, d4 + d8; `cold` (fixed frames, d4 DE, d8 library + random) then `warm` (forward/backward sweep along grid lines) | `scripts/rydberg_rate_{worker,collect}.py`, `.slurm.sh`, `submit_rydberg_rate.sh` |
| 2. Read kinks | collect makes the rate, \|grad\| and the **slope jump** (right slope minus left slope). Read the slope jump, not \|grad\|. Check each line against the warm-stage drop (`cold_<m> - rate_<m>`) | `rydberg_rate_collect.py` (`*_rate_kinks.png`) |
| 3. Cuts at d12 | refine rounds at d4/d8 on a few grid lines through the candidate kinks (stop after 2 quiet rounds, drop <= 1e-3), seed d12, refine d12 | `scripts/rydberg_cuts_*`, `submit_rydberg_cuts.sh` |
| 4. Heavy d12 check | split seeds (kick duplicate columns apart), d8 + clock/d4 columns, transfer between points, homotopy in parameters, long polish + hops | `scripts/rydberg_heavy12_*` |
| 5. Trace lines | fine 1D rows across each surviving line (d8 + d12, coarse-map starts, refine rounds); a one-break hinge fit per row gives the line position b and the slope change t; it counts as a line if \|t\| > 0.05 | `scripts/rydberg_trace_*`, `submit_rydberg_trace.sh` |

Generic pieces: the bond generator is `build_bond_lindbladian(H1,H2,jumps1,jumps2,dim)`, there is certification
by an independent per-column LP (`rcw.certify`), and `rcw.best_in(folder, ix, iy, m)` loads stored frames.
To add a model, register it in `MODELS` in `trotter_lindbladian_scan.py` (see `_make_model_ryd_chain`).

## Lessons (do not relearn these)

1. **Padding trap.** `fit_columns` pads a frame by repeating its last column.
   Duplicate columns get identical gradients and never separate. Always seed a
   larger d_ext by splitting (perturbing the duplicates) or by adding new
   columns. This affects every pipeline that pads.
2. **Finite-clock artefacts.** The clock-ladder cost is (J/2) tan(pi/(2(d_ext-2))).
   A kink whose position follows this cost as d_ext changes is a finite-frame
   effect. On the Rydberg chain the one-for-one dephasing kink did this and
   vanished at d12, as predicted.
3. **d8 is never converged after one pass.** Budget refine rounds. The warm
   stage lowered every point by about 10 %.
4. **Symmetries give a free noise check and free seeds.** Rydberg has the exact
   mirror Delta <-> 2V - Delta, under which S -> diag(1,1,-1,-1) S. The mirror
   asymmetry estimates the noise until mirror seeds are used; after that, the
   minimum over the pair is the certified value.
5. Random restarts at d12 are useless (rates 1.5 to 10). The gains came from
   transfer, homotopy and splitting.
6. A Pauli closed form is worth deriving first. It gives the kinks of a fixed
   frame (Rydberg: max(V/2 + |Delta-V|/2 + 1 - g, |Delta-V| + 1 - 2g, 1)), and
   these can be checked against the optimised lines.

## Rydberg status (for reference)

Model: `ryd_V3`, `ryd_V10`, H = (Omega/2) sum X - Delta sum n + V sum n n, jump
sqrt(gamma_phi) Z, no decay. Lines that survive d4/d8/d12: a wedge at Delta = V
for strong dephasing (gamma_phi = 1.6 at V = 3, edges |Delta - V| ~ 1), and a
plateau edge near Delta = 0 / 2V at gamma_phi = 0 (V = 3). V = 10 at
gamma_phi = 0 is smooth. Physical reading: under strong dephasing the chain
is a classical constrained process, with blockade at Delta = 0 and
facilitation (anti-blockade) at Delta = V. The wedge matches facilitation:
it appears at strong dephasing, at Delta = V. The plateau edge does not fit
the blockade story cleanly: it is seen at gamma_phi = 0 and is gone at 1.6,
the opposite of the classical regime. Test with the trace data: the wedge
should switch on near gamma_phi ~ Omega and widen with gamma_phi like the
facilitation linewidth. **The trace run (stage 5) finished on the cluster, but
its outputs never reached the laptop.** `results_rate_rydberg/rydberg_trace_V3*`,
`results_rate_rydberg/trace_V3/` and `logs/submit_rydberg_trace.log` are
missing. Analysing them is still open. Full history is in memory
`rydberg-chain-rate-pipeline.md`.

## Validation status (2026-12-18)

- **model3 negative control** (no transition, exactly solvable), from
  `results_rate_complex/model3x_complex_rate_panels.npz`: every kink moves
  with the clock cost (zero edge gp = 4 tan(pi/(2(d_ext-2)))). One feature is
  identical at d4/8/12 (zero at gamma ~ 11.6, gp = 0), but the exact
  infinite-frame rate is 0 everywhere. So stability over d_ext 4..12 is
  necessary, not sufficient: always check how a line scales with the clock
  cost.
- **model17 (Overbeck dissipative Ising, MF dome g = 4 sqrt(d(1-d)))**: the
  coarse d4/6/8 run (`results_rate_model17/`) shows no kink on the dome, and
  d6/d8 are too noisy (slope changes of +-0.3). The fine trace pipeline
  `scripts/model17_trace_*` + `submit_model17_trace.sh` (165 points, d8/d12)
  is written but not run. The dome is mean-field only, so a missing line is
  ambiguous.
- Next unknown targets that Noa likes: dissipative XYZ (qubits, contested
  beyond mean field) and driven-dissipative Bose-Hubbard (needs a qutrit port:
  `build_bond_lindbladian` is two-qubit Pauli only). The table below is my
  older, convenience-based list.

## Candidate models for the next chat (all already in the registry or memory)

| Model | Why it may show kinks | Memory note |
|---|---|---|
| model4 (J ZZ + h X + deph/pump) | field + pump; known zero line, so do kinks continue past its end? | `goal-optimized-vs-pauli-gap`, `complex-frame-default-pipeline` |
| model10 (XXZ-type, 1D and 2D) | best-converged panels exist (d4/8/12 refined); cheapest to re-read for kinks | `model10-seeded-pipeline`, `model10-dim2-pipeline` |
| model14 TFIM + S^- + Z deph | rescaled-Pauli zero line gamma_1c = 8J + 4h; clock-ladder gains; Noa asked to push it | `model14-15-tfim-pipeline` |
| model17 Overbeck dissipative Ising | known mean-field ferromagnetic dome (g^2 = 16d(1-d)) to compare lines against | `model17-overbeck-pipeline` |
| Dicke families | known superradiant/BTC transitions; permutation symmetry | `dicke-n-pipeline` |

Suggested first step: for a model that already has refined panels (model10,
model4 complex), compute slope-jump maps from the stored npz without running
anything new, then pick the model whose candidate lines look most robust for
stages 3 to 5.
