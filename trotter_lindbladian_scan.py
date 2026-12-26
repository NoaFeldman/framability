"""
Generic two-qubit Trotter-step pipeline for Lindbladian models.

Given, for a translationally-invariant lattice model,

  * a one-qubit Hamiltonian term H1            (2x2, or None)
  * a two-qubit Hamiltonian term H2            (4x4, or None)
  * a list of one-qubit jump operators         (each 2x2, amplitude includes
                                                sqrt(rate), or empty)
  * a list of two-qubit jump operators         (each 4x4, amplitude includes
                                                sqrt(rate), or empty)
  * the physical dimension d in {1, 2, 3}
  * a Trotter time step dt (chosen per point by choose_dt from the model
    parameters unless the model pins a fixed value)

this module builds the two-qubit *bond* Trotter-step gate.  Each qubit sits on
2*d nearest-neighbour bonds, so every one-qubit term is split across the bonds
it participates in: the one-qubit Hamiltonian/jump coefficients are divided by
2*d while the two-qubit terms are brought in as is.

    H_bond = H2 + 1/(2d) * (H1 (x) I + I (x) H1)
    L_bond(rho) = -i[H_bond, rho]
                + 1/(2d) * sum_k [ D(L1_k (x) I)(rho) + D(I (x) L1_k)(rho) ]
                +          sum_m   D(L2_m)(rho)
    U_bond = expm(L_bond * dt)         (16x16 real Pauli-transfer matrix)

The sign-problem and framability quantities are properties of this bond gate
(d defaults to 2, a 2D lattice).  The steady-state quantities, by contrast, are
evaluated on the *full* LATTICE_LX x LATTICE_LY open-boundary lattice: the per-
site terms (H1, jumps1) are placed on every site and the per-bond terms
(H2, jumps2) on every nearest-neighbour bond, at full coupling strength (no
1/2d bond share).  The module computes (grouped by the figure line they share):

  a1  minimal sign problem (s maximised over translation-invariant local
      rotations; s = 1 means no sign problem)            -- bond gate
  a2  NESS LPDO bond entropy (single-site cut)           -- full lattice
  a4  max LPDO bond entropy along the |0>^N -> NESS path  -- full lattice
  a3  Lindbladian rate (Liouvillian gap = slowest non-zero decay) -- full lattice
  b1  site-averaged Z- and X-magnetisation of the NESS   -- full lattice
  b2  von Neumann entropy of the NESS                    -- full lattice
  b3  half-half entanglement negativity of the NESS      -- full lattice
  c1  stabilizer-3 framability (Schrodinger, 3-qubit stabilizer frame) -- bond gate
  c2  Pauli-frame framability                            -- bond gate
  d1  optimised Heisenberg framability, d_ext_single = 4 -- bond gate
  d2  optimised Heisenberg framability, d_ext_single = 6 -- bond gate
  d3  gamma_{CH_1} maximised over the single-qubit product frame -- bond gate
  e   product-state framability, chi in {10, 20, 40}     -- bond gate
  f   optimised Schrodinger state framability, d_ext_single in {4, 6, 8} -- bond gate
  g   dephasing-augmented optimised framability (Heisenberg & Schrodinger,
      d_ext_single = 4): only for models with no dephasing jump, a small
      pure-dephasing channel sqrt(10 dt) Z is added to the gate       -- bond gate

All heavy primitives are reused from dissipative_PT / framability /
gamma_ch1_sphere so this stays a thin model-and-orchestration layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

# Reuse the validated primitives from the dissipative-PT pipeline.
from dissipative_PT import (
    _I2, _SX, _SY, _SZ, _PAULI, S_MINUS, S_PLUS, _build_lindbladian, _site_op, bonds_2d,
    pauli_to_rho, steady_state_and_decay, vn_entropy, negativity,
    site_magnetization, lpdo_bond_entropy,
    pauli_framability, optimise_framability,
    frame_from_params, params_from_frame, embed_frame_params,
    sign_problem_results, spectral_floor,
)
from analysis import compute_max_bond_dim, _initial_iz_vector, _initial_ix_vector
from framability import stabilizer_3_framability, product_state_framability
from optimize_framability import minimize_schroedinger_framability
from gamma_ch1_sphere import gamma_CH1, frame_op_1q, pauli_coeffs

# Version stamp for cached results.  Bump when the set of stored quantities or
# the computation of any of them changes, so workers re-run stale points.
# 2.0: NESS quantities now come from the full LATTICE_LX x LATTICE_LY lattice
#      (not the single bond), the framability/sign gate defaults to dim=2, and
#      the maximal LPDO bond entropy (lpdo_max) is added.
# 2.1: model1's decay jump changed from S^- = |0><1| to |-><+|.
# 2.2: lpdo_max is now the maximum bond entropy *along the |0>^N -> NESS
#      relaxation path* (analysis.compute_max_bond_dim), not the steady state.
# 2.3: the lpdo_max relaxation path start state is now per-model
#      (ModelSpec.lpdo_init): model2 and model4 relax from |+>^N instead of
#      |0>^N (all other quantities are unchanged -- 2.2 files are upgraded in
#      place by scripts/trotter_scan_patch_worker.py without re-running the
#      framability optimisation).  model3's gamma grid extends to 10 and
#      model5 (the dissipative-PT model, imported from results_dpt) is added.
# 2.4: the bond Trotter gate's dt is now chosen per point (choose_dt):
#      dt = DT_BASE / max(||H||_1, max_k gamma_k) -- DT_BASE times the fastest
#      timescale, with ||H||_1 the Pauli 1-norm of the Hamiltonian terms and
#      gamma_k the jump rates.  model5 keeps its fixed dt=0.05 so the
#      dissipative-PT import stays exact.
# 2.5: the fixed-frame framability (group c) is now the 3-qubit *stabilizer-3*
#      framability (framability.stabilizer_3_framability) instead of the dyadic
#      stabilizer framability.  New quantities: product-state framability at
#      chi in {10, 20, 40} (group e), optimised Schrodinger state framability at
#      d_ext_single in {4, 6, 8} (group f), and -- for models whose jumps do not
#      already include a pure-dephasing operator -- the optimised Heisenberg and
#      Schrodinger framabilities (d_ext_single=4) of the gate with a small added
#      dephasing channel sqrt(DEPHASING_DT_FACTOR * dt) Z (group g).
# 3.0: the whole model set is redefined (models 1-4 now share H = J ZZ + h X,
#      J=1, no two-qubit jumps):
#        model1  jump sqrt(gamma) S^-,          scan h in [-2,2], gamma in [0,10]
#        model2  jump sqrt(gamma) |-><+|,       scan h in [-2,2], gamma in [0,10]
#        model3  h=0,  jumps sqrt(gamma)|-><+|, sqrt(gamma')Z,  scan gamma, gamma' in [0,10]
#        model4  h=1.5,jumps sqrt(gamma)|-><+|, sqrt(gamma')Z,  scan gamma, gamma' in [0,10]
#        model5  = the old (2.x) model3 Heisenberg XX+YY+ZZ + sqrt(gamma)S^-,
#                 gamma extended to [0,20] (no longer the dissipative-PT import;
#                 dim=2 and adaptive choose_dt like the rest).
#      Everything is re-run from scratch: the default output directory moved to
#      results_trotter_v3 so the earlier results_trotter data is kept untouched
#      but ignored by this code, and the version bump forces a recompute of any
#      point that happens to already exist.
TLS_VERSION = '3.0'

DT_DEFAULT = 0.1         # fallback only (zero generator / legacy files)
DT_BASE = 0.01           # choose_dt: dt = DT_BASE / max(||H||_1, {gamma_k})
DIM_DEFAULT = 2          # framability/sign Trotter gate defaults to a 2D lattice

# Steady-state quantities (Liouvillian gap, magnetisations, entropies, LPDO,
# negativity) are evaluated on the full open-boundary lattice of this size.
LATTICE_LX = 2
LATTICE_LY = 2

# lpdo_max: maximum LPDO bond entropy along the relaxation path from |0>^N to the
# NESS under the full-lattice Lindbladian (analysis.compute_max_bond_dim).
LPDO_PATH_DT = 0.002          # integration step (dt-converged for these models)
LPDO_PATH_FIDELITY = 0.9      # stop once Bures fidelity with the NESS reaches this

# group e: product-state framability uses a random two-qubit *product* frame of
# chi^2 columns (chi single-qubit states per site).  The frame is rebuilt from
# PROD_FRAME_SEED at every point so the identical set of random states is used
# across the whole scan and the value varies smoothly over the grid.
PROD_CHIS = (10, 20, 40)
PROD_FRAME_SEED = 12345

# group f: optimised Schrodinger state-frame framability, single-qubit frame
# sizes d_ext_single (the full product frame has d_ext_single**2 columns).
SCH_DEXTS = (4, 6, 8)

# group g: for a model with no dephasing jump, a pure-dephasing channel
# sqrt(gamma_deph) Z with gamma_deph = DEPHASING_DT_FACTOR * dt is added to the
# bond gate before its optimised (Heisenberg & Schrodinger) framability is taken.
DEPHASING_DT_FACTOR = 10.0


# ---------------------------------------------------------------------------
#  Bond Trotter gate
# ---------------------------------------------------------------------------
def _pauli_1norm(H) -> float:
    """Sum of |Pauli coefficients| of a 2x2 or 4x4 operator, identity component
    excluded (it only contributes a global phase to the dynamics)."""
    H = np.asarray(H, dtype=complex)
    n = H.shape[0]
    basis = _PAULI if n == 2 else [np.kron(p, q) for p in _PAULI for q in _PAULI]
    return float(sum(abs(np.trace(P.conj().T @ H)) / n for P in basis[1:]))


def choose_dt(H1, H2, jumps1, jumps2, base: float = DT_BASE) -> float:
    """Per-point Trotter step matched to the model's fastest rate:

        dt = base / max(||H||_1, max_k gamma_k)

    i.e. `base` times the shortest timescale of the generator.  ||H||_1 is the
    Pauli 1-norm of the Hamiltonian terms (H1 and H2 combined, identity part
    excluded) and gamma_k = ||L_k||^2 (largest singular value squared) is the
    rate carried by each jump operator (amplitudes include sqrt(rate)).  The
    raw model terms are used, before the 1/(2d) bond share, so dt depends on
    the physical parameters only.  Falls back to DT_DEFAULT when every scale
    vanishes (zero generator: the gate is the identity at any dt).
    """
    hnorm = sum(_pauli_1norm(H) for H in (H1, H2) if H is not None)
    rates = []
    for L in list(jumps1 or []) + list(jumps2 or []):
        L = np.asarray(L, dtype=complex)
        if np.linalg.norm(L) < 1e-12:          # zero operator (e.g. gamma=0): skip
            continue
        rates.append(float(np.linalg.norm(L, 2) ** 2))
    scale = max([hnorm] + rates)
    if scale <= 1e-12:
        return DT_DEFAULT
    return base / scale


def _has_dephasing(jumps1, jumps2) -> bool:
    """True if any jump operator is a pure-dephasing operator, i.e. Hermitian and
    diagonal in the computational (Z) basis with a non-constant diagonal (e.g. Z,
    ZI+IZ, ZZ).  Off-diagonal or non-Hermitian jumps such as S^- = |0><1| are not
    dephasing.  Zero operators (padding) are ignored."""
    for L in list(jumps1 or []) + list(jumps2 or []):
        L = np.asarray(L, dtype=complex)
        if np.linalg.norm(L) < 1e-12:
            continue
        if np.max(np.abs(L - L.conj().T)) > 1e-9:                 # not Hermitian
            continue
        if np.max(np.abs(L - np.diag(np.diag(L)))) > 1e-9:        # not Z-diagonal
            continue
        diag = np.diag(L).real
        if np.max(np.abs(diag - diag.mean())) > 1e-9:             # non-constant
            return True
    return False


class SignedJump:
    """A two-qubit dissipator term with an explicit, possibly NEGATIVE weight,

        weight * ( L rho L^dag - 1/2 {L^dag L, rho} ),

    for patch generators that are not themselves Lindbladians (e.g. the
    Dicke pair patch, whose single-site counterterm -(N-2) D[l_i] is not CP).
    It may appear in a model's jumps2 list; build_bond_lindbladian and
    build_full_lindbladian_model add it with its weight (no bond share).
    np.asarray(SignedJump) gives sqrt(|weight|) L, so rate-scale helpers
    (choose_dt) still see a sensible operator.
    """

    def __init__(self, weight: float, L):
        self.weight = float(weight)
        self.L = np.asarray(L, dtype=complex)

    def __array__(self, dtype=None, copy=None):
        out = np.sqrt(abs(self.weight)) * self.L
        return out if dtype is None else out.astype(dtype)

    def term(self, L=None):
        """(weight, L, L^dag, L^dag L) for _build_lindbladian (L: embedded op)."""
        L = self.L if L is None else L
        Ld = L.conj().T
        return (self.weight, L, Ld, Ld @ L)


def build_bond_lindbladian(H1, H2, jumps1, jumps2, dim: int) -> np.ndarray:
    """16x16 real bond Lindbladian in the two-qubit Pauli basis.

    H1 : 2x2 one-qubit Hamiltonian term, or None.
    H2 : 4x4 two-qubit Hamiltonian term, or None.
    jumps1 : iterable of 2x2 one-qubit jump operators (sqrt(rate) included).
    jumps2 : iterable of 4x4 two-qubit jump operators (sqrt(rate) included),
             or SignedJump terms (explicit, possibly negative weight).
    dim : physical lattice dimension (each qubit sits on 2*dim bonds).
    """
    f1 = 1.0 / (2.0 * dim)            # share of a one-qubit term per bond

    H = np.zeros((4, 4), dtype=complex)
    if H2 is not None:
        H = H + np.asarray(H2, dtype=complex)
    if H1 is not None:
        H1 = np.asarray(H1, dtype=complex)
        H = H + f1 * (np.kron(H1, _I2) + np.kron(_I2, H1))

    jumps = []
    for L1 in (jumps1 or []):
        L1 = np.asarray(L1, dtype=complex)
        # 1/(2d) scales the dissipator (rate), i.e. L -> L/sqrt(2d) on each site.
        for Lful in (np.kron(L1, _I2), np.kron(_I2, L1)):
            Ld = Lful.conj().T
            jumps.append((f1, Lful, Ld, Ld @ Lful))
    for L2 in (jumps2 or []):
        if isinstance(L2, SignedJump):
            jumps.append(L2.term())
            continue
        L2 = np.asarray(L2, dtype=complex)
        Ld = L2.conj().T
        jumps.append((1.0, L2, Ld, Ld @ L2))

    return _build_lindbladian(H, jumps, n=2)


def bond_trotter_gate(H1, H2, jumps1, jumps2, dim: int, dt: float) -> np.ndarray:
    """16x16 real Trotter gate expm(L_bond * dt)."""
    return expm(build_bond_lindbladian(H1, H2, jumps1, jumps2, dim) * dt).real


# ---------------------------------------------------------------------------
#  Full lattice Lindbladian (for the NESS / steady-state quantities)
# ---------------------------------------------------------------------------
def _embed_two_site(O4: np.ndarray, i: int, j: int, N: int) -> np.ndarray:
    """Embed a 4x4 two-qubit operator (qubit a (x) qubit b) onto sites (i, j) of
    an N-qubit register, via its 2-qubit Pauli decomposition."""
    O4 = np.asarray(O4, dtype=complex)
    d = 2 ** N
    out = np.zeros((d, d), dtype=complex)
    for sp in _PAULI:
        for sq in _PAULI:
            c = np.trace(np.kron(sp, sq).conj().T @ O4) / 4.0
            if abs(c) < 1e-14:
                continue
            out += c * (_site_op(sp, i, N) @ _site_op(sq, j, N))
    return out


def build_full_lindbladian_model(H1, H2, jumps1, jumps2,
                                 Lx: int = LATTICE_LX, Ly: int = LATTICE_LY) -> np.ndarray:
    """(4^N x 4^N) full Lindbladian for the Lx x Ly open-boundary lattice.

    The model's per-site terms (H1, jumps1) are placed on every site and its
    per-bond terms (H2, jumps2) on every nearest-neighbour bond, all at full
    coupling strength -- the 1/(2d) bond share in build_bond_lindbladian is a
    Trotter-gate convention, not part of the physical lattice generator.
    """
    N = Lx * Ly
    d = 2 ** N
    bonds = bonds_2d(Lx, Ly)

    H = np.zeros((d, d), dtype=complex)
    if H1 is not None:
        H1 = np.asarray(H1, dtype=complex)
        for s in range(N):
            H = H + _site_op(H1, s, N)
    if H2 is not None:
        H2 = np.asarray(H2, dtype=complex)
        for (i, j) in bonds:
            H = H + _embed_two_site(H2, i, j, N)

    jumps = []
    for L1 in (jumps1 or []):
        L1 = np.asarray(L1, dtype=complex)
        for s in range(N):
            Lf = _site_op(L1, s, N)
            Ld = Lf.conj().T
            jumps.append((1.0, Lf, Ld, Ld @ Lf))
    for L2 in (jumps2 or []):
        if isinstance(L2, SignedJump):
            for (i, j) in bonds:
                jumps.append(L2.term(_embed_two_site(L2.L, i, j, N)))
            continue
        L2 = np.asarray(L2, dtype=complex)
        for (i, j) in bonds:
            Lf = _embed_two_site(L2, i, j, N)
            Ld = Lf.conj().T
            jumps.append((1.0, Lf, Ld, Ld @ Lf))

    return _build_lindbladian(H, jumps, n=N)


# ---------------------------------------------------------------------------
#  Steady-state observables
# ---------------------------------------------------------------------------
def _site_mean(rho: np.ndarray, op: np.ndarray, N: int) -> float:
    """Site-averaged single-qubit expectation (1/N) sum_i <op_i>."""
    return float(np.mean([np.trace(_site_op(op, i, N) @ rho).real for i in range(N)]))


# ---------------------------------------------------------------------------
#  gamma_{CH_1} over the single-qubit product frame
# ---------------------------------------------------------------------------
# Extreme points of the single-qubit operator-norm unit ball live at |b| = 1
# (pure traceless Pauli directions); b = 0 recovers the identity element.  These
# seven seeds cover the corners gamma_CH1(gate . .) is maximised over before a
# local Powell polish.
_CH1_SEEDS = [np.array(v, dtype=float) for v in
              ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
               (0, 0, 1), (0, 0, -1), (0, 0, 0))]


def gamma_ch1_framability(gate: np.ndarray, n_restarts: int = 15,
                          seed: int = 0) -> float:
    """max over product-frame elements rho1 (x) rho2 of gamma_{CH_1}(gate . rho).

    gamma_{CH_1} is the product-frame gauge (gamma_ch1_sphere.gamma_CH1); its
    maximum over the single-qubit product frame is the gate's product-frame
    framability.  rho_i = frame_op_1q(b_i) sweeps the operator-norm unit ball
    (|b_i| <= 1).  gamma_CH1(gate . .) is convex in the input, so the maximum
    sits at the boundary |b_i| = 1 — found from axis seeds plus boundary-seeded
    Powell restarts.
    """
    gate = np.asarray(gate, dtype=float)

    def val(b1: np.ndarray, b2: np.ndarray) -> float:
        op = np.kron(frame_op_1q(b1), frame_op_1q(b2))
        return gamma_CH1(gate @ pauli_coeffs(op))

    best = 0.0
    for b1 in _CH1_SEEDS:
        for b2 in _CH1_SEEDS:
            best = max(best, val(b1, b2))

    def neg(p: np.ndarray) -> float:
        b1, b2 = p[:3], p[3:]
        r1, r2 = np.linalg.norm(b1), np.linalg.norm(b2)
        if r1 > 1.0:
            b1 = b1 / r1
        if r2 > 1.0:
            b2 = b2 / r2
        return -val(b1, b2)

    rng = np.random.default_rng(seed)
    for _ in range(n_restarts):
        x0 = rng.standard_normal(6)
        x0[:3] /= max(np.linalg.norm(x0[:3]), 1e-9)   # start on the boundary
        x0[3:] /= max(np.linalg.norm(x0[3:]), 1e-9)
        res = minimize(neg, x0, method='Powell',
                       options={'maxiter': 200, 'maxfev': 400})
        best = max(best, float(-res.fun))
    return float(best)


# ---------------------------------------------------------------------------
#  Per-point computation
# ---------------------------------------------------------------------------
def lpdo_init_vector(model: 'ModelSpec', N: int) -> np.ndarray:
    """Pauli-coefficient vector of the model's lpdo_max path start state."""
    if model.lpdo_init == 'plus':
        return _initial_ix_vector(N)
    return _initial_iz_vector(N)


def compute_point(model: 'ModelSpec', p1: float, p2: float, *,
                  dim: int = DIM_DEFAULT, dt: float | None = None,
                  fra_restarts: int = 5, fra_maxfev_4: int = 1000,
                  fra_maxfev_6: int = 500, sign_restarts: int = 10,
                  ch1_restarts: int = 15, sch_restarts: int = 5,
                  sch_maxfev: int = 800, seed: int = 0,
                  verbose: bool = False) -> dict:
    """All scan quantities for one (p1, p2) point of `model`.

    The framability / sign-problem quantities use the two-qubit bond Trotter
    gate (dim-dependent).  dt=None resolves to the model's own dt if it pins
    one (model5), else to the per-point adaptive step choose_dt.  The resolved
    value is returned in the 'dt' entry.  The steady-state quantities
    (Liouvillian gap, magnetisations, entropies, LPDO, negativity) use the
    full LATTICE_LX x LATTICE_LY lattice Lindbladian.
    """
    H1, H2, jumps1, jumps2 = model.build(p1, p2)
    if dt is None:
        dt = model.dt if model.dt is not None else choose_dt(H1, H2, jumps1, jumps2)
    gate = bond_trotter_gate(H1, H2, jumps1, jumps2, dim, dt)

    out: dict = dict(p1=p1, p2=p2, dim=dim, dt=dt)

    # ── group a: gate / Lindbladian ──────────────────────────────────────────
    out['sign_init'], out['sign_opt'] = sign_problem_results(gate, sign_restarts, seed)
    out['floor'] = spectral_floor(gate)

    # ── full LATTICE_LX x LATTICE_LY lattice NESS (groups a/b) ────────────────
    N = LATTICE_LX * LATTICE_LY
    L_full = build_full_lindbladian_model(H1, H2, jumps1, jumps2)
    c_ss, decay = steady_state_and_decay(L_full, N=N)
    out['lind_rate'] = decay                              # a3 Liouvillian gap

    if c_ss is not None:
        rho = pauli_to_rho(c_ss, N=N)
        try:
            out['lpdo'] = lpdo_bond_entropy(rho, d_A=2)   # a2 NESS LPDO entropy
        except Exception:
            out['lpdo'] = float('nan')
        try:
            # a4: max LPDO bond entropy along the relaxation path to the NESS,
            # starting from the model's lpdo_init state (|0>^N or |+>^N)
            _, out['lpdo_max'] = compute_max_bond_dim(
                L_full, rho, None, N=N, init=lpdo_init_vector(model, N),
                dt=LPDO_PATH_DT, fidelity_threshold=LPDO_PATH_FIDELITY)
        except Exception:
            out['lpdo_max'] = float('nan')
        out['ss_vn'] = vn_entropy(rho)                    # b2
        out['mag_z'] = _site_mean(rho, _SZ, N)            # b1
        out['mag_x'] = _site_mean(rho, _SX, N)            # b1
        out['neg'] = negativity(rho, d_A=2 ** (N // 2))   # b3 half-half cut
    else:
        out['lpdo'] = out['lpdo_max'] = out['ss_vn'] = out['mag_z'] = \
            out['mag_x'] = out['neg'] = float('nan')

    if verbose:
        print(f'  sign_opt={out["sign_opt"]:.4f}  rate={out["lind_rate"]:.4e}  '
              f'vn={out["ss_vn"]:.4f}', flush=True)

    # ── group c: fixed-frame framabilities ───────────────────────────────────
    out['stab_fra'] = stabilizer_3_framability(gate)        # c1 stabilizer-3
    out['pauli_fra'] = pauli_framability(gate)              # c2

    # ── group d: optimised (Heisenberg) framabilities + gamma_CH1 ────────────
    out['opt_fra_4'], x4 = optimise_framability(
        gate, 4, fra_restarts, fra_maxfev_4, seed, return_x=True)
    out['opt_fra_6'], x6 = optimise_framability(
        gate, 6, fra_restarts, fra_maxfev_6, seed + 1, return_x=True)
    out['opt_S_4'] = frame_from_params(x4, 4)
    out['opt_S_6'] = frame_from_params(x6, 6)
    out['gamma_ch1'] = gamma_ch1_framability(gate, ch1_restarts, seed)   # d3

    # ── group e: product-state framability (fixed random product frame) ──────
    # Reseed the global RNG (haar_measure draws off it) so the same product
    # states are used at every scan point, giving a smooth grid.
    np.random.seed(PROD_FRAME_SEED)
    for chi in PROD_CHIS:
        out[f'prod_fra_{chi}'] = product_state_framability(chi, gate)

    # ── group f: optimised Schrodinger state framability ─────────────────────
    for de in SCH_DEXTS:
        _, out[f'sch_fra_{de}'] = minimize_schroedinger_framability(
            gate, de, n_restarts=sch_restarts, maxfev=sch_maxfev,
            seed=seed, verbose=False)

    # ── group g: dephasing-augmented optimised framability (d_ext_single=4) ──
    # Only for models with no dephasing jump: add a small pure-dephasing channel
    # sqrt(10 dt) Z on each site and report the optimised framability of the
    # resulting gate in the Heisenberg and Schrodinger pictures.
    if _has_dephasing(jumps1, jumps2):
        out['deph_heis_fra_4'] = out['deph_schro_fra_4'] = float('nan')
    else:
        jumps1_deph = list(jumps1 or []) + [np.sqrt(DEPHASING_DT_FACTOR * dt) * _SZ]
        gate_deph = bond_trotter_gate(H1, H2, jumps1_deph, jumps2, dim, dt)
        out['deph_heis_fra_4'] = optimise_framability(
            gate_deph, 4, fra_restarts, fra_maxfev_4, seed)
        _, out['deph_schro_fra_4'] = minimize_schroedinger_framability(
            gate_deph, 4, n_restarts=sch_restarts, maxfev=sch_maxfev,
            seed=seed, verbose=False)

    if verbose:
        print(f'  stab3={out["stab_fra"]:.4f}  pauli={out["pauli_fra"]:.4f}  '
              f'd4={out["opt_fra_4"]:.4f}  d6={out["opt_fra_6"]:.4f}  '
              f'ch1={out["gamma_ch1"]:.4f}', flush=True)
        print(f'  prod10={out["prod_fra_10"]:.4f}  prod40={out["prod_fra_40"]:.4f}  '
              f'sch4={out["sch_fra_4"]:.4f}  sch8={out["sch_fra_8"]:.4f}  '
              f'deph_H={out["deph_heis_fra_4"]:.4f}  '
              f'deph_S={out["deph_schro_fra_4"]:.4f}', flush=True)

    return out


# ---------------------------------------------------------------------------
#  Model registry
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """One lattice model and its two-parameter scan grid.

    build(p1, p2) -> (H1, H2, jumps1, jumps2) with p1 the x-axis parameter and
    p2 the y-axis parameter.  p1_vals / p2_vals are the (already rounded) grid
    centres; the worker maps point_id = ix * N_Y + iy.
    """
    name: str
    title: str
    p1_name: str
    p1_label: str
    p1_vals: np.ndarray
    p2_name: str
    p2_label: str
    p2_vals: np.ndarray
    build: Callable[[float, float], tuple]
    dim: int = DIM_DEFAULT
    # Trotter step of the bond gate.  None (the default, used by every current
    # model) -> chosen per point by choose_dt from the point's own parameters;
    # a float would pin dt for the whole scan.
    dt: float | None = None
    # start state of the lpdo_max relaxation path: 'zero' -> |0>^N, 'plus' -> |+>^N
    lpdo_init: str = 'zero'

    @property
    def N_X(self) -> int:
        return len(self.p1_vals)

    @property
    def N_Y(self) -> int:
        return len(self.p2_vals)

    @property
    def N_TOTAL(self) -> int:
        return self.N_X * self.N_Y


def _arange(lo: float, hi: float, step: float) -> np.ndarray:
    """Inclusive rounded grid lo, lo+step, ..., hi (avoids float drift)."""
    n = int(round((hi - lo) / step)) + 1
    return np.array([round(lo + step * i, 10) for i in range(n)])


# Single-qubit S^- = |0><1| (decay toward the ground state |0>), as in
# dissipative_PT (S_MINUS).  |-><+| is the X-basis analogue: lowering toward
# |-> = (|0> - |1>)/sqrt(2).  Two-qubit Pauli helpers for the builders:
_KET_MINUS = np.array([1.0, -1.0]) / np.sqrt(2.0)
_KET_PLUS  = np.array([1.0,  1.0]) / np.sqrt(2.0)
MINUS_PLUS = np.outer(_KET_MINUS, _KET_PLUS).astype(complex)   # |-><+|


def _ZZ():
    return np.kron(_SZ, _SZ)


# Models 1-4 share the Hamiltonian H = J ZZ + h X (J = 1) with only one-qubit
# jump operators (no two-qubit jumps).  h is a scan axis for models 1-2 and a
# fixed constant for models 3-4.
MODEL4_H = 1.5


def _build_model1(h: float, gamma: float):
    # H = J ZZ + h X ; jump sqrt(gamma) S^- (one-qubit)
    J = 1.0
    H1 = h * _SX
    H2 = J * _ZZ()
    jumps1 = [np.sqrt(gamma) * S_MINUS]
    return H1, H2, jumps1, []


def _build_model2(h: float, gamma: float):
    # H = J ZZ + h X ; jump sqrt(gamma) |-><+| (one-qubit)
    J = 1.0
    H1 = h * _SX
    H2 = J * _ZZ()
    jumps1 = [np.sqrt(gamma) * MINUS_PLUS]
    return H1, H2, jumps1, []


def _build_model3(gamma: float, gamma_p: float):
    # H = J ZZ (h = 0) ; jumps sqrt(gamma) |-><+|, sqrt(gamma') Z (one-qubit)
    J = 1.0
    H2 = J * _ZZ()
    jumps1 = [np.sqrt(gamma) * MINUS_PLUS, np.sqrt(gamma_p) * _SZ]
    return None, H2, jumps1, []


def _build_model4(gamma: float, gamma_p: float):
    # H = J ZZ + h X (h = MODEL4_H = 1.5) ; jumps sqrt(gamma) |-><+|,
    # sqrt(gamma') Z (one-qubit)
    J = 1.0
    H1 = MODEL4_H * _SX
    H2 = J * _ZZ()
    jumps1 = [np.sqrt(gamma) * MINUS_PLUS, np.sqrt(gamma_p) * _SZ]
    return H1, H2, jumps1, []


# model8 (added 2026-09, no version bump: existing model data is unchanged):
# model3 plus a LONGITUDINAL field along the dephasing axis,
#   H = J ZZ + h Z (J = 1) ; jumps sqrt(gamma)|-><+| with gamma = MODEL8_GAMMA
#   fixed, sqrt(gamma') Z (one-qubit) ; scan h, gamma' in [0, 20].
# The field precesses spins in the X-Y plane, which the Z dephasing damps on
# both axes, so an X-Y ring of frame directions (square at d_ext_single = 4,
# octagon at 6) can absorb it at a rate cost ~ h tan(pi/n): the model probes
# whether larger frames push the mu* = 0 line to dephasing below h.
MODEL8_GAMMA = 2.0


def _build_model8(h: float, gamma_p: float):
    # H = J ZZ + h Z ; jumps sqrt(MODEL8_GAMMA) |-><+|, sqrt(gamma') Z (one-qubit)
    J = 1.0
    H1 = h * _SZ
    H2 = J * _ZZ()
    jumps1 = [np.sqrt(MODEL8_GAMMA) * MINUS_PLUS, np.sqrt(gamma_p) * _SZ]
    return H1, H2, jumps1, []


# model10 (added 2026-09, no version bump: existing model data is unchanged):
# the dissipative quantum Ising chain of Shibata & Katsura,
#   N. Shibata and H. Katsura, "Dissipative quantum Ising chain as a
#   non-Hermitian Ashkin-Teller model", Phys. Rev. B 99, 224432 (2019),
#   https://arxiv.org/abs/1904.12505
# Each jump operator is one of the Hamiltonian's own local terms (white noise
# on the field and on the coupling).  Written in this module's axes, coupling
# along Z and field along X (the paper couples sigma^x sigma^x under a sigma^z
# field: a global Hadamard, which leaves every framability rate unchanged):
#   H = -J sum_i Z_i Z_{i+1} - h sum_i X_i          (J = h = 1)
#   jumps sqrt(Delta1) X_i (one-qubit), sqrt(Delta2) Z_i Z_{i+1} (two-qubit)
# scan Delta1, Delta2 in [0, 2.5].  The diagonal Delta1 = Delta2 is the paper's
# self-dual line, where the Liouvillian gap is exact (cusp at Delta = 1/sqrt 3).
# A 1D chain, so dim = 1: the field and its noise are shared 1/2 per bond,
# while the coupling and its noise enter every bond in full.
MODEL10_J = 1.0
MODEL10_H = 1.0


def _build_model10(delta1: float, delta2: float):
    # H = -J ZZ - h X ; jumps sqrt(Delta1) X (one-qubit), sqrt(Delta2) ZZ (two-qubit)
    H1 = -MODEL10_H * _SX
    H2 = -MODEL10_J * _ZZ()
    jumps1 = [np.sqrt(delta1) * _SX]
    jumps2 = [np.sqrt(delta2) * _ZZ()]
    return H1, H2, jumps1, jumps2


# model11 / model12 / model13 (added 2026-10, no version bump: existing model
# data is unchanged): the XXZ chain with on-site Z dephasing and S^- decay,
#   H = J sum_i (X_i X_{i+1} + Y_i Y_{i+1} + Delta Z_i Z_{i+1})   (J = 1)
#   jumps sqrt(gamma_1) S^- = sqrt(gamma_1)|0><1| and sqrt(gamma) Z (one-qubit)
# with Delta = -2 (model11), 0 (model12, the XX chain), 1 (model13, the
# isotropic Heisenberg point); scan gamma_1 (decay) against gamma (dephasing)
# on [0, 2]^2, step 0.2 (11 x 11).
# A 1D chain (dim = 1), the setting of the dephased-XXZ literature
# (Cai & Barthel, PRL 111, 150403 (2013); Medvedyeva, Essler & Prosen,
# PRL 117, 137202 (2016)): both noises are shared 1/2 per bond.
# Dephasing alone keeps the magnetization sum_i Z_i conserved (strong U(1)
# symmetry), and the hopping carries it into the spin current, so no product
# frame reaches mu* = 0 at gamma_1 = 0.  Hand prediction (weighted Pauli frame
# {I, X, Y, z Z}, bond shares included; the X, Y columns capped at length 1):
# mu* = 0 once
#   gamma_1 (gamma_1 + 4 gamma - 8 J (1 + |Delta|)) >= 64 J^2 (1 + |Delta|),
# i.e. gamma_1 >= 12.9 / 21.9 / 30.3 J at gamma = 0 for |Delta| = 0 / 1 / 2:
# outside the [0, 2]^2 window at J = 1.
MODEL_XXZ_J = 1.0
MODEL_XXZ_DELTA = {'model11': -2.0, 'model12': 0.0, 'model13': 1.0}


def _make_model_xxz(delta: float):
    """build(gamma_1, gamma) of the XXZ + Z-dephasing + S^- chain at fixed
    anisotropy delta."""
    def build(gamma_1: float, gamma: float):
        J = MODEL_XXZ_J
        H2 = J * (np.kron(_SX, _SX) + np.kron(_SY, _SY) + delta * _ZZ())
        jumps1 = [np.sqrt(gamma_1) * S_MINUS, np.sqrt(gamma) * _SZ]
        return None, H2, jumps1, []
    return build


# model14 / model15 (added 2026-10, no version bump: existing model data is
# unchanged; redefined 2026-10-16, the first (gamma_1, gamma_2) version at
# fixed h = 1 / 0.5 was scrapped; grid v3 2026-10-20, see below): the
# transverse-field Ising chain with S^- decay and Z dephasing,
#   H = J sum_i Z_i Z_{i+1} + h sum_i X_i   (J = 1)
#   jumps sqrt(gamma_1) S^- = sqrt(gamma_1)|0><1| and sqrt(gamma_2) Z (one-qubit)
# with the dephasing fixed, gamma_2 = 0 (model14) and gamma_2 = 1 (model15);
# scan gamma_1 (decay) in [0, 3], step 0.2, against the field h in [0, 1.3],
# step 0.1 (16 x 14).  (Grid v2, 2026-10-16: gamma_1 in [0, 2] step 0.1 x h in
# [0, 4.8] step 0.4; its points on the v3 grid are imported by
# scripts/rate_seeded_remap_import.py.)  model1's Hamiltonian and decay plus
# the Z dephasing of models 3-4, but a 1D chain (dim = 1) like model10-13: the
# field and both noises are shared 1/2 per bond.
# NOT the dissipative Ising model of Overbeck et al., PRA 95, 042133 (2017),
# arXiv:1606.08863: there the decay acts in the FIELD eigenbasis (model2 in
# these axes), which keeps the Ising Z2 symmetry; here it acts along the Ising
# axis, so gamma_1 > 0 breaks Z2 explicitly (no FM-PM transition).
# Pauli rate (bond shares included; Y(x)Z binds while gamma_1/4 + gamma_2 <= 2J,
# i.e. on the whole grid): 2h + 2J - gamma_1/4 - gamma_2.
MODEL_TFIM_J = 1.0
MODEL_TFIM_GAMMA_2 = {'model14': 0.0, 'model15': 1.0}


def _make_model_tfim(gamma_2: float):
    """build(gamma_1, h) of the transverse-field Ising chain with S^- decay
    and Z dephasing at fixed dephasing rate gamma_2."""
    def build(gamma_1: float, h: float):
        H1 = h * _SX
        H2 = MODEL_TFIM_J * _ZZ()
        jumps1 = [np.sqrt(gamma_1) * S_MINUS, np.sqrt(gamma_2) * _SZ]
        return H1, H2, jumps1, []
    return build


# model16 (added 2026-10-16, no version bump: existing model data is
# unchanged): the driven Rydberg gas of Xiang, Li, Bai & Ma, "Switching
# Dynamics of Metastable Open Quantum Systems", arXiv:2505.05202 (Eq. 2), with
# an added on-site Z dephasing,
#   H = sum_l [ (Omega/2) X_l - Delta n_l ] + V/(N-1) sum_{l<k} n_l n_k
#   jumps sqrt(gamma) S^-_l  and  sqrt(gamma_phi) Z_l           (one-qubit)
# with n = |1><1| the Rydberg population (|1> = Rydberg, |0> = ground, so S^- =
# |0><1| decays toward the ground state), Omega = 1.5, V = 10, gamma = 1.  The
# paper writes Omega sigma^x, but its mean-field equations (4a-4c) are those
# of Omega/2 sigma^x; the Omega/2 convention is used.  Its sigma^-/+ = sigma^x
# -/+ i sigma^y carry a factor 2 that the same equations rule out (the
# population decays at rate gamma), so the jump is the standard sqrt(gamma)|0><1|.
# Mean field (the paper): monostable I (Delta ~ 2.4), bistable (3 <~ Delta <~
# 4.2), monostable II (Delta ~ 4.4).  Scan Delta in [2, 5], step 0.2 (16),
# against gamma_phi in [0, 1], step 0.1 (11): 176 points.
#
# ALL-TO-ALL, so no lattice dimension: every pair of atoms is a bond, with V/(N-1)
# on it and 1/(N-1) of each one-site term, i.e. 1/(N-1) times the dimer
# generator (V n n + the one-site terms at full weight).  build() returns that
# dimer patch (H2 = V n n; dim = 1/2, so build_bond_lindbladian's one-site share
# 1/(2 dim) is 1).  The framability rates are therefore those of the pair
# generator times (N-1), and the mu* = 0 regions do not depend on N.  The 8q
# panels are the real thing: N = 8 on the complete graph with V/7 per pair
# (n_qubit_lindbladian.ALL_TO_ALL_MODELS).
MODEL_RYD_OMEGA = 1.5
MODEL_RYD_V = 10.0
MODEL_RYD_GAMMA = 1.0
MODEL_RYD_DIM = 0.5                  # all-to-all pair patch: one-site share 1
_N_RYD = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)    # n = |1><1|


def _build_model16(delta: float, gamma_phi: float):
    # H1 = Omega/2 X - Delta n ; H2 = V n n ; jumps sqrt(gamma) S^-, sqrt(gamma_phi) Z
    H1 = 0.5 * MODEL_RYD_OMEGA * _SX - delta * _N_RYD
    H2 = MODEL_RYD_V * np.kron(_N_RYD, _N_RYD)
    jumps1 = [np.sqrt(MODEL_RYD_GAMMA) * S_MINUS, np.sqrt(gamma_phi) * _SZ]
    return H1, H2, jumps1, []


# dicke_N<N> (added 2026-11-09, no version bump): the open Dicke model with the
# cavity adiabatically eliminated (dicke_lindbladian.md; Jaeger, Schmit, Morigi,
# Holland, Betzholz, PRL 129, 063601 (2022); Damanet, Daley, Keeling, PRA 99,
# 033845 (2019)), atom-only, Kac-normalised, plus on-site Z dephasing:
#   d rho/dt = -i[H, rho] + kappa D[L] rho + gamma_phi sum_i D[Z_i] rho
#   D[L] rho = 2 L rho L^dag - {L^dag L, rho}       (the NOTE's convention, x2
#                                                   the repo's _build_lindbladian)
#   L = sum_i l_i,  l_i = (lam/sqrt N)(c_- s^-_i + c_+ s^+_i),
#   c_pm = 1/(kappa + i(omega pm omega0)),  A = c_+ + c_-,  B = i(c_+ - c_-)
#   H = sum_i h Z_i + sum_{i<j} (lam^2/N)[Im A X_i X_j + Im B/2 (X_i Y_j + Y_i X_j)]
#   h = omega0/2 + (lam^2/N) Re B/2
# with s^pm = (X pm iY)/2 built from the Pauli matrices as in the note (so s^- =
# |1><0| here, lowering toward Z = -1, the ground state of omega0 J_z; NOT the
# repo's S_MINUS = |0><1|).  The note's H coefficients were derived by hand;
# re-derived 2026-11-09 from H_eff = (g/2)(J_x a_ad + a_ad^dag J_x), a_ad =
# -i(g/2)(c_- J_- + c_+ J_+): 2 Im A J_x^2 + Re B J_z + Im B {J_x, J_y} (agrees
# with the note), and checked numerically (scripts/dicke_patch_check.py): the
# O(g^2) Liouvillian eigenvalue shifts of the full cavity + 2 atoms model match
# the atom-only ones to O(g^2) relative (1.8e-4 at g = 0.04, 4.4e-5 at 0.02;
# flipping the sign of the correction misses by 49%).  The pair split below
# reproduces the collective Liouvillian to machine precision for N = 2..5.
#
# ALL-TO-ALL with an explicit N (Kac 1/N), so one registry entry per N.  The
# collective dissipator is split into pair patches,
#   D[L] = sum_{i<j} D[l_i + l_j] - (N-2) sum_i D[l_i],
# and the single-site counterterm (weight -(N-2), NOT CP) is shared over the
# N-1 pairs of each site.  As for model16, build() returns the DIMER generator
# = (N-1) x the pair patch (dim = 1/2: one-site terms at full weight):
#   H2  = (N-1)(lam^2/N)[Im A XX + Im B/2 (XY + YX)]
#   jumps2: sqrt(2 kappa (N-1) lam^2/N) (m(x)I + I(x)m)               (CP)
#           SignedJump(-2 kappa (N-2) lam^2/N, m(x)I), same for I(x)m (non-CP)
#   H1 = h Z,  jumps1 = sqrt(2 gamma_phi) Z,  m = c_- s^- + c_+ s^+
# (the factors 2 convert the note's D to the repo's).  N = 2 is the exact
# two-atom model (counterterm weight 0); N -> inf keeps the pair CROSS term at
# full weight, (N-1)/N D[m1+m2] - (N-2)/N (D[m1]+D[m2]) = C_12 (N-1)/N +
# (D[m1]+D[m2])/N, so the patch is non-CP at every N and its non-CP part does
# not vanish with N (note section 5); N enters the rates through (N-1)/N,
# (N-2)/N and the 1/N Lamb shift / single-site emission.
# Fixed omega = kappa = 1, omega0 = 0.1 (omega0 << omega: the regime where the
# elimination is valid, lam <= 2 lam_c ~ 0.45 << |kappa + i Delta_pm| ~ 1.4).
# Scan lam / lam_c in [0, 2], step 0.1 (21; the mean-field transition
# lam_c^2 = omega0 (omega^2 + kappa^2)/(4 omega) is the vertical line 1),
# against gamma_phi in [0, 1], step 0.1 (11): 231 points per N.
MODEL_DICKE_OMEGA = 1.0
MODEL_DICKE_OMEGA0 = 0.1
MODEL_DICKE_KAPPA = 1.0
MODEL_DICKE_DIM = 0.5                # all-to-all pair patch: one-site share 1
# N = 5 and 20 added 2026-11-12 (no version bump: the existing entries are
# unchanged), to see where the N-dependence of the pair split sets in;
# N = 50 added 2026-11-13 (d_ext scan, scripts/submit_dicke_dext_scan.sh).
MODEL_DICKE_N = {'dicke_N5': 5, 'dicke_N10': 10, 'dicke_N20': 20, 'dicke_N50': 50,
                 'dicke_N100': 100, 'dicke_N1000': 1000}
_S_MINUS_NOTE = 0.5 * (_SX - 1j * _SY)          # (X - iY)/2 = |1><0|
_S_PLUS_NOTE = 0.5 * (_SX + 1j * _SY)           # (X + iY)/2 = |0><1|


def dicke_coefficients(omega: float = MODEL_DICKE_OMEGA,
                       omega0: float = MODEL_DICKE_OMEGA0,
                       kappa: float = MODEL_DICKE_KAPPA) -> dict:
    """c_pm, A, B of the eliminated cavity and the mean-field lam_c."""
    c_p = 1.0 / (kappa + 1j * (omega + omega0))
    c_m = 1.0 / (kappa + 1j * (omega - omega0))
    lam_c = np.sqrt(omega0 * (omega ** 2 + kappa ** 2) / (4.0 * omega))
    return dict(c_p=c_p, c_m=c_m, A=c_p + c_m, B=1j * (c_p - c_m), lam_c=lam_c,
                omega=omega, omega0=omega0, kappa=kappa)


def _make_model_dicke(N: int, omega: float = MODEL_DICKE_OMEGA,
                      omega0: float = MODEL_DICKE_OMEGA0,
                      kappa: float = MODEL_DICKE_KAPPA,
                      gamma_down: float = 0.0, gamma_up: float = 0.0):
    """build(lam_ratio, gamma_phi) -> the N-atom Dicke dimer patch
    (H1, H2, jumps1, jumps2) at lam = lam_ratio * lam_c, see above.
    gamma_down / gamma_up: the note's optional on-site D[s^-] / D[s^+] (its
    convention, so jump amplitude sqrt(2 gamma)); 0 for the registered models."""
    if N < 2:
        raise ValueError(f'Dicke patch needs N >= 2, got {N}')
    co = dicke_coefficients(omega, omega0, kappa)
    A, B = co['A'], co['B']
    m = co['c_m'] * _S_MINUS_NOTE + co['c_p'] * _S_PLUS_NOTE
    mI, Im = np.kron(m, _I2), np.kron(_I2, m)
    XX = np.kron(_SX, _SX)
    XY_YX = np.kron(_SX, _SY) + np.kron(_SY, _SX)

    def build(lam_ratio: float, gamma_phi: float):
        lam2N = (lam_ratio * co['lam_c']) ** 2 / N          # lam^2 / N = g^2/4
        H1 = (0.5 * omega0 + 0.5 * lam2N * B.real) * _SZ
        H2 = (N - 1) * lam2N * (A.imag * XX + 0.5 * B.imag * XY_YX)
        w_neg = -2.0 * kappa * (N - 2) * lam2N
        jumps2 = [np.sqrt(2.0 * kappa * (N - 1) * lam2N) * (mI + Im)]
        if N > 2:
            jumps2 += [SignedJump(w_neg, mI), SignedJump(w_neg, Im)]
        jumps1 = [np.sqrt(2.0 * gamma_phi) * _SZ]
        if gamma_down > 0:
            jumps1.append(np.sqrt(2.0 * gamma_down) * _S_MINUS_NOTE)
        if gamma_up > 0:
            jumps1.append(np.sqrt(2.0 * gamma_up) * _S_PLUS_NOTE)
        return H1, H2, jumps1, jumps2
    return build


# dicke_dec_N<N> / dicke_dec_k025_N<N> (added 2026-11-12, no version bump: the
# dicke_N<N> entries are unchanged): the same patch with INDIVIDUAL DECAY
# gamma_down D[s^-] (note convention, jump sqrt(2 gamma_down) s^-) as the second
# axis, gamma_phi = 0.  Why: on-site dephasing destroys the Dicke transition
# (Kirton & Keeling, PRL 118, 123602 (2017)) and the floor-zero threshold of the
# pair split grows ~N, gamma_phi >= (lam/lam_c)^2 kappa omega0 (N-2)/(4 omega);
# decay keeps the transition and its floor-zero threshold is N-free:
#   floor (spectral abscissa, every frame) = 0  iff  gamma_down >= sqrt2 Gamma
#     (N -> inf; omega0 -> 0 block analysis, ~6% off at omega0 = 0.1),
#     Gamma = 2 kappa lam^2/(kappa^2 + omega^2) = (lam/lam_c)^2 kappa omega0/(2 omega)
#   mean-field transition (N -> inf, Holstein-Primakoff, omega0 << omega):
#     lam_c(gamma_down)^2 = lam_c^2 (1 + gamma_down^2/omega0^2)
# so the floor-zero region reaches the transition only if omega/kappa >= sqrt2
# (closest at gamma_down = omega0):
#   dicke_dec       kappa = 1    (omega/kappa = 1, as dicke_N<N>: floor 0 only up
#                                 to ~0.84 lam_c(gamma_down), normal phase only)
#   dicke_dec_k025  kappa = 0.25 (good cavity, omega/kappa = 4: floor 0 also on
#                                 the superradiant side for gamma_down ~ 0.02..0.17
#                                 within lam <= 2 lam_c)
# lam_c on the axis is each kappa's gamma = 0 value (dicke_coefficients).  Grid
# lam/lam_c [0, 2] / 0.1 (21) x gamma_down [0, 0.3] / 0.02 (16) = 336 points;
# the elimination stays valid on it (lam^2 <= 4 lam_c^2 = 0.2 / 0.11 and
# gamma_down <= 0.3 below |kappa + i omega|).
#
# dicke_dec_deph_N<N> / dicke_dec_k025_deph_N<N> (added 2026-11-12, no version
# bump: the families above are unchanged): the same two families plus on-site
# dephasing TIED TO THE DECAY, gamma_phi = MODEL_DICKE_DEC_DEPH * gamma_down / 4
# (note convention, jump sqrt(2 gamma_phi) Z), i.e. 4 gamma_phi = r gamma_down
# with r = 0.5: dephasing adds half of the decay's coherence loss,
# gamma_perp = (1 + r) gamma_down (T2 = 2 T1 / (1 + r) = 4/3 T1).  Why tied:
# dephasing without decay destroys the transition and decay restores it
# (Kirton & Keeling), so a FIXED gamma_phi would sit in the destroyed regime on
# the gamma_down -> 0 rows; tied, every grid point has decay wherever it has
# dephasing, and gamma_down = 0 is the bare model.  (Correlated / collective
# dephasing is no way out: a Z-noise correlation c between atoms is
# pair-decomposable only for c <= 1/(N-1); above it the |01><10| coherence of
# the patch grows at 8 gamma_phi ((N-1) c - 1) for every frame.)
# omega0 -> 0 closed form (N -> inf, A = B = Gamma):
#   P = 4B - (3 + r) gamma_down,  floor 0 iff P < 0 and P (P - 8A) >= (1 - r)^2 gamma_down^2
#   <=> gamma_down >= sqrt(2/(1 + r)) Gamma    (r = 0: sqrt2; r = 0.5: 1.155)
#   mean field: lam_c(gamma_down)^2 = lam_c^2 (1 + (1 + r)^2 gamma_down^2/omega0^2)
# so the floor-zero region reaches the transition only if
# omega/kappa >= sqrt(2 (1 + r)) = 1.73: again only kappa = 0.25, now on the
# band gamma_down ~ 0.015..0.115 within lam <= 2 lam_c (r = 0: 0.02..0.17).
# Checked 2026-11-12 (N = 1000, kappa = 0.25, omega0 = 0.1, bisection on the
# spectral abscissa): the exact floor-zero gamma_down is 20-30% BELOW the
# omega0 -> 0 form (omega0/kappa = 0.4 is not small; 0.0125 vs 0.0177 at
# lam = lam_c), so the framable band is wider; the r = 0.5 : r = 0 ratio is
# 0.82 (lam = lam_c) / 0.85 (1.5 lam_c) against the closed form's 0.816.
MODEL_DICKE_KAPPA_GOOD = 0.25
MODEL_DICKE_DEC_DEPH = 0.5            # r = 4 gamma_phi / gamma_down
MODEL_DICKE_DEC_FAMILIES = {   # family -> (kappa, r = 4 gamma_phi / gamma_down)
    'dicke_dec': (MODEL_DICKE_KAPPA, 0.0),
    'dicke_dec_k025': (MODEL_DICKE_KAPPA_GOOD, 0.0),
    'dicke_dec_deph': (MODEL_DICKE_KAPPA, MODEL_DICKE_DEC_DEPH),
    'dicke_dec_k025_deph': (MODEL_DICKE_KAPPA_GOOD, MODEL_DICKE_DEC_DEPH),
}
MODEL_DICKE_DEC_N = {f'{fam}_N{n}': (fam, n, kappa, r)
                     for fam, (kappa, r) in MODEL_DICKE_DEC_FAMILIES.items()
                     for n in sorted(MODEL_DICKE_N.values())}
# every Dicke registry entry -> family / parameters / second axis
# (scripts/dicke_n_compare_plot.py, scripts/submit_dicke_rate.sh); deph_ratio
# r = 4 gamma_phi / gamma_down on the gamma_down axis (None on the gamma_phi axis)
MODEL_DICKE_PARAMS = {
    **{name: dict(family='dicke', N=n, omega=MODEL_DICKE_OMEGA, omega0=MODEL_DICKE_OMEGA0,
                  kappa=MODEL_DICKE_KAPPA, axis='gamma_phi', deph_ratio=None)
       for name, n in MODEL_DICKE_N.items()},
    **{name: dict(family=fam, N=n, omega=MODEL_DICKE_OMEGA, omega0=MODEL_DICKE_OMEGA0,
                  kappa=kappa, axis='gamma_down', deph_ratio=r)
       for name, (fam, n, kappa, r) in MODEL_DICKE_DEC_N.items()},
}


def _make_model_dicke_dec(N: int, omega: float = MODEL_DICKE_OMEGA,
                          omega0: float = MODEL_DICKE_OMEGA0,
                          kappa: float = MODEL_DICKE_KAPPA,
                          deph_ratio: float = 0.0):
    """build(lam_ratio, gamma_down) -> the Dicke dimer patch of
    _make_model_dicke with on-site decay gamma_down D[s^-] (note convention)
    and the tied on-site dephasing gamma_phi = deph_ratio * gamma_down / 4."""
    def build(lam_ratio: float, gamma_down: float):
        return _make_model_dicke(N, omega, omega0, kappa, gamma_down=gamma_down)(
            lam_ratio, 0.25 * deph_ratio * gamma_down)
    return build


def _build_model5(J_y: float, gamma: float):
    # (was the 2.x model3.)  Heisenberg bond H2 = J_x XX + J_y YY + J_z ZZ with
    # J_x = 0.9, J_z = 1 ; jump sqrt(gamma) S^- (one-qubit).  Same model and grid
    # as the old model3 except gamma now runs to 20.
    J_x, J_z = 0.9, 1.0
    H2 = (J_x * np.kron(_SX, _SX)
          + J_y * np.kron(_SY, _SY)
          + J_z * np.kron(_SZ, _SZ))
    jumps1 = [np.sqrt(gamma) * S_MINUS]
    return None, H2, jumps1, []


# model6: decay rate is fixed (gamma = 1); the scan axes are the two Bloch-ball
# rotation angles of the jump operator.
MODEL6_GAMMA = 1.0


def rotated_s_minus(rho: float, sigma: float) -> np.ndarray:
    """S^-(rho, sigma) = U S^- U^dag with U = Rz(sigma) Ry(rho): the lowering
    operator rotated around the Bloch ball, i.e. decay toward the pure state at
    Bloch direction n = (sin rho cos sigma, sin rho sin sigma, cos rho).
    (rho, sigma) = (0, 0) recovers S^- = |0><1|."""
    U = expm(-1j * sigma / 2 * _SZ) @ expm(-1j * rho / 2 * _SY)
    return U @ S_MINUS @ U.conj().T


def _build_model6(rho: float, sigma: float):
    # H = J ZZ ; jump sqrt(gamma) S^-(rho, sigma) (one-qubit), J = 1, gamma = 1
    J = 1.0
    H2 = J * _ZZ()
    jumps1 = [np.sqrt(MODEL6_GAMMA) * rotated_s_minus(rho, sigma)]
    return None, H2, jumps1, []


# https://journals.aps.org/pra/pdf/10.1103/PhysRevA.94.012341
# model7 (added 2026-07, no version bump: existing model data is unchanged).
# Anisotropic XY(Z) bond with a transverse Z field and a single finite-temperature
# lowering/raising jump:
#   H1 = omega Z
#   H2 = (1+gamma) 1/2 J XX + (1-gamma) 1/2 J YY + delta J ZZ   (gamma = XY anisotropy)
#   jump L1 = Gamma ((n+1) 1/2 S^- + n S^+)   (one-qubit; amplitude includes the rate)
# Five parameter sets (model7a..model7e) share these terms; they differ only in
# which two parameters vary on the scan grid and in the values of the fixed ones.
def _model7_terms(omega: float, J: float, gamma: float, delta: float,
                  Gamma: float, n: float):
    """(H1, H2, jumps1, jumps2) for the model7 family at a given parameter point."""
    H1 = omega * _SZ
    H2 = ((1.0 + gamma) * 0.5 * J * np.kron(_SX, _SX)
          + (1.0 - gamma) * 0.5 * J * np.kron(_SY, _SY)
          + delta * J * np.kron(_SZ, _SZ))
    jumps1 = [Gamma * ((n + 1.0) * 0.5 * S_MINUS + n * S_PLUS)]
    return H1, H2, jumps1, []


def _make_model7_gamma_delta(omega: float, n: float, Gamma: float, J: float):
    """build(gamma, delta) for the gamma-delta scan variants (model7a..model7d);
    omega, n, Gamma, J are fixed."""
    def build(gamma: float, delta: float):
        return _model7_terms(omega, J, gamma, delta, Gamma, n)
    return build


def _make_model7_gamma_n(omega: float, Gamma: float, J: float, delta: float):
    """build(gamma, n) for the gamma-n scan variant (model7e); omega, Gamma, J,
    delta are fixed."""
    def build(gamma: float, n: float):
        return _model7_terms(omega, J, gamma, delta, Gamma, n)
    return build


# All models but model10-15 (1D chains, dim=1) use dim=2; all use the per-point
# adaptive Trotter step (dt=None -> choose_dt).  Models 1-4 share H = J ZZ + h X; models 1-2 relax the lpdo_max
# path from |+>^N (the transverse-field / X-basis dynamics sit far from a |0>^N
# start), as do the |-><+| models 3-4.  model5 keeps the |0>^N start of the old
# Heisenberg model3.
MODELS: dict[str, ModelSpec] = {
    'model1': ModelSpec(
        name='model1',
        title=r'$H=J\,ZZ + h\,X$,  jump $\sqrt{\gamma}\,S^-$  (J=1)',
        p1_name='h',     p1_label=r'$h$',       p1_vals=_arange(-2, 2, 0.2),
        p2_name='gamma', p2_label=r'$\gamma$',  p2_vals=_arange(0, 10, 0.2),
        build=_build_model1, lpdo_init='plus'),
    'model2': ModelSpec(
        name='model2',
        title=r'$H=J\,ZZ + h\,X$,  jump $\sqrt{\gamma}\,|{-}\rangle\langle{+}|$'
              r'  (J=1)',
        p1_name='h',     p1_label=r'$h$',       p1_vals=_arange(-2, 2, 0.2),
        p2_name='gamma', p2_label=r'$\gamma$',  p2_vals=_arange(0, 10, 0.2),
        build=_build_model2, lpdo_init='plus'),
    'model3': ModelSpec(
        name='model3',
        title=r"$H=J\,ZZ$,  jumps $\sqrt{\gamma}\,|{-}\rangle\langle{+}|,\ "
              r"\sqrt{\gamma'}\,Z$  (J=1, h=0)",
        p1_name='gamma',   p1_label=r'$\gamma$',   p1_vals=_arange(0, 10, 0.2),
        p2_name='gamma_p', p2_label=r"$\gamma'$",  p2_vals=_arange(0, 10, 0.2),
        build=_build_model3, lpdo_init='plus'),
    'model4': ModelSpec(
        name='model4',
        title=r"$H=J\,ZZ + 1.5\,X$,  jumps $\sqrt{\gamma}\,|{-}\rangle\langle{+}|,\ "
              r"\sqrt{\gamma'}\,Z$  (J=1, h=1.5)",
        p1_name='gamma',   p1_label=r'$\gamma$',   p1_vals=_arange(0, 10, 0.2),
        p2_name='gamma_p', p2_label=r"$\gamma'$",  p2_vals=_arange(0, 10, 0.2),
        build=_build_model4, lpdo_init='plus'),
    # model5 is the old (2.x) model3 Heisenberg model with gamma extended to 20.
    'model5': ModelSpec(
        name='model5',
        title=r'$H=J_x XX + J_y YY + J_z ZZ$,  jump $\sqrt{\gamma}\,S^-$  '
              r'($J_z=1,\ J_x=0.9$)',
        p1_name='J_y',   p1_label=r'$J_y$',     p1_vals=_arange(0, 4, 0.2),
        p2_name='gamma', p2_label=r'$\gamma$',  p2_vals=_arange(0, 20, 0.2),
        build=_build_model5),
    # model6 (added 2026-07, no version bump: existing model data is unchanged):
    # H = J ZZ with the S^- jump rotated around the Bloch ball; the scan axes
    # are the rotation angles rho, sigma in [0, pi/2] step pi/100 (51 x 51).
    'model6': ModelSpec(
        name='model6',
        title=r'$H=J\,ZZ$,  jump $\sqrt{\gamma}\,S^-(\rho,\sigma)$  '
              r'(J=1, $\gamma$=1)',
        p1_name='rho',   p1_label=r'$\rho$',
        p1_vals=_arange(0, np.pi / 2, np.pi * 1e-2),
        p2_name='sigma', p2_label=r'$\sigma$',
        p2_vals=_arange(0, np.pi / 2, np.pi * 1e-2),
        build=_build_model6),
    # model7 (added 2026-07): anisotropic XY(Z) bond H2 = (1+gamma)/2 J XX +
    # (1-gamma)/2 J YY + delta J ZZ with field H1 = omega Z and a single
    # finite-T jump L = Gamma((n+1)/2 S^- + n S^+).  model7a..model7d scan the
    # anisotropy gamma against the ZZ ratio delta (both 0..0.95 step 0.05, 20x20)
    # at fixed (omega, n, Gamma, J); model7e scans gamma against the temperature
    # occupation n (0..0.05 step 0.005, 11 values) at fixed delta=0.5, J=0.1.
    'model7a': ModelSpec(
        name='model7a',
        title=r'$H=\omega Z+\frac{(1+\gamma)}{2}J\,XX+\frac{(1-\gamma)}{2}J\,YY'
              r'+\delta J\,ZZ$,  jump $\Gamma(\frac{n{+}1}{2}S^-{+}nS^+)$'
              r'  ($\omega{=}1,\ n{=}0,\ \Gamma{=}0.05,\ J{=}0.05$)',
        p1_name='gamma', p1_label=r'$\gamma$', p1_vals=_arange(0, 0.95, 0.05),
        p2_name='delta', p2_label=r'$\delta$', p2_vals=_arange(0, 0.95, 0.05),
        build=_make_model7_gamma_delta(omega=1.0, n=0.0, Gamma=0.05, J=0.05)),
    'model7b': ModelSpec(
        name='model7b',
        title=r'$H=\omega Z+\frac{(1+\gamma)}{2}J\,XX+\frac{(1-\gamma)}{2}J\,YY'
              r'+\delta J\,ZZ$,  jump $\Gamma(\frac{n{+}1}{2}S^-{+}nS^+)$'
              r'  ($\omega{=}1,\ n{=}0.05,\ \Gamma{=}0.05,\ J{=}0.05$)',
        p1_name='gamma', p1_label=r'$\gamma$', p1_vals=_arange(0, 0.95, 0.05),
        p2_name='delta', p2_label=r'$\delta$', p2_vals=_arange(0, 0.95, 0.05),
        build=_make_model7_gamma_delta(omega=1.0, n=0.05, Gamma=0.05, J=0.05)),
    'model7c': ModelSpec(
        name='model7c',
        title=r'$H=\omega Z+\frac{(1+\gamma)}{2}J\,XX+\frac{(1-\gamma)}{2}J\,YY'
              r'+\delta J\,ZZ$,  jump $\Gamma(\frac{n{+}1}{2}S^-{+}nS^+)$'
              r'  ($\omega{=}1,\ n{=}0,\ \Gamma{=}0.05,\ J{=}0.05$)',
        p1_name='gamma', p1_label=r'$\gamma$', p1_vals=_arange(0, 0.95, 0.05),
        p2_name='delta', p2_label=r'$\delta$', p2_vals=_arange(0, 0.95, 0.05),
        build=_make_model7_gamma_delta(omega=1.0, n=0.0, Gamma=0.05, J=0.05)),
    'model7d': ModelSpec(
        name='model7d',
        title=r'$H=\omega Z+\frac{(1+\gamma)}{2}J\,XX+\frac{(1-\gamma)}{2}J\,YY'
              r'+\delta J\,ZZ$,  jump $\Gamma(\frac{n{+}1}{2}S^-{+}nS^+)$'
              r'  ($\omega{=}1,\ n{=}0.01,\ \Gamma{=}0.05,\ J{=}0.1$)',
        p1_name='gamma', p1_label=r'$\gamma$', p1_vals=_arange(0, 0.95, 0.05),
        p2_name='delta', p2_label=r'$\delta$', p2_vals=_arange(0, 0.95, 0.05),
        build=_make_model7_gamma_delta(omega=1.0, n=0.01, Gamma=0.05, J=0.1)),
    'model7e': ModelSpec(
        name='model7e',
        title=r'$H=\omega Z+\frac{(1+\gamma)}{2}J\,XX+\frac{(1-\gamma)}{2}J\,YY'
              r'+\delta J\,ZZ$,  jump $\Gamma(\frac{n{+}1}{2}S^-{+}nS^+)$'
              r'  ($\omega{=}1,\ \delta{=}0.5,\ \Gamma{=}0.05,\ J{=}0.1$)',
        p1_name='gamma', p1_label=r'$\gamma$', p1_vals=_arange(0, 0.95, 0.05),
        p2_name='n',     p2_label=r'$n$',      p2_vals=_arange(0, 0.05, 0.005),
        build=_make_model7_gamma_n(omega=1.0, Gamma=0.05, J=0.1, delta=0.5)),
    # model8 (added 2026-09): model3 + longitudinal field h Z, gamma fixed at
    # MODEL8_GAMMA; scan the field h against the dephasing gamma' (51 x 51).
    'model8': ModelSpec(
        name='model8',
        title=r"$H=J\,ZZ + h\,Z$,  jumps $\sqrt{\gamma}\,|{-}\rangle\langle{+}|,\ "
              r"\sqrt{\gamma'}\,Z$  (J=1, $\gamma$=2)",
        p1_name='h',       p1_label=r'$h$',        p1_vals=_arange(0, 20, 0.4),
        p2_name='gamma_p', p2_label=r"$\gamma'$",  p2_vals=_arange(0, 20, 0.4),
        build=_build_model8, lpdo_init='plus'),
    # model10 (added 2026-09): the Shibata-Katsura dissipative quantum Ising
    # chain (https://arxiv.org/abs/1904.12505), a 1D model (dim=1); scan the
    # field noise Delta1 against the coupling noise Delta2 (51 x 51).
    'model10': ModelSpec(
        name='model10',
        title=r"$H=-J\,ZZ-h\,X$,  jumps $\sqrt{\Delta_1}\,X,\ "
              r"\sqrt{\Delta_2}\,ZZ$  (J=h=1, 1D chain; Shibata-Katsura)",
        p1_name='delta1', p1_label=r'$\Delta_1$', p1_vals=_arange(0, 2.5, 0.05),
        p2_name='delta2', p2_label=r'$\Delta_2$', p2_vals=_arange(0, 2.5, 0.05),
        build=_build_model10, dim=1),
    # model11-13 (added 2026-10): XXZ chain + on-site Z dephasing + S^- decay,
    # Delta = -2 / 0 / 1 (MODEL_XXZ_DELTA), a 1D model (dim=1); scan the decay
    # gamma_1 against the dephasing gamma (11 x 11).  |0>^N is the NESS for
    # gamma_1 > 0, so the lpdo_max path starts from |+>^N.
    **{name: ModelSpec(
        name=name,
        title=(r'$H=J\,(XX+YY'
               + ({0.0: '', 1.0: '+ZZ', -1.0: '-ZZ'}.get(delta, rf'{delta:+g}\,ZZ'))
               + ')$,  '
               r'jumps $\sqrt{\gamma_1}\,S^-,\ \sqrt{\gamma}\,Z$  '
               rf'(J=1, $\Delta={delta:g}$, 1D chain)'),
        p1_name='gamma_1', p1_label=r'$\gamma_1$', p1_vals=_arange(0, 2, 0.2),
        p2_name='gamma',   p2_label=r'$\gamma$',   p2_vals=_arange(0, 2, 0.2),
        build=_make_model_xxz(delta), dim=1, lpdo_init='plus')
       for name, delta in MODEL_XXZ_DELTA.items()},
    # model14 / model15 (added 2026-10, redefined 2026-10-16, grid v3
    # 2026-10-20): transverse-field Ising chain + S^- decay + Z dephasing,
    # gamma_2 = 0 / 1 (MODEL_TFIM_GAMMA_2), a 1D model (dim=1); scan the decay
    # gamma_1 against the field h (16 x 14).
    **{name: ModelSpec(
        name=name,
        title=(r'$H=J\,ZZ + h\,X$,  jumps $\sqrt{\gamma_1}\,S^-,\ '
               r'\sqrt{\gamma_2}\,Z$  '
               rf'(J=1, $\gamma_2={g2:g}$, 1D chain)'),
        p1_name='gamma_1', p1_label=r'$\gamma_1$', p1_vals=_arange(0, 3, 0.2),
        p2_name='h',       p2_label=r'$h$',        p2_vals=_arange(0, 1.3, 0.1),
        build=_make_model_tfim(g2), dim=1, lpdo_init='plus')
       for name, g2 in MODEL_TFIM_GAMMA_2.items()},
    # model16 (added 2026-10-16): the all-to-all Rydberg gas of arXiv:2505.05202
    # + Z dephasing, as the dimer patch (dim = 1/2, see _build_model16); scan
    # the detuning Delta across the mean-field phases against the dephasing
    # gamma_phi (16 x 11).  |0>^N (all atoms in the ground state) starts the
    # lpdo_max path.
    'model16': ModelSpec(
        name='model16',
        title=(r'$H=\frac{\Omega}{2}\sum X-\Delta\sum n+\frac{V}{N-1}\sum_{l<k}'
               r'n_l n_k$,  jumps $\sqrt{\gamma}\,S^-,\ \sqrt{\gamma_\phi}\,Z$  '
               r'($\Omega$=1.5, $V$=10, $\gamma$=1, all-to-all; arXiv:2505.05202)'),
        p1_name='delta',     p1_label=r'$\Delta$',        p1_vals=_arange(2, 5, 0.2),
        p2_name='gamma_phi', p2_label=r'$\gamma_\phi$',   p2_vals=_arange(0, 1, 0.1),
        build=_build_model16, dim=MODEL_RYD_DIM, lpdo_init='zero'),
    # dicke_N5 / N10 / N20 / N100 / N1000 (added 2026-11-09, N5 / N20 2026-11-12): the atom-only open Dicke
    # model of dicke_lindbladian.md + Z dephasing, as the N-dependent dimer
    # patch (dim = 1/2, see _make_model_dicke); scan lam/lam_c against
    # gamma_phi (21 x 11).
    **{name: ModelSpec(
        name=name,
        title=(r'atom-only open Dicke: $L=\frac{\lambda}{\sqrt{N}}\sum_i(c_-\sigma^-_i'
               r'+c_+\sigma^+_i)$, $\kappa D[L]$ + $\gamma_\phi D[Z]$  '
               rf'($N={n}$, $\omega=\kappa=1$, $\omega_0={MODEL_DICKE_OMEGA0:g}$, '
               r'all-to-all)'),
        p1_name='lam_ratio', p1_label=r'$\lambda/\lambda_c$', p1_vals=_arange(0, 2, 0.1),
        p2_name='gamma_phi', p2_label=r'$\gamma_\phi$',       p2_vals=_arange(0, 1, 0.1),
        build=_make_model_dicke(n), dim=MODEL_DICKE_DIM, lpdo_init='zero')
       for name, n in MODEL_DICKE_N.items()},
    # dicke_dec_N<N> / dicke_dec_k025_N<N> (added 2026-11-12): the same patch
    # with individual decay gamma_down instead of gamma_phi (= 0), kappa = 1 /
    # 0.25 (see _make_model_dicke_dec); scan lam/lam_c against gamma_down (21 x 16).
    # dicke_dec_deph_N<N> / dicke_dec_k025_deph_N<N>: the same with the tied
    # dephasing 4 gamma_phi = 0.5 gamma_down.
    **{name: ModelSpec(
        name=name,
        title=(r'atom-only open Dicke + decay: $L=\frac{\lambda}{\sqrt{N}}\sum_i(c_-\sigma^-_i'
               r'+c_+\sigma^+_i)$, $\kappa D[L]$ + $\gamma_\downarrow D[\sigma^-]$  '
               rf'($N={n}$, $\omega={MODEL_DICKE_OMEGA:g}$, $\kappa={kappa:g}$, '
               rf'$\omega_0={MODEL_DICKE_OMEGA0:g}$, $4\gamma_\phi={r:g}\,\gamma_\downarrow$, '
               r'all-to-all)'),
        p1_name='lam_ratio', p1_label=r'$\lambda/\lambda_c$', p1_vals=_arange(0, 2, 0.1),
        p2_name='gamma_down', p2_label=r'$\gamma_\downarrow$', p2_vals=_arange(0, 0.3, 0.02),
        build=_make_model_dicke_dec(n, kappa=kappa, deph_ratio=r), dim=MODEL_DICKE_DIM,
        lpdo_init='zero')
       for name, (fam, n, kappa, r) in MODEL_DICKE_DEC_N.items()},
}
# model3x (added 2026-10, no version bump: model3 is unchanged): model3 with
# gamma extended to 16 (81 x 51), for the seeded rate pipeline.  Its first 51
# gamma values are model3's, so model3's per-point files (pt_<ix>_<iy>) are
# valid model3x files under the same names (scripts/rate_seeded_import.py).
MODELS['model3x'] = replace(MODELS['model3'], name='model3x',
                            p1_vals=_arange(0, 16, 0.2))
# model14x (added 2026-12-03, no version bump: model14 is unchanged): model14
# with gamma_1 extended to 16 (81 x 14), to look for a zero-rate line at
# h > 0.  The Pauli frame has none there (its Z(x)Z column costs 2h at every
# gamma_1, because the S^- decay of Z is cancelled by its leak into I).  Its
# first 16 gamma_1 values are model14's, so model14's per-point files of the
# complex-rate pipeline (any stride) are valid model14x files under the same
# names (scripts/submit_model14x_rate.sh copies them).
MODELS['model14x'] = replace(MODELS['model14'], name='model14x',
                             p1_vals=_arange(0, 16, 0.2))


# model17 (added 2026-12-04, no version bump: no existing model changes): the
# dissipative Ising model of Overbeck, Maghrebi, Gorshkov & Weimer,
# "Multicritical behavior in dissipative Ising models", arXiv:1606.08863 (Eqs. 1-2):
#     H = Delta sum_i sigma_z^i - J sum_<ij> sigma_x^i sigma_x^j,   jumps sqrt(gamma) sigma_-^i
# (decay toward sigma_z = -1, the ground state of the field; global Z2:
# sigma_x -> -sigma_x).  In repo conventions S^- = |0><1| decays toward Z = +1,
# so the paper's operators map as sigma_x -> X, sigma_y -> -Y, sigma_z -> -Z (a
# pi rotation about x, an automorphism): H = -Delta sum Z - J sum XX, jump S^-.
# SCALED AXES: on a lattice of coordination z the bond generator holds J XX,
# Delta/z of the field and gamma/z of the decay on each site, so it depends
# only on (gamma/zJ, Delta/zJ) -- the paper's own axes -- for EVERY lattice.
# build(g, d) takes g = gamma/(zJ), d = Delta/(zJ) and returns the terms of a
# z = 2 chain (dim = 1) with Delta = 2d, gamma = 2g, J = 1, whose bond
# generator is that of any z.  (The Trotter-lattice paths of this module would
# simulate that 1D chain; only the bond generator is meant to be used.)
# Mean field (product states; the paper's variational u2 = 0 line as z -> oo):
# FM for g^2 < 16 d (1 - d); variational tricritical point (d, g) = (0.22,
# 1.66) at infinite dimension, one-loop RG in d = 3: (0.023, 0.35).
# Grid: g in [0, 8] step 0.2 (41) x d in [0, 1.2] step 0.05 (25): 1025 points.
MODEL17_J = 1.0
MODEL17_Z = 2                          # the chain used to carry the bond generator
MODEL17_TC_INF = (0.22, 1.66)          # (Delta/zJ, gamma/zJ), variational, d = oo
MODEL17_TC_3D = (0.023, 0.35)          # one-loop RG, d = 3


def _build_model17(g: float, d: float):
    """build(gamma/zJ, Delta/zJ) of the arXiv:1606.08863 dissipative Ising model."""
    H1 = -(MODEL17_Z * d) * _SZ                              # -Delta Z
    H2 = -MODEL17_J * np.kron(_SX, _SX)                      # -J XX
    jumps1 = [np.sqrt(MODEL17_Z * g) * S_MINUS]              # sqrt(gamma) |0><1|
    return H1, H2, jumps1, []


def model17_mean_field_g(d) -> np.ndarray:
    """Mean-field FM/PM boundary g = gamma/zJ = 4 sqrt(d (1 - d)) (nan outside 0 < d < 1)."""
    d = np.asarray(d, float)
    with np.errstate(invalid='ignore'):
        return np.where((d >= 0) & (d <= 1), 4.0 * np.sqrt(d * (1.0 - d)), np.nan)


MODELS['model17'] = ModelSpec(
    name='model17',
    title=(r'$H=\Delta\sum\sigma_z-J\sum\sigma_x\sigma_x$, jump $\sqrt{\gamma}\,\sigma_-$  '
           r'(arXiv:1606.08863; axes $\gamma/zJ$, $\Delta/zJ$, any lattice)'),
    p1_name='g', p1_label=r'$\gamma/zJ$', p1_vals=_arange(0, 8, 0.2),
    p2_name='d', p2_label=r'$\Delta/zJ$', p2_vals=_arange(0, 1.2, 0.05),
    build=_build_model17, dim=MODEL17_Z // 2, lpdo_init='zero')


# ryd_V3 / ryd_V10 (added 2026-12-12, no version bump: no existing model
# changes): the nearest-neighbour Rydberg chain of the atom-array simulators
# with on-site Z dephasing and NO decay (simulator regime: the decay of the
# Rydberg state is about a thousand times weaker than the drive),
#   H = sum_l [ (Omega/2) X_l - Delta n_l ] + V sum_<lk> n_l n_k,
#   jump sqrt(gamma_phi) Z_l                                   (one-qubit)
# with n = |1><1| (|1> = Rydberg, as model16) and Omega = 1 the unit.  With
# n = (1 - Z)/2 this is the mixed-field Ising chain
#   H = (V/4) sum ZZ + (Omega/2) sum X + (Delta/2 - z V/4) sum Z + const,
# antiferromagnetic, with the longitudinal field vanishing at Delta = z V/2
# (= V on the chain).  At Omega = 0 the Z2-ordered phase is 0 < Delta < 2V; for
# V = 3 the whole ordered dome lies in the window, for V = 10 (strong
# blockade) only its lower edge.
# Grid: Delta in [-2, 8] step 0.25 (41) x gamma_phi in [0, 1.6] step 0.1 (17),
# 697 points per V.  gamma_phi stops at 1.6: the coherences decay at 2
# gamma_phi, so the Rabi oscillation is overdamped from gamma_phi = Omega on
# and the window ends a little inside that regime.  The first scan
# (scripts/rydberg_rate_worker.py) takes every second point (stride 2:
# 21 x 9 = 189 per V).
MODEL_RYDC_OMEGA = 1.0
MODEL_RYDC_Z = 2                       # chain
MODEL_RYDC_V = {'ryd_V3': 3.0, 'ryd_V10': 10.0}


def _make_model_ryd_chain(V: float):
    def build(delta: float, gamma_phi: float):
        # H1 = Omega/2 X - Delta n ; H2 = V n n ; jump sqrt(gamma_phi) Z
        H1 = 0.5 * MODEL_RYDC_OMEGA * _SX - delta * _N_RYD
        H2 = V * np.kron(_N_RYD, _N_RYD)
        jumps1 = [np.sqrt(gamma_phi) * _SZ]
        return H1, H2, jumps1, []
    return build


for _name, _V in MODEL_RYDC_V.items():
    MODELS[_name] = ModelSpec(
        name=_name,
        title=(r'$H=\frac{\Omega}{2}\sum X-\Delta\sum n+V\sum_{\langle lk\rangle}'
               r'n_l n_k$,  jump $\sqrt{\gamma_\phi}\,Z$  '
               rf'($\Omega$=1, $V$={_V:g}, chain, no decay)'),
        p1_name='delta',     p1_label=r'$\Delta/\Omega$',      p1_vals=_arange(-2, 8, 0.25),
        p2_name='gamma_phi', p2_label=r'$\gamma_\phi/\Omega$', p2_vals=_arange(0, 1.6, 0.1),
        build=_make_model_ryd_chain(_V), dim=MODEL_RYDC_Z // 2, lpdo_init='zero')
del _name, _V


# xyz_g025 / xyz_g1 (added 2026-12-24, no version bump: no existing model
# changes): the dissipative XYZ model of Lee, Gopalakrishnan & Lukin,
# PRL 110, 257204 (2013) (cluster mean field: Jin et al., PRX 6, 031011 (2016)),
#     H = sum_<ij> (Jx X X + Jy Y Y + Jz Z Z),   jumps sqrt(gamma) sigma_-^i.
# The paper's sigma_- (decay to sigma_z = -1) maps to the repo's S^- = |0><1|
# by a pi rotation about x, which leaves XX, YY, ZZ unchanged.
# SCALED AXES: there is no one-site Hamiltonian term, so on a lattice of
# coordination z the bond generator holds the XYZ coupling and gamma/z of the
# decay on each site: it depends only on (Jx, Jy, Jz, g = gamma/z) for EVERY
# lattice.  Jz = 1 is the unit; the model fixes g; build(Jx, Jy) returns the
# terms of a z = 2 chain (dim = 1) with gamma = 2 g.
# Mean field (derived 2026-12-24; linearised Bloch equations about the
# all-down state, eigenvalues -gamma/2 +- 2 z sqrt((Jx - Jz)(Jz - Jy))):
# FM iff (Jx - Jz)(Jz - Jy) > (g/4)^2, exact as z -> oo at fixed g.  Check:
# Jx = 0.9, Jz = 1, gamma = 1, z = 4 gives Jy_c = 1 + 1/25.6 = 1.039 (Jin et
# al.'s mean-field line; verified against the numerical Jacobian of the
# one-site Bloch flow on the whole grid, both g).  Exact symmetry Jx <-> Jy (rotation by pi/2
# about z; S^- only picks up a phase), so the rate map is mirror-symmetric
# about the diagonal: a free noise check, and the min over the pair is a
# certified bound.
# g = 0.25 is the 2D literature value (gamma = 1, z = 4); there the MF
# boundary hugs the lines Jx = 1, Jy = 1 (offset 1/256).  g = 1 moves it away
# from them (offset 1/16, e.g. Jx = 1.25 at Jy = 0.75), so a kink on the MF
# line can be told from one on the U(1) lines Jx = Jz, Jy = Jz.
# Grid: Jx, Jy in [0, 2] step 0.05 (41 x 41); the first scan takes stride 2.
MODEL_XYZ_JZ = 1.0
MODEL_XYZ_Z = 2                        # the chain used to carry the bond generator
MODEL_XYZ_G = {'xyz_g025': 0.25, 'xyz_g1': 1.0}


def _make_model_xyz(g: float):
    def build(jx: float, jy: float):
        H2 = (jx * np.kron(_SX, _SX) + jy * np.kron(_SY, _SY)
              + MODEL_XYZ_JZ * np.kron(_SZ, _SZ))
        jumps1 = [np.sqrt(MODEL_XYZ_Z * g) * S_MINUS]          # sqrt(gamma) |0><1|
        return None, H2, jumps1, []
    return build


def xyz_mean_field_jy(jx, g: float) -> np.ndarray:
    """Mean-field FM/PM boundary Jy(Jx) = Jz - (g/4)^2 / (Jx - Jz) (Jz = 1;
    both branches, nan at Jx = Jz).  FM between the branch and the line Jy = Jz."""
    jx = np.asarray(jx, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(jx - MODEL_XYZ_JZ) > 1e-12,
                        MODEL_XYZ_JZ - (g / 4.0) ** 2 / (jx - MODEL_XYZ_JZ), np.nan)


for _name, _g in MODEL_XYZ_G.items():
    MODELS[_name] = ModelSpec(
        name=_name,
        title=(r'$H=\sum_{\langle ij\rangle}(J_x XX+J_y YY+J_z ZZ)$, jump $\sqrt{\gamma}\,\sigma_-$  '
               rf'($J_z$=1, $\gamma/z$={_g:g}, any lattice; PRL 110, 257204)'),
        p1_name='jx', p1_label=r'$J_x/J_z$', p1_vals=_arange(0, 2, 0.05),
        p2_name='jy', p2_label=r'$J_y/J_z$', p2_vals=_arange(0, 2, 0.05),
        build=_make_model_xyz(_g), dim=MODEL_XYZ_Z // 2, lpdo_init='zero')
del _name, _g


# hcb_g01 (added 2026-12-26, no version bump: no existing model changes): the
# driven-dissipative Bose-Hubbard lattice in the hard-core limit, in the
# rotating frame of the drive (b = |0><1| = S^-, n = |1><1|):
#     H = -J sum_<ij> (b_i^dag b_j + h.c.) - Delta sum_i n_i
#         + (Omega/2) sum_i (b_i + b_i^dag),      jumps sqrt(gamma) b_i
#       = -(J/2) sum_<ij> (XX + YY) + (Delta/2) sum Z + (Omega/2) sum X + const.
# The only two-site term is the hopping, so (as model17 / xyz) the bond
# generator depends only on d = Delta/zJ, w = Omega/zJ, g = gamma/zJ for every
# lattice.  hcb_terms(d, w, g) returns the terms of a z = 2 chain with J = 1,
# Delta = 2d, Omega = 2w, gamma = 2g.  (Only the bond generator is meant to be
# used.)  Predictions made BEFORE any rate was computed
# (scripts/hcb_predict.py, results_hcb_predict/, 2026-12-26):
#   * rescaled Pauli has one kink line, d = 0 (fails filter test 3);
#   * the exact level crossing of the bond Hamiltonian is the ellipse
#     d^2 + w^2/2 = 1 (antisymmetric pair state, dark to the uniform drive);
#     the exceptional points of the bond generator sit on it at small g;
#   * the oscillation bound kinks on a larger, g-dependent arch;
#   * mean-field bistability (roots of mz((d+mz)^2 + g^2/4 + w^2/2) =
#     (d+mz)^2 + g^2/4) is a thin tongue in -0.8 < d < 0.05, w < 0.75 at
#     g = 0.1, one-sided in d, on none of the lines above.
# Added the same day, still before any rate (scripts/hcb_meanfield.py):
#   * the uniform mean-field state has a static finite-wavevector (mostly
#     staggered) instability in a lobe 0.1 < d < 0.9, 0.65 < w < 1.4 at
#     g = 0.1 (smaller at g = 0.25, gone at g = 0.5); two-sublattice dynamics
#     reach a staggered steady state there (|psi_A - psi_B| up to 0.59), with
#     a coexistence margin below it.  Upper edge at small g: w^2 = 8 d (1 - d),
#     where the staggered mode is resonant (d = <Z>).  One-sided, d > 0;
#   * the ellipse is exact for the lattice: on rings of 2, 4, 6, 8 sites the
#     highest level of H is degenerate between momentum 0 and pi on it (the
#     outermost of N/2 crossings).  It runs through the middle of the lobe
#     and is not its boundary.
#   Literature (checked the same day): the lobe is the known canted
#   antiferromagnetic mean-field phase of exactly this model (Wilson et al.,
#   PRA 94, 033801 (2016), with limit cycles and an incommensurate region
#   inside it; in 1D only short-range order survives).  The ellipse is the
#   factorising-field line of the XX antiferromagnet in a tilted field
#   (Dmitriev, Krivnov, PRB 70, 144414 (2004), their "classical line"): the
#   highest state of H is an exact staggered product state there.  It is not
#   a phase transition, and no driven-dissipative paper was found that
#   mentions it.
#   Prediction: a non-Pauli kink, if any, sits on the ellipse on both signs of
#   d; the rate does not trace the lobe.  A one-sided kink on the lobe edge
#   would contradict the spectral rule in the interesting direction.
# Grid: d in [-1.6, 1.6] step 0.05 (65) x w in [0, 2] step 0.05 (41); the
# first scan takes every second point (33 x 21 = 693), symmetric about d = 0.
MODEL_HCB_J = 1.0
MODEL_HCB_Z = 2                        # the chain used to carry the bond generator
MODEL_HCB_G = {'hcb_g01': 0.1}


def hcb_terms(d: float, w: float, g: float):
    """(H1, H2, jumps1, jumps2) at Delta/zJ = d, Omega/zJ = w, gamma/zJ = g."""
    H1 = -(MODEL_HCB_Z * d) * _N_RYD + 0.5 * (MODEL_HCB_Z * w) * _SX   # -Delta n + (Omega/2) X
    H2 = -0.5 * MODEL_HCB_J * (np.kron(_SX, _SX) + np.kron(_SY, _SY))  # -J (b^dag b + h.c.)
    jumps1 = [np.sqrt(MODEL_HCB_Z * g) * S_MINUS]                      # sqrt(gamma) b
    return H1, H2, jumps1, []


def _make_model_hcb(g: float):
    def build(d: float, w: float):
        return hcb_terms(d, w, g)
    return build


for _name, _g in MODEL_HCB_G.items():
    MODELS[_name] = ModelSpec(
        name=_name,
        title=(r'$H=-J\sum_{\langle ij\rangle}(b_i^\dagger b_j+{\rm h.c.})-\Delta\sum n'
               r'+\frac{\Omega}{2}\sum(b+b^\dagger)$, jump $\sqrt{\gamma}\,b$  '
               rf'(hard core, $\gamma/zJ$={_g:g}, any lattice)'),
        p1_name='d', p1_label=r'$\Delta/zJ$', p1_vals=_arange(-1.6, 1.6, 0.05),
        p2_name='w', p2_label=r'$\Omega/zJ$', p2_vals=_arange(0, 2, 0.05),
        build=_make_model_hcb(_g), dim=MODEL_HCB_Z // 2, lpdo_init='zero')
del _name, _g


# ---------------------------------------------------------------------------
#  Stored quantities and figure layout (shared by collect / refine_collect)
# ---------------------------------------------------------------------------
# (key, label, group letter, is_framability)
QUANTITIES = [
    ('sign_opt',  'Sign problem (min)',         'a', False),
    ('lpdo',      'NESS LPDO bond entropy',      'a', False),
    ('lpdo_max',  'max LPDO bond entropy (path)','a', False),
    ('lind_rate', 'Liouvillian gap',             'a', False),
    ('mag_z',     r'$\langle Z\rangle$',         'b', False),
    ('mag_x',     r'$\langle X\rangle$',        'b', False),
    ('ss_vn',     'NESS VN entropy',            'b', False),
    ('neg',       'NESS negativity',            'b', False),
    ('stab_fra',  'Stabilizer-3 framability',   'c', True),
    ('pauli_fra', 'Pauli framability',          'c', True),
    ('opt_fra_4', 'Opt framability H (d=4)',    'd', True),
    ('opt_fra_6', 'Opt framability H (d=6)',    'd', True),
    ('gamma_ch1', 'max Janek',                  'd', True),
    ('prod_fra_10', r'Product-state fra ($\chi$=10)', 'e', True),
    ('prod_fra_20', r'Product-state fra ($\chi$=20)', 'e', True),
    ('prod_fra_40', r'Product-state fra ($\chi$=40)', 'e', True),
    ('sch_fra_4', 'Opt Schrod fra (d=4)',       'f', True),
    ('sch_fra_6', 'Opt Schrod fra (d=6)',       'f', True),
    ('sch_fra_8', 'Opt Schrod fra (d=8)',       'f', True),
    ('deph_heis_fra_4',  'Deph opt fra H (d=4)', 'g', True),
    ('deph_schro_fra_4', 'Deph opt fra S (d=4)', 'g', True),
]

# opt_fra_4 / opt_fra_6 are the only quantities refined (neighbour-seeded).
FRA_REFINE_KEYS = {'opt_fra_4': 'opt_S_4', 'opt_fra_6': 'opt_S_6'}


if __name__ == '__main__':
    import time
    m = MODELS['model1']
    p1, p2 = 2.0, 1.0
    print(f'[self-test] {m.name}: {m.p1_name}={p1} {m.p2_name}={p2}  '
          f'grid {m.N_X}x{m.N_Y}={m.N_TOTAL}', flush=True)
    t0 = time.perf_counter()
    res = compute_point(m, p1, p2, fra_restarts=3, fra_maxfev_4=300,
                        fra_maxfev_6=150, sign_restarts=5, ch1_restarts=8,
                        sch_restarts=2, sch_maxfev=200, verbose=True)
    print(f'{"-"*50}')
    for k, _, _, _ in QUANTITIES:
        print(f'  {k:12s} = {res[k]:.6f}')
    print(f'  elapsed = {time.perf_counter() - t0:.1f}s')
