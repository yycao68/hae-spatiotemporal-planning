"""Terminal safety of the HAE Level-4 fallback: exact worst-case stopping distance and the
L4-policy-induced robust safe set.

Plant (longitudinal):   s' = v,   v' = a + d(t),   a' = j(t),   |d(t)| <= delta,
with a the commanded acceleration and d an additive acceleration disturbance (lag, grade,
point-mass residual). The L4 policy is a HYBRID policy:
  1. ramp   j = -J_E until the commanded acceleration reaches A_MIN (time tau1 = (a0 - A_MIN)/J_E);
  2. hold   a = A_MIN while v > 0;
  3. stop   at the first time v reaches 0, switch to
  4. brake-hold: v == 0 for t >= t_stop. Assumption (H): the holding brake can reject any
     |d| <= delta (static braking capacity >= delta); here delta = 0.5 m/s^2.
It needs delta < |A_MIN| (the vehicle decelerates under every admissible disturbance).

Comparison (the key fact, proved in the paper): the commanded acceleration a(t) of phases 1-2
is open-loop in time -- d enters only the velocity equation -- so for any admissible d and
initial state within the error box, v(t) <= v_hi(t) while both move, where v_hi is the
trajectory with d == +delta from (s0 + e_s, v0 + e_v). Hence the other trajectory stops no
later, and s(t) <= s_hi(t) for ALL t, also after the stops (positions freeze in the hold).
The mirror argument gives s(t) >= s_lo(t) for d == -delta from (s0 - e_s, v0 - e_v). The
position envelope [s_lo, s_hi] therefore bounds every trajectory of the hybrid policy.

Everything below is computed in CLOSED FORM (piecewise polynomials); a fine-step numerical
integration is kept only as a cross-check.

Outputs: figs/reach_combined.png, and the numbers quoted in Section IV-D (Lemma 1, Theorem 1).
"""
from __future__ import annotations

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

# ---- parameters (identical to the planner; see coupled_planner.py / common.py)
# imported, not copied (thirteenth code review): the planners' stop law and margin
import common as _common
from planners import A_EMERGENCY as A_MIN      # emergency deceleration authority [m/s^2]
J_E = 8.0           # emergency jerk authority (planners.brake_primitive's j_limit) [m/s^3]
L_MARG = _common.LON_MARGIN   # planning margin (CAR_LEN 4.5 + 2.0) at import [m]
# bounded uncertainty set W (stated explicitly in the paper):
DELTA = 0.5         # additive acceleration disturbance |d| <= delta  [m/s^2]
E_S = 0.20          # initial position error  [m]
E_V = 0.30          # initial speed error     [m/s]
EPS = 0.0           # safety margin epsilon of Gamma_eps; the theorem needs eps > 0 (strict
                    # disjointness); g* below is the boundary eps -> 0+


def l4_profile(V, a0=0.0, d=0.0):
    """Closed-form L4 trajectory from (s=0, v=V, a=a0) under a constant disturbance d.
    Returns (t_stop, s_stop, phases) with phases = [(t_start, t_end, s_start, v_start, a_eff_start, jerk)]
    so that s(t) is a cubic on each phase; after t_stop, s = s_stop and v = 0 (brake-hold)."""
    Ab = -A_MIN
    if not d < Ab:
        raise ValueError("needs d < |A_MIN|: otherwise the L4 stop never ends")
    if a0 < A_MIN:
        raise ValueError("a0 below A_MIN")
    if V <= 0.0:
        return 0.0, 0.0, []
    tau1 = (a0 - A_MIN) / J_E                          # ramp duration
    b = a0 + d                                         # effective acceleration at t = 0
    # phase 1: v(t) = V + b t - J t^2 / 2 ; first zero, if inside the ramp
    t_zero = (b + np.sqrt(b * b + 2.0 * J_E * V)) / J_E
    if t_zero <= tau1:
        s = V * t_zero + 0.5 * b * t_zero ** 2 - J_E * t_zero ** 3 / 6.0
        return t_zero, s, [(0.0, t_zero, 0.0, V, b, -J_E)]
    v1 = V + b * tau1 - 0.5 * J_E * tau1 ** 2
    s1 = V * tau1 + 0.5 * b * tau1 ** 2 - J_E * tau1 ** 3 / 6.0
    dec = Ab - d                                       # deceleration in the hold phase (> 0)
    t2 = v1 / dec
    return tau1 + t2, s1 + v1 * v1 / (2.0 * dec), [(0.0, tau1, 0.0, V, b, -J_E),
                                                    (tau1, tau1 + t2, s1, v1, -dec, 0.0)]


def l4_position(V, a0, d, t):
    """s(t) of the closed-form L4 trajectory (brake-hold after the stop), vectorized in t."""
    t = np.asarray(t, float)
    t_stop, s_stop, phases = l4_profile(V, a0, d)
    s = np.full_like(t, s_stop)
    for t0, t1, s0, v0, a, j in phases:
        m = (t >= t0) & (t < t1)
        tt = t[m] - t0
        s[m] = s0 + v0 * tt + 0.5 * a * tt ** 2 + j * tt ** 3 / 6.0
    s[t < 0] = 0.0
    return s


def worst_stop_distance(v0, a0=0.0):
    """D_wc: worst-case forward travel under L4 (d = +delta, entry offsets +e_s, +e_v), exact."""
    return E_S + l4_profile(max(v0, 0.0) + E_V, a0, +DELTA)[1]


def nominal_stop_distance(v0, a0=0.0):
    return l4_profile(max(v0, 0.0), a0, 0.0)[1]


def g_star(v0, a0=0.0):
    """Boundary of Gamma_eps: g0 >= D_wc(v0, a0) + L + eps, with the planning
    margin L = L_MARG (bumper gap 2 m), not the contact distance: outside Gamma a
    full stop may still avoid contact (see contact_unavoidable)."""
    # the margin read at call time: the nuPlan d0 sweep rescales common.LON_MARGIN
    return worst_stop_distance(v0, a0) + _common.LON_MARGIN + EPS


def best_stop_distance(v0, a0=0.0):
    """Best-case forward travel under L4: the lower envelope (d = -delta, entry
    offsets -e_s, -e_v), the counterpart of worst_stop_distance."""
    return max(0.0, l4_profile(max(v0 - E_V, 0.0), a0, -DELTA)[1] - E_S)


def contact_unavoidable(gap, speed, accel=0.0):
    """Even the BEST-case L4 stop cannot avoid contact: the centre-to-centre gap is
    below best_stop_distance + LON_HALF (the contact distance). Gamma
    (certified_stop) uses the worst case plus the planning margin L_MARG = 6.5, so
    between the two neither a certified stop nor an unavoidable contact holds.
    (3b8feea used the worst case here, which called contact unavoidable where a
    nominal stop avoids it; full code review 2026-11-27.)"""
    from common import LON_HALF
    return gap < best_stop_distance(speed, accel) + LON_HALF


def gamma_boundary(vgrid, a0=0.0):
    return np.array([g_star(v, a0) for v in vgrid])


def certified_stop(gap, speed, accel=0.0):
    boundary = g_star(speed, accel)
    return gap >= boundary if EPS > 0. else gap > boundary


def _step(s, v, a, d, dt):
    """One step of the hybrid L4 policy, exact within the step (jerk ramp integrated as a cubic;
    a stop inside the step found by bisection; brake-hold after it). Returns (s, v, a, h)."""
    j = -J_E if a > A_MIN else 0.0
    h = dt if (j == 0.0 or a + j * dt >= A_MIN) else (a - A_MIN) / J_E
    if v <= 0.0:
        return s, 0.0, a + j * h, h
    ae = a + d
    vel = lambda m: v + ae * m + 0.5 * j * m * m          # noqa: E731
    if vel(h) <= 0.0:
        lo, hi = 0.0, h
        for _ in range(60):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if vel(m) > 0.0 else (lo, m)
        return s + v * lo + 0.5 * ae * lo * lo + j * lo ** 3 / 6.0, 0.0, a + j * h, h
    return s + v * h + 0.5 * ae * h * h + j * h ** 3 / 6.0, vel(h), a + j * h, h


def numeric_stop_distance(V, a0, d, dt=1e-3):
    """Cross-check only: step the hybrid policy until it stops."""
    s, v, a = 0.0, float(V), float(a0)
    while v > 0.0:
        s, v, a, _ = _step(s, v, a, d, dt)
    return s


def main():
    print("== L4 (hybrid: ramp, hold, stop, brake-hold); W: |d|<=%.2f m/s^2, e_s=%.2f m, e_v=%.2f m/s ==" %
          (DELTA, E_S, E_V))
    for v0 in (8.0, 16.7, 25.0):
        print("  v0=%4.1f m/s :  nominal stop=%5.2f m   worst-case D_wc=%5.2f m   g*=%5.2f m" %
              (v0, nominal_stop_distance(v0), worst_stop_distance(v0), g_star(v0)))
    # closed form against the numerical cross-check, over speeds and entry accelerations
    err = max(abs(l4_profile(V, a0, d)[1] - numeric_stop_distance(V, a0, d))
              for V in np.linspace(0.5, 30.0, 12) for a0 in (A_MIN, -3.0, 0.0, 3.0)
              for d in (-DELTA, 0.0, DELTA))
    print("  closed form vs numerical integration: max |difference| = %.2e m" % err)
    # the comparison: random admissible piecewise-constant disturbances never exceed the extremes
    rng = np.random.default_rng(0)
    tg = np.linspace(0.0, 6.0, 601)
    v0, worst_up, worst_lo = 16.7, -np.inf, -np.inf
    s_hi = E_S + l4_position(v0 + E_V, 0.0, +DELTA, tg)
    s_lo = -E_S + l4_position(v0 - E_V, 0.0, -DELTA, tg)
    for _ in range(300):
        es, ev = rng.uniform(-E_S, E_S), rng.uniform(-E_V, E_V)
        ds = rng.uniform(-DELTA, DELTA, 60)                   # piecewise constant, 0.1 s pieces
        s, v, a, t, out = es, v0 + ev, 0.0, 0.0, []
        for tk in tg:
            while t < tk - 1e-12:
                s, v, a, h = _step(s, v, a, ds[min(int(t / 0.1), 59)], min(1e-3, tk - t))
                t += h
            out.append(s)
        out = np.array(out)
        worst_up = max(worst_up, float(np.max(out - s_hi)))
        worst_lo = max(worst_lo, float(np.max(s_lo - out)))
    print("  300 random admissible disturbances, v0=16.7: max (s - s_hi) = %.2e m, max (s_lo - s) = %.2e m" %
          (worst_up, worst_lo))

    # ---- figure: (a) position envelope vs occupancy, (b) the boundary of Gamma_eps
    g0 = 35.0
    t_end = l4_profile(v0 + E_V, 0.0, +DELTA)[0]
    tg = np.linspace(0.0, t_end, 400)
    shi = E_S + l4_position(v0 + E_V, 0.0, +DELTA, tg)
    slo = np.maximum(-E_S + l4_position(v0 - E_V, 0.0, -DELTA, tg), 0.0)
    sno = l4_position(v0, 0.0, 0.0, tg)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.3))
    ax.fill_between(tg, slo, shi, color="#4c72b0", alpha=0.30, label=r"position envelope of $\mathcal{R}(t)$")
    ax.plot(tg, sno, color="#1f3b73", lw=1.6, label="nominal L4 stop")
    ax.axhline(g0 - L_MARG, color="#c44e52", lw=1.4, ls="--")
    ax.fill_between([0, t_end], g0 - L_MARG, g0 + 3, color="#c44e52", alpha=0.18, label=r"occupancy $\mathcal{O}$")
    ax.set_xlabel("time after L4 activation $t-t_0$  [s]")
    ax.set_ylabel("station $s$  [m]")
    ax.set_title("(a) position envelope vs. occupancy")
    ax.set_xlim(0, t_end); ax.set_ylim(0, g0 + 2)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9); ax.margins(0)
    print("\n  envelope case v0=%.1f g0=%.1f : max ego reach=%.2f m, occupancy face=%.2f m, clearance=%.2f m" %
          (v0, g0, shi.max(), g0 - L_MARG, (g0 - L_MARG) - shi.max()))
    vg = np.linspace(0, 30, 200)
    gs = gamma_boundary(vg)
    ax2.plot(vg, gs, color="#c44e52", lw=1.8, label=r"$\partial\Gamma$: $g^\star(v_0)$")
    ax2.fill_between(vg, gs, gs.max() * 1.15, color="#55a868", alpha=0.22, label=r"$\Gamma_\epsilon$: certified stop")
    ax2.fill_between(vg, 0, gs, color="#c44e52", alpha=0.12, label="min-risk")
    ax2.scatter([16.7], [35.0], color="k", zorder=5, s=24)
    ax2.annotate("(a)", (16.7, 35.0), (12.5, 46.0), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax2.set_xlabel("speed at L4 activation $v_0$  [m/s]")
    ax2.set_ylabel("initial gap $g_0$  [m]")
    ax2.set_title(r"(b) L4-policy robust safe set ($a_0=0$)")
    ax2.set_xlim(0, 30); ax2.set_ylim(0, gs.max() * 1.15)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "reach_combined.png"), dpi=170)
    print("  wrote figs/reach_combined.png")


if __name__ == "__main__":
    main()
