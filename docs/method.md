# Method

This page describes the planner and its recovery ladder: the problem it addresses, the optimization model, the
four escape levels, the asynchronous schedule and the formal guarantee for the final stop. The experiments are in
[experiments.md](experiments.md) and the numbers in [RESULTS.md](../RESULTS.md). Symbols follow the code in `sim/`
(`common.py`, `coupled_planner.py`, `async_coupled_planner.py`, `reachability.py`).

## 1. Problem

Most production planners decompose motion planning into a **path** in a station-lateral (SL) frame and then a
**speed** profile along it (station-time, ST). The decomposition is simple and scales, but it loses time:

- **Over-conservatism.** A moving obstacle projected into the SL plane as a swept footprint reserves every station
  it ever occupies, so a moving leader becomes a static wall.
- **Infeasibility after commitment.** Once the path stage has committed to a lane, the speed stage cannot revise it
  when a vehicle cuts in; the corridor can become empty.

Joint space-time optimization avoids both, but a convex corridor optimizer still has no answer when its corridor
empties, and it cannot tell a *feasible but stalled* plan (for example a stale zero-speed intent from upstream)
from an infeasible one. This project treats recovery as the main object: a fixed-structure QP whose every recovery
action changes only vectors, organized as a graded ladder that can run off the control loop.

## 2. Fixed dynamics skeleton

Each axis (station $s$ or lateral offset $l$) is a triple integrator with state $x_k=[p_k,\ v_k,\ a_k]^\top$ and jerk
input $u_k$, sampled at $\Delta t = 0.2$ s:

$$
x_{k+1}=A_d x_k + B_d u_k,\qquad
A_d=\begin{bmatrix}1&\Delta t&\tfrac12\Delta t^2\\0&1&\Delta t\\0&0&1\end{bmatrix},\qquad
B_d=\begin{bmatrix}\tfrac16\Delta t^3\\\tfrac12\Delta t^2\\\Delta t\end{bmatrix}.
$$

Over a horizon of $N = 40$ steps (8 s) with jerk vector $U=[u_0,\dots,u_{N-1}]^\top$, every trajectory channel is
affine in the initial state and the jerks,

$$
p = M^p_{\mathrm{free}}x_0 + M^p_u U,\qquad v = M^v_{\mathrm{free}}x_0 + M^v_u U,\qquad a = M^a_{\mathrm{free}}x_0 + M^a_u U ,
$$

with matrices that depend only on $N$ and $\Delta t$ and are built once (`TripleIntegrator`). The coupled planner
keeps the states as variables and writes the dynamics as constant equality rows, which gives a larger but sparse,
banded QP. Either way the Hessian and the constraint pattern never change; online, only vectors change.

## 3. Time-aware corridor

For a candidate lateral target $l^\star$ (the current lane or the adjacent lane), every predicted obstacle is
evaluated at each planning time $t_k = t_0 + (k+1)\Delta t$. An obstacle that occupies the current or target lane at
$t_k$ contributes a bound $s_{\min,k} \le s_k \le s_{\max,k}$. The decoupled baseline instead collapses the sequence
to $s_{\max,k}=\min_j s_{\max,j}$, $s_{\min,k}=\max_j s_{\min,j}$, i.e. a swept footprint.

Two rules decide which obstacles constrain a candidate:

- **Lane release.** A lane-change candidate keeps the obstacles of the lane being left while the ego still
  overlaps it, and drops them on the first cycle after it has left.
- **Footprint consistency.** Lane membership by the ego's centre would ignore a vehicle beside a body that already
  crosses the lane line, so an obstacle also constrains step $k$ when it is within reach of the *planned* lateral
  position $l_k$. Since the plan depends on the corridor, the candidate is re-solved on the corridor of its own
  lateral path, up to three times.

## 4. Coupled quadratic program

Both axes are optimized in one QP with controls $U=(j_s, j_l)$ and slack $\sigma$ on the longitudinal corridor:

$$
\begin{aligned}
\min_{U,\sigma}\quad & w_v\lVert v_s - v_{\mathrm{ref}}\rVert^2 + w_l\lVert l - l^\star\rVert^2 + w_j\lVert U\rVert^2 + w_\sigma \mathbf 1^\top\sigma + c^\top s\\
\text{s.t.}\quad & \text{triple-integrator dynamics of both axes},\\
& s_{\min,k}-\sigma_k \le s_k \le s_{\max,k}+\sigma_k,\qquad \sigma_k = 0 \text{ for } 1\le k\le 10,\ \sigma_k\ge 0 \text{ for } k>10,\\
& 0\le \dot s_k\le v_{\max},\quad a_{\min}\le \ddot s_k\le a_{\max},\quad |j_{s,k}|\le j_{s,\max},\quad |j_{l,k}|\le j_{l,\max},\\
& |\dot l_k| \le 0.3\,\dot s_k \quad\text{(heading cone, about 17 deg)},\qquad l_{\mathrm{lo}}\le l_k\le l_{\mathrm{hi}}\quad\text{(road edges)},\\
& \max\{|\ddot s_k|+\tau|\ddot l_k+c_k|,\ \tau|\ddot s_k|+|\ddot l_k+c_k|\}\le B_k .
\end{aligned}
$$

- **Road edges.** The lateral offset stays between the outer edges of the two lanes ($l_{\mathrm{lo}}=-4.5$ m,
  $l_{\mathrm{hi}}=+1$ m with 3.5 m lanes); like the heading rows, these rows are relaxed to the entry state's
  jerk-limited recovery envelope when a tracked vehicle enters outside them.
- **Temporal stratification.** The corridor is hard for the first 10 samples (2 s), where predictions are trusted,
  and soft (linear exact-penalty slack) for the remaining 6 s, so far-horizon prediction errors do not make the
  whole problem infeasible.
- **Shared acceleration budget.** The last row is the regular octagon inscribed in the circle
  $\ddot s^2+\ddot l^2\le A_{\max}^2$ ($\tau=\tan\frac{\pi}{8}\approx0.414$, $A_{\max}=8$ m/s$^2$): eight linear rows per
  step that tie the two axes together. No pair of separate per-axis QPs can express it.
- **Centripetal term.** On a curved reference the vehicle's lateral acceleration is approximately
  $\ddot l+\kappa\dot s^2$, so the budget applies to $\ddot l_k + c_k$ with $c_k=\kappa(\bar s_k)v_0^2$ along the
  constant-speed extrapolation $\bar s_k = s_0+v_0k\Delta t$, capped at $|c_k|\le 6$ m/s$^2$. It is computed before the
  solve and only shifts row bounds.
- **Over-budget entry.** Normally $B_k=A_{\max}$. If the measured entry state is already outside the octagon,
  $B_k$ follows a jerk-limited recovery witness (longitudinal acceleration toward zero, lateral toward $-c_k$) until
  it is back inside, so the QP is not infeasible by construction.
- **Steering.** Linear bounds $|\ddot l_k|\le\kappa_{\max}\bar v^2$ and $|j_{l,k}|\le\dot\delta_{\max}\bar v^2/L$ use
  $\bar v$, the smaller of 5 m/s and the lowest speed reachable in the first step. Before a plan is accepted, the
  executed interval is checked at 21 times with the planar curvature $\kappa=(v_sa_l-v_la_s)/\lVert v\rVert^3$ and the
  rate of $\delta=\arctan(L\kappa)$; a failing candidate is retried with a smaller first lateral jerk bound. This is a
  sampled test on a locally straight frame, not a full-horizon certificate.

Parameters: $a\in[-5,3]$ m/s$^2$ (emergency $-8$), $j_{s,\max}=5$, $j_{l,\max}=8$ m/s$^3$, $v_{\max}=33.3$ m/s,
$(w_v,w_l,w_j,w_\sigma)=(5,4,0.1,2000)$, a 6.5 m centre-to-centre longitudinal margin.

**Solvers.** The QP is solved by OSQP through its C interface with warm starts (`DirectCoupledOSQP`). A solution is
accepted only if the clipped jerk sequence, rolled out from the true state, satisfies every hard row to 5 mm. If OSQP
cannot certify a solution, an exact interior-point solve (Clarabel via CVXPY, `CoupledQP`) is the backstop. A
reachability pre-check rejects, without a solve, a hard corridor that lies outside the envelope of the two extremal
jerk plans.

## 5. Hybrid Asynchronous Escape

The name: *hybrid* because the ladder mixes optimization levels (L1-L3, each a QP solve) with a solver-free
control law (L4); *asynchronous* because it is designed to run off the control loop. The ladder is evaluated in
two schedules on the same QP: **HAE-sync** runs it inside the loop, so a cycle waits for the escape (the reference
schedule, `CoupledSingleStageHAE`); **HAE-async** runs it off the loop as described below (`CoupledAsyncHAE`). Both
use the same levels, triggers and constants. **Coupled, no HAE** (`CoupledSingleStage`) is the QP without the ladder.

Escalation is ordered by how much of the problem each level changes.

**Remark (why a linear cost first).** For a convex QP $\min_z \frac12 z^\top Pz+q^\top z$ subject to $Gz\le h$ with $P$
and $G$ fixed, replacing $q$ by $q+c$ changes neither $P$ nor the feasible set $\mathcal F$: the solver's factorization
and warm start carry over, and only vectors change. If $\mathcal F=\varnothing$, no $c$ can help; an empty feasible set
needs a change of the constraints or leaving the optimizer.

| Level | Trigger | Action | What changes |
|---|---|---|---|
| **L1** preference | Feasible plan but negligible progress: less than 0.02 m per cycle for 3 cycles, or a predicted speed below 0.5 m/s at 1.8 s, on a clear road (nothing within 30 m ahead or 2.5 m aside) | Add $c=-\lambda\mathbf 1$ on the predicted stations ($\lambda=12$) and raise a stalled speed reference to 5 m/s | linear cost only |
| **L2** topology | Feasible but too slow with an open adjacent lane (planned speed at 2.8 s below $0.80\,v_{\mathrm{des}}$), or an empty corridor | Rebuild a lane change with a finite dual-lane interval: both lanes constrain the station until the merge step, then only the target lane; adopted only if at least 1 m/s faster at 2.8 s | corridor bounds |
| **L3** emergency intent | No safe nominal topology | Re-solve with $a_{\min}=-8$ m/s$^2$ and $v_{\mathrm{ref}}=0$; same Hessian, jerk limits and hard corridor | bounds and reference |
| **L4** minimum-risk stop | Emergency QP infeasible, unavailable or invalid | Solver-free jerk-limited stop along the committed path, ramping to $-8$ m/s$^2$ at 8 m/s$^3$, never reversing | control source |

L1 can only relocate the optimum inside a nonempty feasible set; L2 and L3 change bounds; L4 leaves the optimizer.
Neither L2 nor L3 is guaranteed to restore feasibility; L4 always supplies an action. The nine trigger constants are
fixed across all scenarios and are varied by $\pm50\%$ in the experiments.

### Asynchronous schedule (HAE-async)

The primary loop never waits for the ladder (`CoupledAsyncHAE`):

1. Each cycle runs one fast OSQP solve in the current mode, without the exact backstop and capped at 500 iterations.
2. If it is feasible and not stalled, apply it. An escape mode returns to nominal after five clear cycles (L1/L2) or
   one (L3); L4 is left as soon as a nominal solve is feasible.
3. Otherwise launch the escape off the loop from the state at launch. Its result, a **level**, is adopted after
   $\lceil t_{\mathrm{esc}}/\Delta t\rceil$ cycles (a fixed 100 ms delay model by default), and the primary re-solves that
   level from the *current* state; the trajectory computed at launch is never executed.
4. While waiting, the primary applies a feasible fast plan, else the remaining rows of the previous plan if they
   still start at the current state and pass the collision and margin checks, else a jerk-limited brake.

When lane changes are not permitted, an active or pending L2 is discarded and a retained plan that crosses the lane
boundary is rejected.

**Cycle-time bound.** The 500-iteration cap bounds one solve, not a cycle: a fast solve tries up to two candidate
lanes, each with up to three footprint re-solves and three steering retries (in L2 two merge targets with up to six
merge iterations), and a cycle can run two such solves (the current mode and the nominal check, or the current mode
and the adopted level), so up to 72 OSQP solves. An opt-in **per-cycle iteration budget** $B$ (`CYCLE_ITERS`) gives each
solve $\min(500, \text{what is left})$ iterations; in a cycle that adopts an escape level, half of $B$ is reserved
for the adopted level's re-solve. In nominal mode, and for the re-solve of an
adopted level, a solve that the budget refuses or cuts short is not treated as infeasibility: if no plan results,
the cycle holds the checked previous plan or brakes, as in step 4, without launching an escape or entering L4. In an
active escape mode a budget failure escalates as an infeasible solve does: holding a stale plan there stalled an L2
lane change in front of a follower at a 500-iteration budget. The cycle time is then at most about $B\,t_{\mathrm{it}}+t_0$, with
$t_{\mathrm{it}}$ the time per OSQP iteration and $t_0$ the fixed part of a cycle ($t_{\mathrm{it}}\approx 15\,\mu$s and
$t_0\le 2.6$ ms for the C++ implementation on a laptop core). It is off by default.

**Escape delay.** The evaluation models the ladder's time as a fixed 100 ms. The ladder itself is not bounded by
it: it runs the synchronous planner, whose solves have a 6,000-iteration cap and the exact backstop. Measured on the
nuPlan replay, a ladder call takes 7 ms at the median but 185 ms at p99, in C++ as in Python, and 1.7 % of launches
exceed 100 ms. With the ladder's
QP on Clarabel instead (an experiment in the C++ implementation), its p99 falls to 43 ms and only one of 659 launches
exceeds 100 ms, with the same level at every launch. The hold in step 4 does not depend on the delay (each retained cycle is re-checked against the current
predictions), so a longer delay lengthens the hold, not the safety argument; the replay can use the measured time
instead of the model (`--escape-ms 0`).

## 6. Formal guarantee for the L4 stop

**Model.** On the longitudinal channel $z=[s,v,a]^\top$, $\dot z = Az + Bj + E\,d$ with $E=[0,1,0]^\top$, so
$\dot v = a + d$ with an unknown acceleration disturbance $|d(t)|\le\delta$ (actuation lag, grade, model residual). The
state at L4 activation $t_0$ is known within $|s-\hat s_0|\le e_s$, $|v-\hat v_0|\le e_v$.

**L4 policy.** Ramp $j=-j_e$ until the commanded acceleration reaches $a_{\min}$ (at $\tau_1=(a_0-a_{\min})/j_e$), hold
$a_{\min}$ while $v>0$, and hold the brake at the first time $v=0$.

**Assumptions.** (A1) $\delta<|a_{\min}|$, so every trajectory stops. (A2) At $v=0$ the holding brake rejects every
$|d|\le\delta$ (an idealization; a bounded creep $\varepsilon$ adds to the margin). (A3) No lateral motion at L4 entry,
on a straight reference, so the full $|a_{\min}|$ is available for braking.

**Lemma 1 (comparison).** Let $\bar s$ be the trajectory with $d\equiv+\delta$ from $(\hat s_0+e_s,\ \hat v_0+e_v)$ and
$\underline s$ the one with $d\equiv-\delta$ from $(\hat s_0-e_s,\ \hat v_0-e_v)$. Every admissible L4 trajectory satisfies
$\underline s(t)\le s(t)\le\bar s(t)$ for all $t\ge t_0$, before and after its stop.

**Lemma 2 (worst-case stopping distance).** With $V=\hat v_0+e_v$, $b=a_0+\delta$, $A_b=|a_{\min}|$ and
$t_z=\big(b+\sqrt{b^2+2j_eV}\big)/j_e$,

$$
d^{\mathrm{wc}}_{\mathrm{stop}}(v_0,a_0)=e_s+\begin{cases}
Vt_z+\tfrac12 b t_z^2-\tfrac16 j_e t_z^3, & t_z\le\tau_1,\\[4pt]
s_1+\dfrac{v_1^2}{2(A_b-\delta)}, & t_z>\tau_1,
\end{cases}
$$

with the ramp-end speed and travel $v_1=V+b\tau_1-\tfrac12 j_e\tau_1^2$ and $s_1=V\tau_1+\tfrac12 b\tau_1^2-\tfrac16 j_e\tau_1^3$.
$d^{\mathrm{wc}}_{\mathrm{stop}}$ is non-decreasing in $(v_0, a_0)$.

**Safe set.** Against a blocker that stops instantly at centre gap $g_0$, with longitudinal margin $L=6.5$ m
(4.5 m centre distance at contact plus a 2 m buffer),

$$
\Gamma_\epsilon=\big\{(g_0,v_0,a_0):\ g_0\ \ge\ d^{\mathrm{wc}}_{\mathrm{stop}}(v_0,a_0)+L+\epsilon\big\}.
$$

**Theorem (conditional longitudinal safety of L4).** Under (A1)-(A3), from any state in $\Gamma_\epsilon$ and for
every admissible disturbance, the L4 trajectory never comes closer to the blocker than the margin $L$, in continuous
time. Outside $\Gamma_0$ the worst admissible trajectory does, and L4 is a minimum-risk stop without a certificate.

**Corollary (safe hold during an escape).** If the primary first tracks a plan for up to the escape window
$T_w=\lceil t_{\mathrm{esc}}/\Delta t\rceil\Delta t$ and then switches to L4, clearance holds when

$$
g_0-\bar v\,T_w\ \ge\ d^{\mathrm{wc}}_{\mathrm{stop}}(\bar v,a_{\max})+L+\epsilon,\qquad \bar v=\hat v_0+e_v+(a_{\max}+\delta)\,T_w ,
$$

provided the executed acceleration stays at or below $a_{\max}$ while tracking ($a_{\max}=3$ m/s$^2$ for the nominal
bound) and (A1)-(A3) hold when L4 starts. The condition ignores braking already done by the tracked plan, and it
concerns the point-mass execution, not the tracking controller of the official simulation.

With $a_{\min}=-8$ m/s$^2$, $j_e=8$ m/s$^3$, $\delta=0.5$ m/s$^2$, $e_s=0.2$ m and $e_v=0.3$ m/s, the stop from 16.7 m/s
takes 25.5 m nominally and at most 28.3 m, so the critical gap is $g^\star=34.8$ m (`python3 sim/reachability.py`).

**Scope.** The statements are longitudinal and concern one obstacle model, a blocker that stops instantly in the
ego's path. Ordinary following distances lie outside $\Gamma$ (a 1.5 s headway at 16.7 m/s is 25 m), and the planner
does not enforce $\Gamma$ while driving: the hard corridor protects the first 2 s against the *predicted* obstacles.
L4 entered with lateral motion, or obstacles that depart from their prediction during an escape, are not covered.
The asynchronous architecture provides a bounded primary loop, not unconditional safety under prediction failure.
