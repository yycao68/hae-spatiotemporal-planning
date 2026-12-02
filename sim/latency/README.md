# Latency

Work towards a C++ implementation of the primary planning loop and its timing.

| File | Contents |
|---|---|
| `cycle_profile.py` | Times each planning cycle of HAE-sync and HAE-async by function on the nuPlan replay; records and replays a corpus of cycle inputs and outputs |
| `cycle_profile.json` | Profile of the first 16 replay logs (300 windows, 12,000 cycles per planner) |
| `dump_corridor_cases.py` | Replays a recorded corpus with the Python planners and dumps every corridor construction (inputs, outputs, Python time) |
| `dump_qp_cases.py` | Same for every fast-path QP attempt, per QP instance in call order (inputs, OSQP status and iterations, accepted plan, steering-check result, Python time without the backstop) |
| `cpp/` | C++ library (CMake): `hae_corridor`, the time-aware corridor (`scenarios.build_homotopy` with the replay's obstacle predictions); `hae_qp`, the coupled QP's fast path (`DirectCoupledOSQP._solve_once` without the exact backstop) and `first_step_steering_ok`; `corridor_parity` and `qp_parity`, their parity tests and benchmarks |

```bash
python3 sim/latency/cycle_profile.py --logs 16                  # profile
python3 sim/latency/cycle_profile.py --logs 16 --record <dir>   # also record the cycle corpus
python3 sim/latency/cycle_profile.py --check <dir>              # replay the corpus without nuPlan data
```

The corpus (about 5 MB per planner per log) is not kept in the repository; regenerate it with `--record`.
A C++ implementation is checked against it cycle by cycle.

## C++ corridor

```bash
cmake -S sim/latency/cpp -B sim/latency/cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build sim/latency/cpp/build -j
python3 sim/latency/dump_corridor_cases.py --corpus <corpus> --cycles 2000 --out <cases.txt>
sim/latency/cpp/build/corridor_parity <cases.txt>      # exit 0 only if every corridor matches bit for bit
```

The port keeps Python's order of floating-point operations and builds without fused multiply-add
(`-ffp-contract=off`), so it returns the same doubles. On 16,440 corridor calls from 4,000 recorded cycles
(2,000 per planner, 55 obstacles per call on average; Apple M-series laptop, one core): every value identical;
5.5 us per call at the median (p99 21 us, warm cache, each call repeated 20 times) against 1.37 ms in Python
(p99 5.6 ms), about 250 times faster in total. Corridor construction is 54 % of a Python planning cycle.

## C++ QP fast path

```bash
python3 sim/latency/dump_qp_cases.py --corpus <corpus> --cycles 2000 --out <qp_cases.txt>
sim/latency/cpp/build/qp_parity <qp_cases.txt>   # exit 0 if every accept/reject and steering decision agrees
```

`hae_qp` assembles the same constraint matrix (checked against Python's CSC arrays), sets the same OSQP settings
and bounds, and keeps OSQP's factorization and warm start between solves as Python does; the attempts are replayed
per QP instance in call order. CMake fetches and builds OSQP 1.0.0, the version the Python `osqp` wheel bundles,
without OSQP's profiling, interrupt and printing hooks (`-DHAE_SYSTEM_OSQP=ON` uses an installed one; the Homebrew
build was about 20 % slower per solve). Because OSQP's iterations amplify last-bit differences, the comparison is by
decision and tolerance rather than bit for bit.

On 8,362 attempts from the same 4,000 recorded cycles (127 QP instances): every accept / reject decision, every
pre-check, and every OSQP status and iteration count agrees; accepted plans differ by at most 9e-14 and objectives by
1e-10 relative; the steering check agrees on all 7,056 accepted plans (23 rejected). Time per attempt:

| | p50 | p99 | max |
|---|---|---|---|
| C++ attempt, HAE-async primary (OSQP cap 500 iterations) | 0.85 ms | 7.4 ms | 7.6 ms |
| C++ attempt, 6000-iteration cap | 0.84 ms | 15.2 ms | 89 ms |
| of which C++ code around OSQP (all attempts) | 10 us | 18 us | |
| Python attempt (all) | 1.25 ms | 12.3 ms | 88 ms |

The QP attempt is OSQP itself: C++ removes only Python's bookkeeping around it (about 1.2 times faster in total).
Its bound is the iteration cap, about 15 us per OSQP iteration on this machine.
