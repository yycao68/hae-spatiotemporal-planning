# Latency

Work towards a C++ implementation of the primary planning loop and its timing.

| File | Contents |
|---|---|
| `cycle_profile.py` | Times each planning cycle of HAE-sync and HAE-async by function on the nuPlan replay; records and replays a corpus of cycle inputs and outputs |
| `cycle_profile.json` | Profile of the first 16 replay logs (300 windows, 12,000 cycles per planner) |
| `dump_corridor_cases.py` | Replays a recorded corpus with the Python planners and dumps every corridor construction (inputs, outputs, Python time) |
| `cpp/` | C++ library (CMake): `hae_corridor`, the time-aware corridor (`scenarios.build_homotopy` with the replay's obstacle predictions); `corridor_parity`, its bit-exact parity test and benchmark |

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
