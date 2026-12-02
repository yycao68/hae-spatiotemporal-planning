# Latency

Work towards a C++ implementation of the primary planning loop and its timing.

| File | Contents |
|---|---|
| `cycle_profile.py` | Times each planning cycle of HAE-sync and HAE-async by function on the nuPlan replay; records and replays a corpus of cycle inputs and outputs |
| `cycle_profile.json` | Profile of the first 16 replay logs (300 windows, 12,000 cycles per planner) |

```bash
python3 sim/latency/cycle_profile.py --logs 16                  # profile
python3 sim/latency/cycle_profile.py --logs 16 --record <dir>   # also record the cycle corpus
python3 sim/latency/cycle_profile.py --check <dir>              # replay the corpus without nuPlan data
```

The corpus (about 5 MB per planner per log) is not kept in the repository; regenerate it with `--record`.
A C++ implementation is checked against it cycle by cycle.
