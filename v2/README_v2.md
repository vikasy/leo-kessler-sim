# leo-kessler-sim v2.1 (November 2026)

Simulator, experiments, run outputs and analysis behind Part I ("How Many Satellites Can One Shell Hold?") and Part II ("Making Avoidance Scale").

| File | Purpose |
|---|---|
| `kessler_sim2.py` | Simulator: multi-shell fleet stock, transit traffic, NRLMSIS solar-cycle atmosphere, orbit-averaged King-Hele drag, inclination-resolved kernel with kernel encounter speeds, NASA breakup model with its area-to-mass distributions and Krisko mass conservation, bus–array contact, catalogue latency, 40 J/g test, ejecta, background flux, existing-fleet shells, two-type reproduction number with lineage through fragments and derelicts, governor (`Cfg.gov`) |
| `kernel.py` | Derivation, tabulation and brute-force check of the kernel (`khat_2deg.npy`, `vrel_2deg.npy`) |
| `build_atmos.py` | Builds `atmos_msis.npz` from NRLMSIS via `pymsis` |
| `exp.py` | Experiment driver, resumable by seed: `python3 exp.py <batch> [case:<name>] [SKIP=...]`; batches include `ladder scan scan30 ops num alt alt2 noej rb1 v2 quiet quiet2 growth starmind starmind_nobg starmind_noej smpk smcap gov legend kam kamstat kam2 crash` |
| `prune.py` | Drops runs that were stopped, so a case can be rerun |
| `analyze.py`, `fit.py`, `lineage.py`, `validate.py`, `bench.py` | Summaries, threshold bootstrap, lineage tests, component checks, benchmarks (`results/*.json`) |
| `figs.py` | Part I figures 1–4 |
| `p1nums.py` | Every Part I number and the generated tables (`paper/p1nums.json`, `paper/tables_auto.json`) |
| `reduced.py`, `design.py`, `govsum.py`, `avoid.py`, `p2figs.py` | Part II: reduced model, design limits, governor summary, avoidance model, figures |
| `p2build2.py` (runs `p2build.py`) | Part II numbers and tables |
| `results/` | Per-seed outputs of every run used in the papers |

Rebuild from stored results:

```
python3 analyze.py && python3 fit.py && python3 lineage.py && python3 validate.py && python3 bench.py && python3 figs.py && python3 p1nums.py
(cd paper && python3 assemble1.py && node build.js paper.txt kessler_paper_part1.docx)
python3 reduced.py && python3 design.py && python3 govsum.py && python3 avoid.py && python3 p2figs.py && python3 p2build2.py
(cd paper2 && node build.js paper.txt kessler_paper_part2.docx)
```

Set `OMP_NUM_THREADS=1` when running several workers. A 60-year run takes about 10 s at 10,000 satellites and 30–70 s at 100,000–160,000 on one core. Re-running a case reproduces it exactly for the same seed and code version.

`consensus.py`, `consensus2.py`, `lattice.py`, `p2fig_lattice.py`, `tacdemo.py`, `t1.py`–`t5.py`, `prof.py` belong to earlier drafts and are not used by the current papers.

## Not in version control

The manuscripts (`paper/`, `paper2/`), the response to reviewers (`response/`) and the source filings (`refs/`) stay local until publication. `refs/fcc/` holds FCC order DA 26-1273; `refs/icfs/` the SpaceX application SAT-LOA-20260108-00016.
