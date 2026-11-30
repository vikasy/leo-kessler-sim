# leo-kessler-sim v2 (revision of November 2026)

Everything needed to regenerate the revised manuscript.

| File | Purpose |
|---|---|
| `kessler_sim2.py` | v2 simulator: multi-shell fleet stock, transit traffic, NRLMSIS solar-cycle atmosphere, King-Hele drag, inclination-resolved kernel, catalogue latency, 40 J/g test, cratering ejecta, background flux, generation-tagged reproduction numbers |
| `kernel.py` | Derivation, tabulation and brute-force check of the collision kernel (writes `khat_2deg.npy`) |
| `build_atmos.py` | Builds `atmos_msis.npz` from NRLMSIS via `pymsis` (only needed to rebuild the table) |
| `exp.py` | Experiment driver; `python3 exp.py scan scan2 nostrike ops num alt noej rb1 rb1b pk big starmind starmind_noej smpk smcap legend` |
| `validate.py` | Component checks (decay times, drag, kernel values) |
| `analyze.py`, `fit.py`, `nums.py`, `extra.py`, `manual.py` | Run outputs -> every number and table quoted in the paper |
| `figs.py` | Figures 1-4 |
| `assemble.py`, `paper/build.js` | Text + numbers + tables -> `paper/kessler_constellation_paper_v2.docx` |
| `results/` | Per-seed outputs of every run used in the paper |

Rebuild from stored results:
`python3 analyze.py && python3 fit.py && python3 nums.py && python3 extra.py && python3 manual.py && python3 figs.py && python3 assemble.py && (cd paper && node build.js paper.txt kessler_constellation_paper_v2.docx)`

Notes: runs use two worker processes; the legacy benchmark is slow (about 12 minutes per seed).
The legacy benchmark was stopped at four seeds. Random streams changed twice during development
(vectorised event handling), so re-running a case reproduces results statistically, not bit-for-bit.

## Part II (distributed governor)
| File | Purpose |
|---|---|
| `reduced.py`, `design.py` | Seven-constant on-board model of R: fit, held-out test, static design limits |
| `consensus.py` | Average consensus with the Yadav-Salapaka distributed stopping rule on a shell's link graph; breakup-detection estimate |
| `kessler_sim2.py` (`Cfg.gov`) and `exp.py gov gov2` | Governor (protective attitude, launch hold) in closed loop; `govsum.py` summarises |
| `tacdemo.py` | Two coupled shells as a nested system; three controller splits tested with Theorem III.1 of Yadav-Salapaka-Voulgaris |
| `p2figs.py`, `p2build.py`, `paper2/` | Figures, tables and text of Part II |

## Benchmarks against published work
`bench.py` (runs: `exp.py kam kamstat kam2`) compares the simulator with the analytic runaway number of Kessler & Anz-Meador (2001) / Lewis & Kessler (2025) / Lewis (2026), with the single-shell collision rate of Thiele et al. (2025), and gives the solar swing of the admissible population (cf. Parker et al. 2025). Output: `results/bench.json`.

Build order for Part I after any run of p2build.py: extra.py -> manual.py -> assemble.py -> paper/build.js (p2build.py re-runs nums.py, which drops Table 9 until extra.py restores it).

## Part II additions: measure, hold, decide from local information
| File | Purpose |
|---|---|
| `consensus2.py` | Fleet census (failed fraction, density) by consensus with distributed stopping on a link graph with dead satellites |
| `lattice.py`, `p2fig_lattice.py` | Spacing held from link ranging: three splits of one controller (plans / plans + observer / states) and a leaderless four-neighbour version |
| `exp.py gov3` | Governor run on on-board-quality inputs and with no solar input (`tau_mode` in `Cfg.gov`) |

## Part II, current version: does avoidance scale?
| File | Purpose |
|---|---|
| `avoid.py` | Encounter-plane model of the avoidance decision, anchored to Starlink's reported manoeuvre rate and the COMSPOC retired-risk estimate; crowding, stale plans, simultaneous dodging, storms; consequences for Part I. Output `results/avoid.json`, figures `figs/p2_avoid1.png`, `figs/p2_avoid2.png` |
| `p2build2.py` | Builds the Part II text and tables (`paper2/p2.txt` -> `paper2/paper.txt`, `tables.json`); run it instead of `p2build.py` |
| `paper2/p2_v3_distributed.txt` | Superseded draft (consensus census, link-ranging spacing, two-shell coordination); its scripts `consensus*.py`, `lattice.py`, `tacdemo.py` are kept but not used by the paper |

## Primary filings (refs/)

- `refs/fcc/` FCC order DA 26-1273 and press release.
- `refs/icfs/` SpaceX application SAT-LOA-20260108-00016 (narrative, technical attachment, Schedule S, waiver requests, public notice DA 26-113).

The application gives no satellite mass or area. Used from it: 5-year operational lifetime (`life=5.0` in the data-center cases of `exp.py`), the 1e-5 manoeuvre threshold (Part II, Section 5), and the >99% disposal record. The reliability cases are labelled "baseline" (95%) and "high" (99%); the FCC rule is a 0.9 floor with a 0.99 goal for large systems.

`exp.py` is resumable by seed. If a case's parameters change, delete its `results/<case>.json` first, or old seeds are kept.

## What is not in this repository

The manuscripts (`paper/`, `paper2/`), their hand-written text (`manual.py`) and the source filings (`refs/`) are kept out of version control until publication. The scripts that build the papers (`assemble.py`, `extra.py`, `p2build.py`, `p2build2.py`) need them; the simulator, experiments, analysis and figures do not.
