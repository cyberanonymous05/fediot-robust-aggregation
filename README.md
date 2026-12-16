# Robust aggregation for federated IoT malware detection: code, pre-registration, logs and results

Code and records for the manuscript *Robust Aggregation for Federated IoT Malware Detection: A Pre-Registered Benchmark
with Mixed-Precision Clients, a Limit at Malicious Majorities, and Class-Conditional Validation* (IEEE Internet of Things
Journal, under review; submitted as *Robust Aggregation for Federated IoT Malware Detection: Mixed-Precision Clients,
Adaptive Attackers, and Class-Conditional Validation*).

- **v1.0.0** (2026-12-05) fixed, with a public timestamp, the pre-registration (Addendum 19) of the confirmatory tests 8-13,
  before any of their results was read.
- **v2.0.0** adds the complete simulator scripts, the per-run result files of every study, the run logs, the dated deviation
  log, the processed-data manifests and the device kits (phone and Raspberry Pi).

## Contents

| Path | What it is |
|---|---|
| `docs/preregistration_final.md`, `docs/preregistration_extension.md` | Pre-registered hypotheses, decision rules and grids of the benchmark studies and of all addenda; Addendum 19 (tests 8-13) is the last section. |
| `docs/analysis_plan_a7.md`, `docs/frozen_protocol.md`, `docs/toniot_predictions.md` | Analysis plan, frozen protocol and pre-registered predictions of earlier stages. |
| `docs/freeze_manifest*.json` | SHA-256 manifests written before the runs of each stage; `freeze_manifest_a19.json` freezes tests 8-13 (2026-12-05T07:53:35Z). |
| `docs/disclosures_after_freeze.md` | Dated log entries written after the Addendum 19 freeze: development before the tests, the runs, failures, evaluation and the Raspberry Pi measurements. |
| `docs/post_freeze_changes.md`, `docs/fix_2026-10-26_dnc_freqfed.diff`, `docs/*_as_hashed.py.txt`, `docs/eval_a4_as_written.py.txt` | Changes made after earlier freezes, with the files as originally hashed. |
| `docs/data_cards.md`, `docs/ciciot_rebuild_filelist.txt` | Dataset descriptions; file list of the rebuilt CICIoT2023 subset. |
| `docs/cva_theory.md` | Notes on the statements about CVA and CVA-P. |
| `docs/device_benchmark.md`, `docs/phone_benchmark.md` | Device measurement protocols. |
| `src/fedq/` | Federated learning simulator: quantization, client tiers, aggregation rules (including CVA, CVA-P and their versions with final acceptance test), attacks (including the optimizing attacker). |
| `scripts/prepare_*.py`, `scripts/download_*` | Dataset download and preparation. |
| `scripts/make_iid.py`, `make_mix.py`, `make_acs.py`, `make_coverage.py`, `make_ood.py` | Derived partitions (IID control, heterogeneity dose, shared attack pools, coverage intervention, out-of-distribution pools). |
| `scripts/run_*.py`, `scripts/run_*.sh` | Run the grids of every study; `run_r1.py` runs the revision grids (development and tests 8-13). |
| `scripts/eval_*.py`, `scripts/r1_*.py`, `scripts/equivalence.py`, `scripts/report_*.py` | Analysis: verdicts of every pre-registered test (`eval_r1.py` is the frozen script of tests 8-13), equivalence analysis, CICIoT2023 failure analysis, overlap of the two data realizations, selection of the final test, reproducibility and scaling checks. |
| `scripts/deploy_fl.py` | TCP implementation used to check the simulator bit for bit. |
| `scripts/phone_federation.py`, `scripts/phone_client.py` | Federation with a phone in the loop (server and client). |
| `scripts/pi_federation.py`, `scripts/run_pi_federation.sh`, `scripts/pi_energy.py` | The same federation with a Raspberry Pi 5 as client; energy and working memory on the Pi. |
| `PHONE_KIT/`, `PI_KIT/` | Files that run on the phone and on the Pi (see the README in each). |
| `tests/` | Unit and property tests of the simulator, aggregation rules, attacks and analysis scripts. |
| `data/processed/*_manifest.json`, `data/REBUILD_DATA.md` | Row selections of both data realizations and how to rebuild the processed data. |
| `results/runs/<grid>.tar.gz` | Per-run result files (one JSON per run: configuration, per-round history and diagnostics, final metrics), one archive per grid; 112,152 runs. |
| `results/runs_failed.tar.gz` | Runs that ended with an error, kept as recorded. |
| `results/tables/` | Outputs of the analysis scripts (verdicts, per-cell summaries). |
| `results/device*/`, `results/deploy/` | Phone and Raspberry Pi measurements and federation runs; TCP reproduction runs. |
| `results/*.json`, `results/heterogeneity/` | Leakage audits, baselines, hyperparameter sweep, heterogeneity measures, host benchmarks, environment. |
| `results/SHA256SUMS` | Checksums of the result archives. |
| `logs/` | Console logs of the runs (local home-folder prefixes replaced by `./`). |
| `verify_a19.py` | Checks every file against the Addendum 19 manifest. |

Not included: the processed data files (`data/processed/*.npz`, derived from third-party datasets and not redistributed; a
rebuilt copy can be checked against the SHA-256 values in the manifests) and the manuscript sources. The freeze manifests
also list files that are not in this repository; `verify_a19.py` reports them as not included.

## Verify

```
python3 verify_a19.py
cd results && shasum -a 256 -c SHA256SUMS
```

## Run

Python 3.11-3.13 with numpy, scipy and torch (`requirements-lock.txt` pins the versions used):

```
pip install -e .
python3 -m pytest -q tests
python3 -I scripts/run_r1.py r1_t8 --count     # number of runs in test 8
tar -xzf results/runs/r1_t8.tar.gz -C results/runs && python3 -I scripts/eval_r1.py t8
```

## Known issue

`tests/test_ext.py::test_flame_noise_scale_is_lambda_times_median_norm` gives twelve identical updates to the FLAME rule.
All pairwise cosine distances are then zero up to rounding, and whether HDBSCAN puts the twelve points in one cluster
depends on that rounding. On our machines the test passes; on the GitHub runners it failed in 4 of 11 runs of the same code
(all other 284 tests passed in every run). The test and `src/fedq/defenses.py` are hashed in
`docs/freeze_manifest_a19.json` and are therefore left unchanged.

## License

MIT (see `LICENSE`).
