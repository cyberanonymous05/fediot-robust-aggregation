# Robust aggregation for federated IoT malware detection: pre-registration and code

This repository fixes, with a public timestamp, the pre-registration (Addendum 19) of the confirmatory tests 8-13 for the
revision of the manuscript *Robust Aggregation for Federated IoT Malware Detection: Mixed-Precision Clients, Adaptive
Attackers, and Class-Conditional Validation* (IEEE Internet of Things Journal, under review). It was released before any
result of tests 8-13 was read.

## Contents

| Path | What it is |
|---|---|
| `docs/preregistration_extension.md` | All pre-registered addenda; Addendum 19 (hypotheses, decision rules, grids, reading and reporting rules) is the last section. |
| `docs/freeze_manifest_a19.json` | SHA-256 of every frozen file, written 2026-12-05T07:53:35Z, before any run of tests 8-13. |
| `docs/disclosures_after_freeze.md` | Dated log entries written after the freeze and before any test result was read (development of two further final-test candidates, Addenda 20-21; neither was adopted). |
| `src/fedq/` | Federated learning simulator: quantization, client tiers, aggregation rules (including CVA, CVA-P and their final-gated versions), attacks (including the optimizing attacker). |
| `scripts/run_r1.py` | Run grids of the revision (development grids and tests 8-13). |
| `scripts/eval_r1.py` | Frozen analysis script: computes every verdict of tests 8-13. |
| `scripts/prepare_*.py` | Dataset preparation (IoT-23, MedBIoT, TON_IoT, CICIoT2023). |
| `scripts/r1_*.py` | Selection of the final test, overlap of the two data realizations, reproducibility and scaling checks. |
| `tests/` | Unit and property tests of the simulator, the aggregation rules, the attacks and the analysis script. |
| `data/processed/*_manifest.json` | Row selections of the second data realization. |
| `verify_a19.py` | Checks every file against the manifest. |

The manifest also lists files that are not in this repository: the processed data files (`data/processed/*.npz`, derived
from third-party datasets and not redistributed; a rebuilt copy can be checked against their SHA-256 values), and frozen
files of earlier study stages that the confirmatory tests do not use. `verify_a19.py` reports them as not included.

## Verify

```
python3 verify_a19.py
```

## Run

Python 3.11-3.13 with numpy and torch:

```
pip install -e .
python3 -m pytest -q tests
python3 -I scripts/run_r1.py r1_t8 --count     # number of runs in test 8
```

## License

MIT (see `LICENSE`).
