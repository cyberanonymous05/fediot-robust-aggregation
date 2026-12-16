> Update 2026-10-28: `data/processed/*.npz` ARE now included in the snapshot. This file is needed only if you want to rebuild them from raw data.

# Rebuilding the datasets (they are NOT in this folder)

All commands are run from the project root (the folder that holds `scripts/`). Python 3.11, packages from `requirements-lock.txt`. Raw files go in `data/raw/<name>/`, processed files in `data/processed/`. The small `data/processed/*_manifest.json` files that ship with this snapshot record sizes, class counts and sha256 of what was used.

| Dataset | Raw source | Commands |
|---|---|---|
| IoT-23 | Stratosphere Lab / CTU Prague, `https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios` | `bash scripts/download_iot23.sh` (17 captures listed in the script; two returned HTTP 404 in our run, 15 were used) then `python3 -I scripts/prepare_iot23.py`. The rebuild was **byte-identical** to the hashed original. |
| N-BaIoT | UCI Machine Learning Repository, "detection of IoT botnet attacks N-BaIoT" (put the zip at `data/raw/nbaiot/nbaiot.zip` and extract into `data/raw/nbaiot/ex/`) | `python3 -I scripts/prepare_nbaiot.py`. Not byte-identical to the original (the original was built on a Mac). |
| MedBIoT | TalTech server `https://cs.taltech.ee/research/data/medbiot/fine-grained/structured_dataset/` | `python3 -I scripts/download_medbiot.py` (six 3 MB byte-range slices per file) then `python3 -I scripts/prepare_medbiot.py`. A different realization from the hashed one (the original slice offsets are in `docs/freeze_manifest_a4.json` notes and `docs/data_cards.md`). |
| TON_IoT network | Hugging Face mirror `codymlewis/TON_IoT_network` (the `train_test_network` CSV, 211,043 rows; save as `data/raw/toniot/ton_network.csv`) | `python3 -I scripts/prepare_toniot.py`. No timestamp: the split is stratified random. |
| CICIoT2023 (rebuilt subset) | Hugging Face mirror `bencorn/CIC-IoT-2023`, folder `CSV/CSV` | `python3 -I scripts/download_ciciot.py docs/ciciot_rebuild_filelist.txt` (71 files, 2.0 GB) then `python3 -I scripts/prepare_ciciot.py`. This is a different realization from the earlier CICIoT2023 subset (that file list was not archived). |
| Attack-class-sharing variants (`*_acs20.npz`) | built from the above | `python3 -I scripts/make_acs.py iot23 20` and `python3 -I scripts/make_acs.py medbiot 20` |

After rebuilding, `python3 -I scripts/freeze_check.py` compares against the hashed manifests; it lists the expected differences (see `docs/disclosures.md`, 2026-10-27 and 2026-10-28). Only Addendum 11, 13 and 14 results used the CICIoT2023 rebuild.

The datasets used in the results shipped here (stored run JSONs) were exactly these rebuilt files; the stored runs can be evaluated without the datasets (`eval_*.py` read only `results/runs/*`). Re-running a grid needs the data.
