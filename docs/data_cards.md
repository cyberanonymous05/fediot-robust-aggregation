# Data cards

## N-BaIoT (Meidan et al., IEEE Pervasive Computing 2018; UCI repository)
- 9 commercial IoT devices, benign plus BASHLITE (5) and Mirai (5) attack traffic, 115 Kitsune-style features per window.
- Processing: `scripts/prepare_nbaiot.py`. Float32 deduplication before subsampling (gafgyt_tcp/udp hold ~100 distinct vectors among >90k rows), at most 3000 rows per (device, class), positional 60/20/20 split per file with a gap, val/test rows seen in train removed, signed log1p, z-score with train statistics, clip to [-10, 10].
- Clients: 6 shards per device (Dirichlet 1.0 over shards), 54 clients, 132,095 train / 42,088 val / 44,776 test rows (manifest has the exact SHA-256).
- Tasks: binary, family (benign / BASHLITE / Mirai), 11-class (limited by time drift inside attack captures).
- Audit: max single-feature AUC 0.9994. State as a limitation: the dataset is close to trivially separable.

## IoT-23 (Garcia, Parmisano, Erquiaga 2020; Stratosphere Lab; CC BY 4.0)
- Labelled Zeek conn.log flows from 15 usable captures (infected devices and benign captures). Captures 7-1 and 43-1 returned HTTP 404 and are skipped.
- Processing: `scripts/prepare_iot23.py`. Flow features only (no addresses, uid, timestamps, source ports); duplicates removed while streaming; same split protocol as N-BaIoT; 46 clients (4 shards per capture).
- Classes: benign, scan, ddos, c2, attack. Tasks: binary, behavior (5-class).
- Audit: max single-feature AUC 0.79. Flood classes collapse to few distinct vectors (e.g. DDoS in capture 60-1: 28), recorded in the manifest.
- Several captures contain only one or two classes, so client label distributions are strongly non-IID by construction.

## CICIoT2023 subset (Neto et al., Sensors 2023, 10.3390/s23135941; UNB CIC)
- Source actually used: Hugging Face mirror `bencorn/CIC-IoT-2023`, folder `CSV/CSV/<attack>/*.csv`, 87 files (1.3 GB, CSV only, no PCAPs) downloaded 2026-10-23 with `scripts/download_ciciot.py`. The mirror is third-party; its files were not compared with the UNB originals file by file. The UNB and UNSW official links needed a form or a Microsoft sign-in.
- Schema as found: 39 numeric features, NO label column; the label is the attack folder (33 attacks + benign). The paper describes a 46-feature merged release, so this is a different feature extraction and is described as "per-pcap feature CSVs as distributed by the mirror".
- Preparation (`scripts/prepare_ciciot.py`): dedupe in float32 space before an evenly spaced subsample (3000 rows per attack class, 20000 benign), 60/20/20 position split with gap, val/test rows seen in train dropped (6 val, 9 test), signed log1p and train z-scores. No device id exists, so 40 clients come from a Dirichlet(0.5) label-skew partition (synthetic heterogeneity). Tasks: binary and 8 families.
- Sizes: 68888 train, 22276 val, 23295 test rows. sha256 d437b7be2a0e3dce... Leakage audit: max single-feature AUC 0.88, none above 0.95.
- Raw counts in the manifest are counts inside the downloaded subset, not in the full dataset.

## MedBIoT (Guerra-Manzanares et al., ICISSP 2020, 10.5220/0009187802070218; TalTech)
- Source: official server cs.taltech.ee/research/data/medbiot, fine-grained structured CSVs (100 Kitsune features: MI_dir, HH, HH_jit, HpHp at five decay windows; one file per botnet campaign x traffic type x phase x device type). Retrieved 2026-10-24.
- Sampling: the release is about 40 GB; six evenly spaced 3 MB byte ranges per file (whole file if smaller), partial first and last lines dropped, slices kept in file order (data/raw/medbiot/manifest.json records offsets and SHA-256 of every slice). The slices cover the whole capture period of each file but not every row.
- Clients: 14 natural groups (BashLite, Mirai or Torii deployment x device type: fan, light, lock, switch; Torii also raspberry1/2) x 3 shards = 42 clients. Each group holds benign traffic and the malware of its own campaign only, so each malware family is held by 29-38% of the clients.
- Classes: benign, BashLite, Mirai, Torii (C&C and spreading phases merged); tasks binary and family. Per (group, file) stream: deduplicated in float32 space, evenly subsampled to at most 3,000 rows, positional 60/20/20 split with a gap; no validation or test row also occurs in training.
- Size: 60,242 / 19,385 / 20,430 train / validation / test rows. Leakage audit: best single-feature AUC 0.64 (results/leakage_audit_medbiot.json), so unlike N-BaIoT the task is not separable by one feature.
- Caveats: the emulated devices (lock, switch, fan, light) dominate; the two Torii malware streams of light and lock have only 350 and 157 rows.
