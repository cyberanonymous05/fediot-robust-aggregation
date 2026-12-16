# Predictions for TON_IoT (written 2026-10-27, before any federated run on it)

Dataset: scripts/prepare_toniot.py, data/processed/toniot.npz (sha256 in toniot_manifest.json): 52 clients (victim device x 3 shards),
37,759 / 11,767 / 11,766 train / val / test rows, classes normal, scanning, flood, web, malware. Source: TON_IoT network flows via the
Hugging Face mirror codymlewis/TON_IoT_network (third party). Stratified random split (no timestamps). Leakage audit: max single-feature
AUC 0.858, none above 0.95 (results/leakage_audit_toniot.json).

Computed from training labels only (results/heterogeneity/coverage_toniot.json): holder(k) normal 0.48, scanning 0.31, flood 0.52,
web 0.71, malware 0.17; minority-held attack share M = 0.164; mean label total variation against the pooled distribution 0.594.
Reference points from the project (docs/preregistration_extension.md, Addendum 4): M <= 0.15 on seen partitions gave at most 1 of
ROOTFREE6 above worst-case miss 0.5; M = 0.52 gave 3 of 6; M >= 0.9 gave 6 of 6. Held-out partition ranking (Addendum 4 results):
label heterogeneity ranked partitions better than M (Spearman 0.76 against 0.33).

Predictions, fixed here and evaluated later on the test split with seeds not used in development:
- **T1 (coverage account).** At most 2 of the 6 root-free rules have worst-case miss over F_orig above 0.5 on toniot (M is only just above the 0.15 mark).
- **T2 (heterogeneity account).** Because label TV (0.594) exceeds every partition of the project that behaved like the IID ones, clean family-task macro-F1
  of the median is at least 0.05 below FedAvg's on toniot.
- **T3.** If T1 holds and T2 holds the two accounts disagree on this dataset; whichever holds is reported as the better predictor, and the other as a miss.
Nothing in this file was changed after the first toniot federated run; the file's git-less provenance is its mtime and the hash recorded in the Addendum 10 manifest.
