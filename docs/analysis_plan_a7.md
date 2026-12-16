# Addendum 7: analysis plan, does class coverage carry information beyond generic heterogeneity? (descriptive)

Written 2026-10-24 13:36 IST (hash time in docs/freeze_manifest_a7.json), before any result of a4_acs, a4_coverage or a5_ood was opened (the grids that hold the
discriminating partitions). No hypothesis and no verdict; this fixes in advance how the comparison will be reported.

## Seen before writing
- K1-K3 and S8 (a4_medbiot) and the frozen, Addendum 1-3 results.
- Partition-level relation over the 16 partitions then available (10 whose outcome was known before Addendum 4, 6 MedBIoT
  partitions): Spearman of the mean worst-case miss (six root-free rules, 30% attackers) with M 0.66, with zeta_rel 0.80,
  with label TV 0.81; a joint standardized least-squares fit on the same 16 partitions (computed while testing the code
  below) gave 0.78 for M and 0.24 for log10 zeta_rel.
- Training-data statistics (M, zeta_rel, label TV) of every partition, and the clean FedAvg test metrics stored with the
  heterogeneity statistics (docs/disclosures.md).

## Why
Mixing a partition lowers M, zeta_rel and label TV together, so across ordinary partitions they cannot be told apart.
Two kinds of partition change M while leaving zeta_rel nearly unchanged (values from training data):
- attack-class sharing: iot23 -> iot23_acs20 (M 1.00 -> 0.00, zeta_rel 50.8 -> 41.0), medbiot -> medbiot_acs20
  (1.00 -> 0.00, 145.8 -> 141.1), nbaiot -> nbaiot_acs20 (0.01 -> 0.00, 3.7 -> 2.9), ciciot -> ciciot_acs20 (0.00 -> 0.00,
  40.7 -> 40.0), iot23_red -> iot23_red_acsin20 / _acsood20 (1.00 -> 0.00; 34.3 -> 35.1 / 50.1),
  medbiot_red -> medbiot_red_acsin20 / _acsood20 (1.00 -> 0.00; 79.7 -> 60.8 / 78.7);
- coverage intervention: ciciot -> ciciot_cov1/3/4 (M 0.00 -> 0.37/0.09/0.15; zeta_rel 40.7 -> 35.7/31.7/40.6).

## Analyses (scripts/coverage_analysis.py, hashed with this file)
1. Pairs: for each pair above, the change in M, the ratio of zeta_rel, the change in label TV and the change in the mean
   worst-case miss of the six root-free rules (F_orig, 30%, binary, mixed precision). Coverage predicts a lower miss where M
   drops from 1 to 0 at nearly constant zeta_rel; zeta_rel predicts little change. For the intervention, the class-level
   change is K4's measure and is reported from hypotheses_a4.json.
2. Joint fit over all partitions with an outcome: least squares of the mean miss on M and log10 zeta_rel, both
   standardized, with 95% bootstrap intervals over partitions (2,000 resamples, seed 0), and the marginal Spearman
   correlations of M, zeta_rel and label TV, separately for partitions seen before Addendum 4 and held-out ones.
3. Reporting: all of the above in the paper as descriptive, whichever way they come out. If the pairs show no effect of
   M at constant zeta_rel, the paper will say that coverage does not add to generic heterogeneity in these data.

## Change to the analysis script made with this plan
Partitions are labelled training or held-out by partition, not by grid (the base partitions iot23, nbaiot and ciciot are
re-run inside the Addendum-4 grids and were wrongly labelled held-out); a partition run in several grids is averaged over
them. Before this plan the script had only been run on the frozen, Addendum 1-3 and a4_medbiot grids.
