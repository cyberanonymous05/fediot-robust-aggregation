# Pre-registration for the final (test-split) run

Written 2026-10-23, BEFORE any test-split run, from validation-split results only (`bench_*` grids, seeds 0-4 and 100-109).
The test split has not been evaluated by any experiment so far. This file is committed/tagged with the code before
`final_*` grids are launched; deviations must be logged as decisions and reported.

## Design
- Datasets/tasks: nbaiot/binary, nbaiot/family, iot23/binary, iot23/behavior. Precision: uniform8, mixed (4/8/16), mixed2 (2/8/16).
- Frozen protocol: `docs/frozen_protocol.md`. Seeds 200-209 (10 seeds, never used before). Split: test.
- Attackers: 20% of clients, all in the lowest-bit tier (same clients under every precision setting). Adaptive evasion: 20-40% share, s_max in {1, 6}, worst case reported.
- Final defense set: fedavg, median, trimmed_mean, multikrum, bulyan, cclip, rfa, fltrust, flame (lite), nat2, bk_cclip, bk_rfa (+ nat_naive in the evasion grid). The original noise-aware trust `nat` and nat_naive are excluded from the main final grid because validation showed them dominated (clean iot23 macro-F1 0.22 and 0.48); they stay in the validation record.
- Primary metric: macro-F1. Secondary: miss rate (attack traffic called benign), backdoor success rate (ASR), honest low-bit exclusion, uplink bytes.
- Statistics: paired by (dataset, task, seed); Wilcoxon signed-rank; Holm correction within each hypothesis family; paired bootstrap 95% CI; effect sizes reported. Cells with 10 pairs can reach p < 0.01.

## Hypotheses (each stated with the validation evidence that motivated it)
- **H1 heterogeneity cost.** On iot23 (non-IID by capture), clean macro-F1 of median, Bulyan, Multi-Krum, trimmed mean, RFA and nat2 is at least 0.05 below FedAvg; on the IID re-partition the gap is under 0.02. (validation: gaps of 0.1-0.6 on iot23, ~0 on IID controls)
- **H2 precision non-inferiority.** For every aggregator, the mean macro-F1 difference between mixed (or mixed2) and uniform8, averaged over attacks, is within +/-0.02 on nbaiot and within +/-0.03 on iot23. Violations are reported per cell, not hidden.
- **H3 low-bit exclusion bias.** For Multi-Krum and Bulyan without attack, the exclusion rate of honest 2-bit clients (mixed2) is at least 1.5x the rate of uniform8 mcu-tier clients, while overall exclusion is unchanged by construction. (validation: Multi-Krum 0.35 vs 0.16-0.22; Bulyan 0.46-0.63 vs 0.36-0.37)
- **H4 noise-cover is a budget effect.** The extra macro-F1 drop caused by noise_cover under mixed2 relative to uniform8 is not larger than the drop under the budget-matched control (8-bit clients, 2-bit budget) for any aggregator after Holm correction. (validation grid bench_nc, 10 seeds.) This was already tested on validation seeds 100-109; the test run repeats it.
- **H5 model-replacement backdoor.** With boost 5 and half of the attackers' attack-class rows triggered, backdoor success rate is at least 0.9 for FedAvg, median, trimmed mean, Multi-Krum, RFA and centered clipping on both datasets; Bulyan and nat2 on nbaiot are the expected exceptions (ASR below 0.2). ASR is reported net of the no-attack ASR of the same rule because the trigger alone moves some predictions on iot23.
- **H6 adaptive evasion, worst case.** The attacker is evaluated at s_max in {1, 6} and the reported miss rate per seed is the larger of the two (the validation s_max sweep showed that reputation-based rules look robust at s_max=6 but fail at s_max=1, so a single cap flatters them). On iot23 binary at 30% attackers, FedAvg and at least five of median, trimmed mean, Multi-Krum, Bulyan, centered clipping, RFA, FLAME-lite, nat_naive, nat2 have worst-case miss rate above 0.5; FLTrust stays below 0.3. On nbaiot, median, Bulyan, centered clipping and RFA have worst-case miss rate below 0.05 at 20% attackers and below 0.35 at 30%.
- **H7 bucketing trade-off.** On iot23/behavior (clean), bk_rfa has macro-F1 at least 0.08 above rfa and bk_cclip is within +/-0.02 of cclip. Under adaptive evasion on nbaiot at 30% attackers (worst case over s_max), bk_rfa and bk_cclip have miss rates at least 0.3 higher than rfa and cclip. (validation: bk_rfa clean 0.833 vs rfa 0.712; nbaiot evasion at 30%: bk_rfa 1.0 vs rfa 0.002, bk_cclip 1.0 vs cclip 0.002.)
- **H8 root-set assumption.** FLTrust with a pooled root set of at least 20 rows per class has clean macro-F1 within 0.02 of FedAvg on every dataset/task except iot23/behavior (within 0.05); with 2 rows per class it loses at least 0.10 on iot23; with a single-device root set it loses at least 0.5 on iot23 and less than 0.01 on nbaiot. (validation: bench_root)

## Not hypotheses (reported descriptively)
nat/nat_naive/nat2 rankings; FedProx (validation: no effect); model-family check; communication cost (mixed tiers average 8 bits, so uplink bytes equal uniform INT8 by construction; the saving is against float32, 4x, and an 8-bit downlink cuts total traffic by about 60%).

## Final grids
final_main (12 defenses x 9 attacks x 3 precision x 4 tasks x 10 seeds), final_evade (13 defenses x 2 binary tasks x 3 precision x 3 shares x 2 s_max x 10 seeds), final_ctrl (budget-matched noise_cover control), final_iid (IID control), final_root (root size and source). All on the test split with seeds 200-209.

## What would change the plan
If `bench_evade` or `bench_bucket` show a method that is clearly better on validation, it is added to the final grid with a logged decision and its own hypothesis.
