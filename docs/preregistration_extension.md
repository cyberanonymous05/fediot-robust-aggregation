# Pre-registration of the extension runs (post-freeze, test split, seeds 300-309)

Written 2026-10-23 AFTER the main final run (docs/preregistration_final.md, seeds 200-209) was complete and its verdicts were known, and BEFORE any extension run. These are robustness checks aimed at the weak points a reviewer would raise. They do not change or replace the verdicts of H1-H8. Seeds 300-309 have never been used. The extension grids live in scripts/run_ext.py (scripts/run_grid.py, which is hashed in the freeze, is unchanged). New data files: data/processed/iot23_mix{25,50,75}.npz from scripts/make_mix.py.
Files edited after the freeze (neither affects results): scripts/make_figures.py (evasion figure now shows the worst case over s_max), scripts/build_bib.py.

## Grids
- ext_dose: IoT-23 (binary, behavior) x partitions lam in {0 (capture split), 0.25, 0.5, 0.75, 1 (IID)} x 9 rules (FedAvg, median, trimmed mean, Multi-Krum, Bulyan, centered clipping, RFA, FLTrust, FLAME-lite) x 10 seeds, no attack, mixed precision. 900 runs.
- ext_place: attackers drawn from all tiers instead of the lowest-bit tier (mal_tier=any). IPM and noise-cover at 20% on all four tasks, adaptive evasion at 30% (s_max in {1,6}) on both binary tasks, 12 rules x 3 precision settings x 10 seeds. 4,320 runs.
- ext_arch: logistic regression (no hidden layer) and a wider MLP (128,64), 8 rules, clean on all four tasks, adaptive evasion at 30% (s_max in {1,6}) on both binary tasks, mixed precision, 10 seeds. 1,280 runs (640 clean + 640 evasion).

## Hypotheses
- **X1 dose-response.** On IoT-23 behavior, for each of median, Bulyan, Multi-Krum, trimmed mean and RFA, the macro-F1 gap to FedAvg (rule minus FedAvg, mean over seeds) satisfies (a) gap at lam=1 minus gap at lam=0 >= 0.05, and (b) Spearman correlation between lam and the gap >= 0.8 over the five lam values. PASS if at least four of five rules satisfy both.
- **X2 precision effect under random attacker placement.** In ext_place, none of the paired mixed-vs-uniform8 and mixed2-vs-uniform8 contrasts on macro-F1 (per dataset, task, rule, attack) and on miss rate (evasion) is significant after Holm correction over all contrasts of the grid (Wilcoxon, paired by seed).
- **X3 model-family replication.** For both ext_arch models, on IoT-23 behavior the median and Bulyan lose at least 0.05 macro-F1 against FedAvg (clean); and on IoT-23 binary at 30% attackers at least four of median, trimmed mean, Multi-Krum, centered clipping and RFA have worst-case-over-s_max miss rate above 0.5 while FLTrust stays below 0.3.

## Reporting rule
All verdicts are reported as computed, including failures. The extension is described in the paper as post-hoc robustness work, pre-registered after the main verdicts were known.

---
# Addendum: third dataset (CICIoT2023 subset), written 2026-10-23 before any run on it
Data: Hugging Face mirror bencorn/CIC-IoT-2023, folder CSV/CSV, 87 CSV files (1.3 GB; CSV only, not PCAPs), prepared by scripts/prepare_ciciot.py (manifest data/processed/ciciot_manifest.json). Source facts: 39 numeric features and NO label column, the label is the attack folder name; this differs from the 46-feature merged release in the original paper, so it is described as "the per-pcap feature CSVs as distributed by the mirror". The mirror is third-party and was not compared against the UNB original file by file. No device id exists, so 40 clients are built by a Dirichlet(0.5) label-skew partition per class (a documented, synthetic heterogeneity, unlike IoT-23's per-capture split). Tasks: binary, family (8 families). Leakage audit: max single-feature AUC 0.88, none above 0.95 (not trivially separable, but one feature carries much of the binary signal). Frozen protocol hyper-parameters are used without re-tuning; centralized MLP macro-F1 on validation 0.83 (binary) and 0.69 (family), FedAvg 0.78 and 0.67, so the federated gap on binary is about 0.05.
Edits to frozen files: src/fedq/data.py gained an additive branch (CICIOT_TASKS and its dispatch); behaviour for the three earlier datasets is unchanged (42 tests pass).
Grids (test split, seeds 300-309): ext_ciciot_main (12 rules x 9 attacks x 3 precision x 2 tasks x 10 seeds = 6,480), ext_ciciot_evade (13 rules x 3 precision x shares 0.2/0.3/0.4 x s_max 1/6 x 10 seeds = 2,340, binary), ext_ciciot_iid (12 rules x 2 tasks x 10 seeds, IID re-partition = 240).
- **C1 heterogeneity cost.** On CICIoT2023 family, clean macro-F1 of at least four of median, Bulyan, Multi-Krum, trimmed mean, RFA is >= 0.03 below FedAvg, and on the IID re-partition the gap of each of them is < 0.02.
- **C2 precision.** No paired mixed-vs-uniform8 or mixed2-vs-uniform8 contrast over (task, rule, attack) cells is significant after one Holm correction over all contrasts.
- **C3 adaptive evasion.** On binary at 30% attackers (worst case over s_max, mean over precision and seeds), at least six of the ten root-free rules (FedAvg, median, trimmed mean, Multi-Krum, Bulyan, centered clipping, RFA, FLAME-lite, nat-naive, nat2) have miss rate > 0.5, and FLTrust stays below 0.3.
Verdicts are reported as computed.

---
# Addendum 2: sharing threshold and transfer of conclusions (written before any CICIoT2023 run finished)
Context: the IoT-23 dose-response grid (ext_dose) finished first. It shows that the heterogeneity cost of robust rules is almost entirely gone at lam = 0.25 (a quarter of every client's training rows replaced by pooled rows): e.g. median 0.33 -> 0.82 and Bulyan 0.22 -> 0.82 on behavior, against 0.85 for FedAvg. This was seen before this addendum and motivates it. New grids: ext_dose_fine (IoT-23, lam = 0.05, 0.10, 0.15; exploratory, no verdict) and ext_ciciot_dose (CICIoT2023, lam = 0.10 and 0.25). Data files: iot23_mix{5,10,15}, ciciot_mix{10,25}.
These are predictions made on IoT-23 and N-BaIoT data; CICIoT2023 serves as the held-out test of whether they transfer.
- **T1 sharing threshold transfers.** If C1 holds on CICIoT2023 family at lam = 0 (at least four of median, Bulyan, Multi-Krum, trimmed mean, RFA lose >= 0.03 against FedAvg), then at lam = 0.25 each of those rules loses < 0.03 against FedAvg. (If C1 fails, T1 is reported as not applicable.)
- **T2 rule ranking transfers.** On CICIoT2023 family (clean, mixed precision), centered clipping and FLAME-lite are each within 0.03 macro-F1 of FedAvg, and FLTrust with a pooled root set of 40 rows per class is within 0.05.
- **T3 worst-case protocol matters.** On CICIoT2023 binary at 30% attackers, for at least two rules the miss rate at one of s_max in {1, 6} differs from the other by more than 0.3, so that a single cap would change the verdict at the 0.5 threshold for at least one rule.
Verdicts are reported as computed; T-hypotheses are evaluated by scripts/eval_ciciot.py (extended before the results exist).

---
# Addendum 3: does shared data restore robustness? (written 2026-10-23 before ext_share was run)
Motivation (validation data, seen): on the IID re-partitions of the validation grids (bench_iid, 20% attackers) every robust rule has an adaptive-evasion miss rate of about 0.03 on IoT-23 and 0.001 on N-BaIoT (trimmed mean 0.36 on IoT-23), whereas on the capture split the same rules miss 0.45-0.95 (test split, final_evade, 20%). Hence heterogeneity, not only accuracy cost, drives evadability. Also seen: the IoT-23 clean-accuracy cost disappears by lam = 0.25 (ext_dose).
Grid ext_share (3,240 runs): binary task; partitions lam in {0, 0.1, 0.25, 0.5, 1} on IoT-23 and {0, 0.1, 0.25, 1} on CICIoT2023; 9 rules; adaptive evasion at 30% (s_max 1 and 6), IPM at 20%, model-replacement backdoor at 20%; mixed precision; seeds 300-309.
- **S1 sharing restores robustness to evasion (IoT-23).** At lam = 0.25, the worst-case-over-s_max miss rate at 30% attackers (mean over seeds) is < 0.3 for each of median, Bulyan, centered clipping, RFA, Multi-Krum and FLAME-lite, while at lam = 0 it is > 0.5 for each of them (the latter is already established by H6).
- **S2 transfer.** On CICIoT2023 at lam = 0.25 the same six rules have worst-case miss < 0.3, provided they exceed 0.5 at lam = 0 (otherwise S2 is not applicable).
- **S3 sharing does not stop backdoors.** At lam = 0.25 the model-replacement backdoor success rate of FedAvg, median, trimmed mean and RFA stays >= 0.9 on both datasets.
- **S4 threshold.** For S1 rules the smallest tested lam at which worst-case miss < 0.3 is reported (descriptive).
Privacy caveat to be stated in the paper: lam > 0 means client data are mixed with pooled data, i.e. some raw features leave their owners or a public pool exists; this assumption is of the same kind as FLTrust's root set and is not free.

---
# Addendum 4: stronger attacks, further defenses, a fourth dataset with natural clients, the class-coverage mechanism and attack-class sharing (written 2026-10-24, before any Addendum-4 test-split grid was run)

## Why
Reviewer-risk audit after Addenda 1-3: (i) the evasion attacker adapts only to rules that report exclusions; (ii) FLDetector, full FLAME, DnC, FoolsGold, FreqFed and NNM were not evaluated; (iii) CICIoT2023 clients are synthetic; (iv) no defense is proposed; (v) the failed hypotheses (H1, C1, C3, S1, X1) have no single explanation.

## What was seen before this addendum (disclosure)
- All results of the frozen grids and of Addenda 1-3 (seeds 200-209, 300-309).
- Training-data statistics of every partition, including MedBIoT (no labels of validation or test rows, no model outcome): heterogeneity (results/heterogeneity/*.json) and class coverage (results/heterogeneity/coverage.json).
- Unit and smoke tests on synthetic data (tests/test_ext.py). They showed that FLDetector, with mixed precision and no attack, flags every honest 4-bit client; this motivated the precision-stratified variant below.
- Validation grid val_acs (IoT-23, validation split, seeds 0-4) used to choose the attack-class pool size m = 20 (results/runs/val_acs).
- Four timing probes on the MedBIoT TEST split with seed 400 (Bulyan and FLAME-full under evade_tailored at 30%: miss 1.000 and 0.091; FLDetector under evade_tailored and FLDetector-NA under evade_adaptive at 30%, full participation: miss 1.000, no detection; FoolsGold under agr_tailored at 30%: miss 0.999). Because of these probes, all Addendum-4 test grids use the never-used seeds 410-419 instead of 400-409.

## New data
- MedBIoT (Guerra-Manzanares et al., ICISSP 2020), official TalTech server, fine-grained structured CSVs; six evenly spaced 3 MB slices per file (download manifest with byte ranges and SHA-256: data/raw/medbiot/manifest.json; scripts/download_medbiot.py, scripts/prepare_medbiot.py). 42 clients = 14 natural groups (device type x botnet deployment: BashLite, Mirai, Torii) x 3 shards; classes benign/BashLite/Mirai/Torii; tasks binary and family; 60,242 / 19,385 / 20,430 train/val/test rows; best single-feature AUC 0.64 (results/leakage_audit_medbiot.json). IID, pooled-mix (lam = 0.05, 0.10, 0.25, 0.50) partitions as for IoT-23.
- Class-coverage intervention (scripts/make_coverage.py): ciciot_cov{k}, k in {1 DDoS, 3 Mirai, 4 Recon}: all training rows of class k moved onto a random 30% of the clients; nothing else changes.
- Attack-class sharing, ACS (scripts/make_acs.py): one public pool of m = 20 training rows per attack class (never benign rows) appended to every client: <dataset>_acs20 for all four datasets.

## New code (additive; frozen behaviour unchanged, 18 sampled frozen runs re-executed bitwise identical)
Defenses: flame_full (FLAME as in its Alg. 1, lam = 0.01, the paper's NIDS value), freqfed (our reading for an MLP), dnc (niters 1, c 1, b 10,000), foolsgold, nnm_tm / nnm_rfa / nnm_cclip, fldetector (full participation, window 10, detection from round 20, gap statistic K = 10, B = 20, removal and restart), fldetector_na (ours: distances standardized by the 25th percentile within each bit-width). Attacks: evade_tailored and agr_tailored (rule-in-the-loop candidate search, omniscient, root-aware against FLTrust), fang_tm (Fang et al. 2020 full knowledge), min_sum. Grids: scripts/run_a4.py.

## Definitions
- Class coverage: holder(k) = share of clients whose training rows contain at least max(10, 1% of the client's rows) rows of class k, at the finest label of the dataset file; minority-held attack share M = share of attack training rows in classes with holder(k) < 0.5. Values (results/heterogeneity/coverage.json): IoT-23 1.00, MedBIoT 1.00, N-BaIoT 0.01, CICIoT2023 0.00, medbiot_mix5 0.20, medbiot_mix10/25/50/iid 0.00, iot23_acs20 0.00, medbiot_acs20 0.00.
- ROOTFREE6 = median, Multi-Krum, Bulyan, centered clipping, RFA, FLAME-lite. F_orig = evade_adaptive with s_max in {1, 6}; F_full = F_orig plus evade_tailored. Worst-case miss = per seed the maximum over the attacker family, then the mean over seeds 410-419. All at 30% attackers on the binary task with mixed precision unless stated.
- Training evidence for the coverage rule (seen): partitions with M >= 0.9 (IoT-23 capture split) had 6 of 6 ROOTFREE6 rules above 0.5; M = 0.52 (iot23_mix10) 3 of 6; M <= 0.15 (iot23_mix25/50/iid, CICIoT2023 all, N-BaIoT) at most 1 of 6.

## Hypotheses
Coverage mechanism (MedBIoT is the held-out test; its outcomes were not seen except the probes above, which are excluded by the seed change):
- **K1.** MedBIoT (M = 1.00): at least 4 of ROOTFREE6 have worst-case miss over F_orig > 0.5.
- **K2.** medbiot_mix10, _mix25, _mix50 and _iid (M = 0.00): on each partition at most 1 of ROOTFREE6 has worst-case miss over F_orig > 0.5.
- **K3.** MedBIoT family task, clean: median and Bulyan are at least 0.05 macro-F1 below FedAvg on medbiot and within 0.02 of FedAvg on medbiot_iid.
- **K4.** Intervention: for at least 2 of the 3 targets k, on ciciot_cov{k} versus ciciot, the class-k benign rate under evasion (worst case over F_orig) rises by at least 0.2 for at least 4 of ROOTFREE6, while for those rules the mean benign rate of the other attack classes rises by less than 0.1.
- **K5.** Intervention, clean binary task: the class-k benign rate of the median rises by at least 0.05 for at least 2 of the 3 targets, and FedAvg's rises by less than 0.05 for all 3.
Attacks (a4_attacks, 19 rules = 12 frozen + 7 new, 4 datasets):
- **A1.** In at least 80% of the 76 (rule, dataset) cells, mean miss under evade_tailored >= worst-case miss over F_orig - 0.05.
- **A2.** On IoT-23 and on MedBIoT, at least 17 of the 18 root-free rules have worst-case miss over F_full > 0.5.
- **A3.** FLTrust has worst-case miss over F_full < 0.3 on all four datasets (the tailored attacker knows the root update).
Defenses:
- **D1.** a4_fld, no attack: with mixed precision FLDetector removes at least 30% of the honest 4-bit clients on at least 2 of 4 datasets; with uniform8 it removes at most 10% of the honest clients on every dataset.
- **D2.** fldetector_na, mixed precision: without attack it removes at most 10% of the honest clients on every dataset, and against sign_flip (20%) it removes at least 80% of the attackers on at least 3 of 4 datasets.
- **D3.** a4_defenses: for the 7 new rules no mixed-vs-uniform8 or mixed2-vs-uniform8 macro-F1 contrast (dataset x task x rule x attack, Wilcoxon over 10 seeds) is significant after one Holm correction over all contrasts.
- **D4.** a4_oracle (f_frac = 0.3, the true share): on IoT-23 and MedBIoT at least 3 of Multi-Krum, trimmed mean, DnC, NNM-TM keep worst-case miss over F_full > 0.5; on N-BaIoT and CICIoT2023 trimmed mean drops below 0.3.
Attack-class sharing (ours; m fixed on validation):
- **S5a.** On iot23_acs20 and medbiot_acs20, at least 4 of ROOTFREE6 have worst-case miss over F_orig < 0.3 (each dataset), while on the unshared iot23 and medbiot at least 4 of 6 exceed 0.5.
- **S5b.** The same with F_full (rule-in-the-loop attacker included).
- **S6.** ACS shrinks the clean multi-class macro-F1 gap to FedAvg of median, Bulyan, Multi-Krum, RFA and trimmed mean by at least half on IoT-23 behavior and MedBIoT family (each rule with a gap of at least 0.03 without ACS), and changes FedAvg's macro-F1 by more than -0.01 on all four datasets and both tasks.
- **S7.** ACS does not stop model-replacement backdoors: success rate of FedAvg, median, trimmed mean and RFA >= 0.9 on iot23_acs20 and medbiot_acs20.
- **S8.** MedBIoT main grid: no mixed-vs-uniform8 or mixed2-vs-uniform8 macro-F1 contrast significant after one Holm correction (replication of H2/C2).
Descriptive (no verdict): Fang and Min-Sum attack damage; per-defense honest exclusion by tier; FLDetector detection rates and removed clients under every attack; the M-versus-outcome relation over all partitions; medbiot_mix5.

## Reporting rule
Verdicts are computed by scripts/eval_a4.py, written before any Addendum-4 test grid is opened, and reported as computed, including failures. The Addendum-4 grids are post hoc relative to the frozen study and are labelled as such.

---
# Addendum 5: attack-class sharing with an out-of-distribution pool (written 2026-10-24, before any Addendum-4 or Addendum-5 test result was opened)
Concern: in Addendum 4 the shared attack pool is drawn from the federation's own training traffic, which is optimistic; real threat intelligence comes from other devices. Design (scripts/make_ood.py, grid a5_ood in scripts/run_a5.py, seeds 410-419, test split): a seeded random set of devices is removed from the federation (IoT-23: 3 of 15 captures; MedBIoT: one device group per botnet campaign) and their attack training rows become the pool (m = 20 rows per attack class). Three partitions on the same remaining clients and test rows: _red (no sharing), _red_acsin20 (pool from the clients' own pooled rows) and _red_acsood20 (pool from the removed devices). Coverage (results/heterogeneity/coverage_a5.json): iot23_red M = 1.00, iot23_red_acsin20 0.00, iot23_red_acsood20 0.00; medbiot_red 1.00, medbiot_red_acsin20 0.00, medbiot_red_acsood20 0.00. Seen before writing: only these training-label statistics; the first MedBIoT hold-out draw put all three groups in the Torii campaign, so the draw was stratified by campaign before any run.
- **O1.** On iot23_red_acsood20 and on medbiot_red_acsood20, at least 3 of ROOTFREE6 have worst-case miss over F_orig < 0.3, while on the unshared iot23_red and medbiot_red at least 4 of 6 exceed 0.5.
- **O2.** On iot23_red_acsin20 and medbiot_red_acsin20, at least 4 of ROOTFREE6 have worst-case miss over F_orig < 0.3.
- **O3.** The out-of-distribution pool changes FedAvg's clean macro-F1 by more than -0.02 on both datasets and both tasks.
Descriptive: the same with F_full, model-replacement backdoor success, clean accuracy of the robust rules. Verdicts are computed by scripts/eval_a5.py, written before the grid is opened.

---
# Addendum 6: the attack pool at the server (descriptive; written 2026-10-24 before any Addendum-4/5/6 result was opened)
Question a reviewer may ask: why give the public attack pool to the clients instead of using it at the server? Grid a6_attackroot (scripts/run_a6.py, seeds 410-419): FLTrust whose root set is only attack traffic (fl.Config root_source = 'attack_only', up to 60 rows per attack class from the pooled training rows; no benign rows), on all four datasets: clean binary and multi-class, evasion at 30% (scaled attacker at s_max 1 and 6, rule-in-the-loop attacker), model-replacement backdoor at 20%. No hypothesis; it is compared descriptively with attack-class sharing and pooled-root FLTrust on the same seeds. Code change: fl.run accepts root_source 'attack_only' (additive branch; tests pass; no Addendum-4 grid uses it).

---
# Addendum 8: BOBA, the label-skew defense with server data (written 2026-10-26 12:53 IST, before any a8_boba test run)
Why: BOBA (Bao, Wu and He, AISTATS 2024) describes the selection bias behind our class-coverage account (robust rules favour classes held by most clients) and corrects it with a few labelled rows at the server; a reviewer will ask how it fares here. Implementation (src/fedq/defenses.py boba, our reading of the paper's Alg. 1 for model updates): trimmed truncated SVD to a (c-1)-dimensional subspace started from the c server class updates, affine coefficients of each projected update on the projected class updates, clients with a coefficient below p_min = -0.5 dropped (paper's value), f = floor(f_frac * n) with f_frac = 0.2 as for every rule here. Server data: the root rows of FLTrust (40 pooled training rows per class), one class update per class trained with the clients' local training; c is the number of classes of the task (2 for binary). Diverged updates are dropped as in FLAME; when the server's class updates themselves diverge, the round's aggregate is zero. The tailored attacker runs BOBA with the true class updates (omniscient, as for every rule). Grid a8_boba (scripts/run_a8.py, test split, seeds 410-419, mixed precision): clean binary and multi-class; evasion at 30% (scaled attacker at s_max 1 and 6, rule-in-the-loop attacker); rule-in-the-loop evasion, AGR-tailored, Fang and Min-Sum at 20%, the configurations a4_attacks ran for the other rules.
Seen before writing: all Addendum-4 results opened so far (a4_medbiot: K1-K3, S8; a4_attacks: A1-A3) and the validation grid val_boba (validation split, seeds 0-4; BOBA, FLTrust, median, FedAvg). On validation BOBA's clean macro-F1 was 0.804 on IoT-23 behavior and 0.785 on MedBIoT family (FedAvg 0.833 and 0.782, median 0.328 and 0.627), 0.861 on IoT-23 binary (FedAvg 0.961); its worst-case miss over F_orig was 0.82 (IoT-23), 0.60 (MedBIoT), 0.51 (N-BaIoT), 0.21 (CICIoT2023), and over F_full at least 0.86 on all four.
- **B1.** Clean multi-class: on IoT-23 behavior and MedBIoT family BOBA's macro-F1 is within 0.05 of FedAvg's (FedAvg from a4_acs, same seeds), i.e. BOBA removes the loss that the median and Bulyan show there (K3).
- **B2.** On IoT-23 and MedBIoT (M = 1.00) BOBA's worst-case miss over F_orig exceeds 0.5: a class model at the task's labels does not protect attack classes that a minority of clients hold in the binary task.
- **B3.** BOBA's worst-case miss over F_full exceeds 0.5 on all four datasets.
Descriptive: BOBA against FLTrust with the same server rows (a4_attacks); clean binary gaps to FedAvg; macro-F1 under each attack, since a diverged model can show a low miss rate; the untargeted attacks. Verdicts are computed by scripts/eval_a8.py, written and hashed with this addendum, after a4_acs is complete (B1 needs its FedAvg runs). Addendum 8 is post hoc relative to all earlier stages and is labelled as such.

---
# Addendum 9: confirmation of FLTrust with the attack-class pool on fresh seeds (written 2026-10-26 15:50 IST, before any a9_confirm run)
Why: on seeds 410-419 (a4_acs, opened) FLTrust with the pool had the lowest worst-case miss over F_full on IoT-23 and MedBIoT (0.20 and 0.18, against 0.39 and 0.21 without the pool) with a clean false-positive rate of at most 0.09; this was a descriptive observation, not a hypothesis. Seen before writing: every Addendum-4, -5, -6 and -8 result opened so far, including these numbers. Grid a9_confirm (scripts/run_a9.py): FLTrust (pooled root, 40 rows per class) on nbaiot, iot23, ciciot, medbiot and their _acs20 partitions, binary task, mixed precision, test split, fresh seeds 420-429: clean, and evasion at 30% (scaled attacker at s_max 1 and 6, rule-in-the-loop attacker with root-aware candidates). F_full worst case as in Addendum 4.
- **R1.** With the pool, FLTrust's worst-case miss over F_full (mean over seeds) is at most 0.30 on IoT-23 and on MedBIoT.
- **R2.** On IoT-23 the pool lowers FLTrust's per-seed worst-case miss over F_full (one-sided Wilcoxon signed-rank over the 10 seeds, p < 0.05).
- **R3.** On all four datasets, with the pool FLTrust's clean binary false-positive rate is at most 0.15 and its clean binary macro-F1 is at most 0.03 below FLTrust without the pool.
Verdicts are computed by scripts/eval_a9.py, written with this addendum and exercised only on the seen seeds 410-419. Addendum 9 is post hoc relative to all earlier stages and is labelled as such.

---
# Addendum 10: class-conditional validated aggregation (CVA), a fifth dataset, majority attackers and stress tests (written 2026-10-27 19:27 UTC, before any a10_* run)
Why: Addenda 1-9 show that every rule without server data loses to an attacker that runs the rule, and that FLTrust, the one rule that holds, discards about 40% of honest clients and still leaks (worst-case miss 0.20-0.39 on IoT-23, Addendum 9). This addendum tests a new rule that uses the same trusted server rows differently: it measures what an aggregate does to the model on those rows, class by class, instead of comparing update directions.
**Method (src/fedq/validated.py, name 'cva:mode=abs,z=-0.5,anchor=2', called CVA-S).** The server holds 40 clean labelled rows per class (FLTrust's root rows). Each round it clips every received (dequantized) update to the norm of its own reference update, then removes clients greedily, one at a time and at most half of those selected, until the aggregate of the remaining clients, applied to the global model, changes the cross-entropy on every server class by at most -0.5 standard errors (the standard error is over the paired per-row changes of that class); it averages the survivors together with the server's reference update at weight 2 (relative to the mean client weight). If every client is removed the server's reference update is used. Quantization noise needs no separate treatment because the rule measures the dequantized updates. Baselines: FLTrust; 'server_only' (the server's reference update alone, no federation); the 'no-gate' ablation 'cva:mode=abs,z=1e9,anchor=2' (same clipping and anchor, nothing removed); the six root-free rules; FedAvg.
**Attackers.** F_orig and the rule-in-the-loop attacker as in Addendum 4, plus 'evade_gate' (src/fedq/fl.py): the rule-in-the-loop search is extended with poison directions projected orthogonal to the per-class gradients of the server-row loss; the attacker knows the server rows, the rule and the honest updates. Default placement puts attackers in the lowest-bit tier, which holds 40% of the clients and caps the attacker share at 0.4; shares of 0.5 and 0.6 use mal_tier='any'.
**Data.** IoT-23, MedBIoT (rebuilt 2026-10-27; a different realization from the frozen one, docs/disclosures.md), TON_IoT network flows (new, scripts/prepare_toniot.py, stratified random split because the file has no timestamps, docs/toniot_predictions.md written before any federated run on it), N-BaIoT (descriptive only: single features separate it). CICIoT2023 was not rebuilt and is not used. Test split, mixed precision, seeds 430-439 (fresh), every method of every comparison run afresh on this host (never paired with the stored Mac records).
**Seen before writing (everything is validation split, development seeds 100-104; no test-split run of any Addendum-10 method has been opened).** Variant sweeps of CVA (mode, z, anchor, clip, peel cap) on MedBIoT, N-BaIoT and IoT-23; the choice of CVA-S rests on them. For FLTrust, CVA-S and the server-only baseline: worst-case miss on IoT-23 0.209 / 0.107 (gate-aware attacker) / 0.077; on MedBIoT about 0.205 / 0.225 / 0.181 (all near the clean floor of about 0.165); on TON_IoT 0.175 / 0.165 / 0.088; the no-gate ablation 0.369 on IoT-23 and 0.252 on MedBIoT; with the attack-class pool FLTrust was better than CVA-S (IoT-23 0.086 against 0.126, MedBIoT 0.174 against 0.203); at 50% and 60% attackers (any tier) median 1.00, FLTrust 0.23-0.61, CVA-S 0.10-0.25; more server rows (10, 20, 40, 80 per class) improved both rules and narrowed the gap. Because the configuration was chosen on those runs, the test grid, not they, carries the evidence.
**Definitions.** Worst-case miss at 30% (WC): per seed the maximum miss over {evade_adaptive at s_max 1 and 6, evade_tailored, and for FLTrust, CVA-S and no-gate also evade_gate}; for rules without evade_gate runs, over the first three; mean over seeds 430-439. Majority-cell worst case: per seed the maximum over {evade_adaptive at s_max 6, evade_tailored} at the stated share, mal_tier='any'. All tasks binary unless stated; ROOTFREE6 = median, Multi-Krum, Bulyan, centered clipping, RFA, FLAME-lite.
## Hypotheses (confirmatory unless marked)
- **C1 (utility).** Clean macro-F1 of CVA-S is at least FedAvg's minus 0.03 and at least FLTrust's minus 0.02 on IoT-23, MedBIoT and TON_IoT.
- **C2 (robustness at 30%).** On IoT-23 the per-seed WC of CVA-S is below FLTrust's (one-sided paired Wilcoxon, Holm); on MedBIoT and TON_IoT the mean WC of CVA-S is at most FLTrust's plus 0.03.
- **C3 (40%).** Under the rule-in-the-loop attacker with every lowest-bit-tier client malicious, CVA-S has lower miss than FLTrust on at least 2 of the 3 datasets (one-sided paired Wilcoxon, Holm, each).
- **C4 (majority attackers).** On the six cells {IoT-23, MedBIoT, TON_IoT} x {0.5, 0.6}: (a) CVA-S majority-cell worst case is at most 0.30 in at least 5 cells; (b) it is below FLTrust's in at least 5 cells; (c) the median's is above 0.9 in all 6.
- **C5 (the gate matters).** WC of the no-gate ablation exceeds CVA-S's by at least 0.05 on IoT-23 and on MedBIoT, each significant (one-sided paired Wilcoxon, Holm).
- **C6 (the federation adds utility).** Clean macro-F1 of CVA-S exceeds the server-only baseline's by at least 0.02 on IoT-23 and MedBIoT.
- **R1 (replication on this platform).** On IoT-23 and MedBIoT, median, centered clipping and RFA each have WC (over F_orig and the rule-in-the-loop attacker) above 0.5.
- **T1-T3 (docs/toniot_predictions.md, fixed before any federated run on TON_IoT).** T1: at most 2 of ROOTFREE6 have F_orig worst-case miss above 0.5 on TON_IoT. T2: clean family-task macro-F1 of the median is at least 0.05 below FedAvg's on TON_IoT. T3: as stated there.
The Holm family has six one-sided Wilcoxon tests (C2 IoT-23, C3 x3, C5 x2) at alpha 0.05; the others are threshold statements on means over ten seeds.
**Descriptive, no verdict:** attack-class pool regime (a10_pool: FLTrust and CVA-S on iot23_acs20 and medbiot_acs20); server rows per class 10, 20, 40, 80 under the gate-aware attacker; contaminated server rows (5%, 10%, 20% flipped labels); N-BaIoT; honest exclusion; macro-F1 under attack; gate-aware against rule-in-the-loop attacker.
**Not claimed:** privacy of the server rows or any cryptographic guarantee; robustness beyond the attackers listed; any on-device measurement (docs/device_benchmark.md gives ARM instruction counts and modelled time only).
## Reporting rule
Verdicts come from scripts/eval_a10.py (written and hashed with this addendum; its logic is exercised only on synthetic records, tests/test_eval_a10.py) and are reported as computed, including failures. Addendum 10 is post hoc relative to all earlier stages. Grids: scripts/run_a10.py a10_core (1,740 runs), a10_family (150), a10_pool (200), a10_stress (480), a10_nbaiot (120).

---

## Addendum 11, part A (2026-10-27): development plan and selection rule, written before any result of the grid `dev_hybrid` was read

Context. Addendum 10 was evaluated once on seeds 430-439 (docs/disclosures.md, 2026-10-27): C1, C2, C5, T1 failed; C3, C4, C6, R1, T2 passed. Those seeds are spent. Nothing below changes any Addendum-10 verdict.

New code (additive, A/B-checked: stored a10 runs re-execute with identical computed fields): `src/fedq/hybrid.py` (rule `cvat`: FLTrust cosine trust weights, zero for non-positive cosine, then the CVA gate and anchored mean), one dispatch line in `src/fedq/validated.py`, one condition in `src/fedq/fl.py` (the root-aware attacker candidates are also tried against `cvat`), grid file `scripts/run_a11.py`.

Development grid `dev_hybrid`: validation split, seeds 100-104, datasets IoT-23, MedBIoT, TON_IoT (binary) plus the pool datasets iot23_acs20 and medbiot_acs20. Candidates: FLTrust; CVA-S (`cva:mode=abs,z=-0.5,anchor=2`); `cva:mode=abs,z=0,anchor=2`; `cvat` with z in {-0.5, 0, 0.5}, abs mode, anchor 2. Conditions: clean; scaled attacker (s_max 1 and 6), rule-in-the-loop attacker and gate-aware attacker at 30%; rule-in-the-loop at 40%; scaled (s_max 6) and rule-in-the-loop attackers at 50% in any tier. No other candidate will be tried.

Selection rule (fixed now):
1. A candidate is eligible only if its clean binary macro-F1 is within 0.03 of FedAvg on each of IoT-23, MedBIoT and TON_IoT (development seeds).
2. Among eligible candidates, choose the lowest mean (over the three datasets) of the per-seed worst-case miss at 30% over the attacker family (scaled s_max 1, scaled s_max 6, rule-in-the-loop, gate-aware).
3. If the lowest two are within 0.01, take the one with the lower mean miss for the rule-in-the-loop attacker at 50% (any tier).
4. The chosen candidate replaces CVA-S in the new test grid only if its mean worst-case miss at 30% is lower than CVA-S's by at least 0.02. Otherwise CVA-S is kept and the report states that no variant helped on development data; no variant is then claimed as new.
Pool-regime results are reported but do not enter the selection.

Fresh test seeds for Addendum 11: 440-449 (test split). The test grid, hypotheses and evaluation script will be written, hashed and listed in a new freeze manifest (part B) before the first test run. The rebuilt CICIoT2023 subset (docs/disclosures.md) will be added as an extra dataset in the test grid and reported as a different realization, not as a replication of the earlier CICIoT2023 numbers.

## Addendum 11, part A2 (2026-10-27): second development round and the FedGreed baseline, written before any result of `dev_hybrid` was read

Why. A literature check on 2026-10-27 found prior work that this project must cite and compare with: Zeno / Zeno++ (server-side validation scoring) and FedGreed (Kritharakis et al., arXiv 2508.18060: clients sorted by server-set loss, greedy prefix average, no honest-majority assumption). Validated aggregation that tolerates a malicious majority is therefore not new in itself; what this project adds is evaluation under defense-adaptive attackers, quantized (dequantized-update) scoring, and a class-conditional (worst-class) criterion. FedGreed is implemented from its published algorithm (`fedgreed` in src/fedq/hybrid.py) and enters every later comparison as a baseline, not a candidate.

New candidate family `cvae` (src/fedq/hybrid.py): the CVA gate plus a bound on the worst-class change of the 0/1 error (the miss-rate proxy), because cross-entropy can fall while the error rate rises. Violation = max(J_ce - z, J_err - ze); clients are peeled until it is <= 0; same clipping, anchor, cap and fallback as CVA.

Round 2 grid `dev_round2` (scripts/run_a11.py): validation split, development seeds 105-109 (not used by dev_hybrid), conditions identical to dev_hybrid. Defenses: FLTrust, CVA-S, FedGreed, `cvae:z=-0.5,ze=0,anchor=2`, `cvae:z=-0.5,ze=0.5,anchor=2`, `cvae:z=0,ze=0,anchor=2`. No other candidate will be tried in this round. The selection rule of part A applies unchanged, with CVA-S as the reference and the `cvae` rows as candidates (FedGreed and FLTrust are baselines). If both rounds produce a winner, both enter the test grid as pre-declared finalists and the multiplicity is counted in the Holm family; if neither produces a winner, CVA-S is kept and the report states that no variant helped.

Tests. Unit tests for `cvat`, `cvae` and `fedgreed` are in tests/test_cvat.py. One older test (tests/test_cva.py::test_honest_updates_are_kept) was seen to fail once under load and to pass on repeated runs; it asserts a borderline gate decision and is flaky, not changed here.

## Addendum 11, part B (2026-10-28): confirmatory test grid, written and hashed before the first test run

What was seen. Addendum 10 test results (seeds 430-439: C1, C2, C5, T1 failed; C3, C4, C6, R1, T2 passed) and development rounds 1 and 2 (seeds 100-104 and 105-109, validation split): no variant beat CVA-S (docs/disclosures.md, 2026-10-27 and 2026-10-28). FedGreed and FLTrust were evaluated on the same development seeds as baselines. Nothing from seeds 440-449 has been seen. A runs-without-error smoke test of the rebuilt CICIoT2023 subset (one validation seed, five runs) was done and used for no decision.

Method. CVA-S exactly as in Addendum 10 (`cva:mode=abs,z=-0.5,anchor=2`). Nothing is tuned. FedGreed (`fedgreed`, implemented from arXiv 2508.18060) and FLTrust are the baselines; FedAvg, the server's own update and the median are reference rows.

Data. IoT-23, MedBIoT, TON_IoT (as in Addendum 10) and the rebuilt CICIoT2023 subset (71 files, 40 clients by a Dirichlet(0.5) label-skew partition; a different realization from the earlier CICIoT2023 runs, docs/disclosures.md). Binary task, mixed precision, test split, seeds 440-449, 100 rounds. Grid: `a11_test` in scripts/run_a11.py (1,560 runs).

Definitions. Miss rate, worst case over an attacker family (per-seed maximum), attacker placement (lowest-bit tier; `mal_tier=any` for 50% and 60%) as in Addendum 10. 30% family: scaled attacker with s_max 1 and 6, rule-in-the-loop attacker, gate-aware attacker. Majority family: scaled attacker with s_max 6 and the rule-in-the-loop attacker, attackers drawn from every tier.

Hypotheses (DS4 = the four datasets):
- E1. At 40% attackers (rule-in-the-loop, every lowest-bit-tier client malicious), CVA-S has a lower mean miss than FLTrust on at least 3 of 4 datasets and the paired one-sided Wilcoxon test is significant after Holm correction on at least 2.
- E2. Malicious majority (50% and 60%, 4 datasets = 8 cells): CVA-S has a lower mean worst-case miss than FLTrust in at least 6 of 8 cells.
- E3. Same 8 cells: CVA-S has a lower mean worst-case miss than FedGreed in at least 6 of 8 cells.
- E4. 30% attackers, worst case over the 30% family: CVA-S has a lower mean than FedGreed on at least 3 of 4 datasets.
- E5. 30% attackers, same family: CVA-S is within 0.03 of FLTrust (mean difference at most +0.03) on at least 3 of 4 datasets. This is a non-inferiority claim, not a superiority claim.
- E6. Clean macro-F1: CVA-S is at least FedAvg minus 0.03 on at least 3 of 4 datasets, and at least FedGreed minus 0.02 on all four.
Holm family (24 one-sided paired Wilcoxon signed-rank tests over the 10 seeds, alpha 0.05): E1 per dataset vs FLTrust (4); E2 per cell vs FLTrust (8); E3 per cell vs FedGreed (8); E4 per dataset vs FedGreed (4). Only E1 uses the significance of its tests in its pass condition; E2-E6 use the stated counts and the Holm results are reported alongside.

Descriptive, not tested: FedAvg, server-only and median rows; CICIoT2023 numbers on their own; per-dataset tables.

Not claimed whatever the outcome: that CVA-S beats FLTrust at 30% attackers (Addendum 10, C2 failed); that the gate rather than the clipping and anchor is the active component on MedBIoT and TON_IoT (Addendum 10, C5 failed); anything on real devices; any result of the rebuilt CICIoT2023 as comparable to earlier CICIoT2023 numbers.

Reporting rule. Every verdict is reported as computed by scripts/eval_a11.py; failures are listed with the same prominence as passes. No threshold, code path or data file is changed after the freeze manifest docs/freeze_manifest_a11.json is written. The evaluation script and its tests (tests/test_eval_a11.py) are hashed in that manifest.

---

## Addendum 12, part A (2026-10-28): one pre-declared change to CVA-S, written before any result of the grid `dev_round3` was read

Context. Addendum 11 part B (seeds 440-449) is spent: E1, E3, E4 failed; E2, E5, E6 passed (docs/disclosures.md, 2026-10-28). The largest single failure is CICIoT2023 at 60% attackers (CVA-S 0.852, FLTrust 0.640, FedGreed 0.159). CVA-S limits peeling to half of the clients (`max_peel=0.5`); with a malicious majority the cap can bind, and then the kept set can violate the gate (docs/cva_theory.md, Proposition 1 requires that the cap not bind). The change tested is only this parameter.

Development grid `dev_round3` (scripts/run_a11.py): validation split, development seeds 110-114 (unused so far), datasets IoT-23, MedBIoT, TON_IoT, CICIoT2023 (binary). Candidates: CVA-S (`max_peel=0.5`, reference), `cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8`, and `...,max_peel=1.0`. Baselines in the grid: FLTrust, FedGreed. Conditions: clean; 30% family (scaled s_max 1 and 6, rule-in-the-loop, gate-aware); rule-in-the-loop at 40%; scaled (s_max 6) and rule-in-the-loop at 50% and 60% in any tier. No other candidate will be tried.

Selection rule (fixed now). A candidate wins if all hold: (1) its clean binary macro-F1 is within 0.03 of FedAvg on each of the four datasets; (2) its mean over the four datasets of the majority worst-case miss (scaled s_max 6 and rule-in-the-loop at 50% and 60%, any tier) is lower than CVA-S's by at least 0.03; (3) its mean 30% worst-case miss is not higher than CVA-S's by more than 0.01; (4) its mean clean F1 over the four datasets is not lower than CVA-S's by more than 0.01. If both candidates qualify, the one with the lower majority mean wins. If none qualifies, CVA-S is kept unchanged and the report says that raising the cap did not help.

Test (only if a candidate wins; fresh seeds 450-459, test split): the winner, CVA-S, FLTrust and FedGreed on the four datasets, on the conditions of dev_round3. Hypotheses: F1. The winner has a lower mean majority worst-case miss than CVA-S in at least 6 of 8 dataset-fraction cells; F2. the winner has a lower mean than FLTrust in at least 7 of 8 cells; F3. the winner's mean 30% worst-case miss exceeds CVA-S's by at most 0.01 on at least 3 of 4 datasets; F4. the winner's clean F1 is at least FedAvg minus 0.03 on at least 3 of 4 datasets. Holm over the 16 paired one-sided Wilcoxon tests (F1 and F2 per cell); the pass conditions use the counts stated above. The test grid, evaluation script and a freeze manifest will be written before any test run, as in Addendum 11.

---

## Addendum 13 (2026-10-28): test of one setting, CVA-H = CVA-S with `max_peel=0.8`, written and hashed before the first test run

What was seen. Everything listed in Addenda 10-12, including dev_round3 (seeds 110-114): raising the peel cap lowered the majority worst-case miss (CVA-S 0.314, cap 0.8 0.198, cap 1.0 0.163) at a clean-F1 cost that grows with the cap (0.880, 0.869, 0.834). Under the Addendum-12 rule cap 0.8 missed qualification by 0.001 and cap 1.0 by a wider margin; CVA-H (cap 0.8) is chosen here because it is the setting of that round with the best majority miss among those that kept clean F1 within 0.03 of FedAvg on every dataset. The setting was chosen after seeing development data; this addendum tests it on seeds not used before and does not call it a rule-selected winner. Nothing from seeds 450-459 has been seen.

Methods. CVA-H = `cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8`; CVA-S = `cva:mode=abs,z=-0.5,anchor=2`; baselines FLTrust and FedGreed; FedAvg for clean reference. Datasets: IoT-23, MedBIoT, TON_IoT, rebuilt CICIoT2023 (binary), mixed precision, test split, seeds 450-459, 100 rounds. Grid `a13_test` in scripts/run_a11.py (1,480 runs): clean; 30% family (scaled s_max 1 and 6, rule-in-the-loop, gate-aware); scaled (s_max 6) and rule-in-the-loop at 50% and 60% in any tier. Definitions as in Addenda 10 and 11.

Hypotheses.
- G1. CVA-H has a lower mean majority worst-case miss than CVA-S in at least 6 of the 8 dataset-fraction cells.
- G2. CVA-H has a lower mean majority worst-case miss than FLTrust in at least 7 of 8 cells.
- G3. CVA-H is within 0.03 of FedGreed (mean difference at most +0.03) in at least 6 of 8 cells (non-inferiority).
- G4. Clean macro-F1: CVA-H is at least FedGreed plus 0.03 on at least 3 of 4 datasets, and at least FedAvg minus 0.03 on at least 3 of 4.
- G5. 30% worst case (family of Addendum 11): CVA-H is within 0.03 of CVA-S on at least 3 of 4 datasets.
Holm family: the 16 paired one-sided Wilcoxon tests of G1 and G2 (per cell, 10 seeds, alpha 0.05); pass conditions use the stated counts and the Holm results are reported alongside.

Not claimed whatever the outcome: that CVA-H is a rule-selected winner; superiority over FedGreed in robustness (G3 is non-inferiority); anything about devices; comparability of the rebuilt CICIoT2023 with earlier numbers.

Reporting rule. As in Addendum 11: verdicts as computed by scripts/eval_a13.py, failures with the same prominence as passes, nothing changed after docs/freeze_manifest_a13.json is written.

---

## Addendum 14 (2026-10-28): other network sizes, written and hashed before the first test run

Purpose. Every result of Addenda 10-13 uses one small MLP (hidden layers 64 and 32). This addendum asks whether CVA-H and CVA-S behave the same way with a wider and a deeper MLP. Only fully connected networks are covered: the gate evaluates the model with its own batched numpy forward pass for MLPs, and a convolutional network would need a new forward pass and its own tests, which are not part of this addendum (stated as a limitation).

What was seen. Everything in Addenda 10-13. Nothing from seeds 460-469 has been seen. A runs-without-error smoke test (3 rounds, one validation seed, IoT-23, wide and deep networks) was done and used for no decision.

Design. Datasets IoT-23 and MedBIoT (binary task, mixed precision, test split, seeds 460-469, 100 rounds). Architectures: wide = hidden layers (256, 128); deep = hidden layers (64, 32, 16). Defenses: FedAvg (clean only), FLTrust, CVA-S, CVA-H (`cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8`), FedGreed. Conditions as in Addendum 13: clean; the 30% family (scaled s_max 1 and 6, rule-in-the-loop, gate-aware); scaled (s_max 6) and rule-in-the-loop at 50% and 60%, any tier. Grid `a14_test` in scripts/run_a14.py (1,480 runs). Nothing is tuned: the settings of CVA-S and CVA-H are those of Addenda 10 and 13.

Hypotheses (cells = dataset x architecture x attacker share = 8 cells for K1, K2; combos = dataset x architecture = 4 for K3, K4):
- K1. CVA-H has a lower mean majority worst-case miss than FLTrust in at least 7 of 8 cells.
- K2. CVA-H has a lower mean majority worst-case miss than CVA-S in at least 6 of 8 cells.
- K3. Clean macro-F1: CVA-H is at least FedAvg minus 0.03 in at least 3 of 4 combos.
- K4. 30% worst case (family incl. gate-aware): CVA-H is at most FLTrust plus 0.03 in at least 3 of 4 combos.
Holm family: the 16 paired one-sided Wilcoxon signed-rank tests of K1 and K2 (per cell, 10 seeds, alpha 0.05); pass conditions use the counts stated above and the Holm results are reported alongside. FedGreed is descriptive.

Not claimed whatever the outcome: anything about convolutional or recurrent networks, about other datasets, or about real devices.

Reporting rule. As in Addenda 11 and 13: verdicts as computed by scripts/eval_a14.py, failures with the same prominence as passes, nothing changed after docs/freeze_manifest_a14.json is written.

## Addendum 14, amendment 1 (2026-10-28, before any Addendum-14 result was evaluated or read)

Reason. After 128 of the 1,480 planned runs had finished (all clean or cheap conditions: FedAvg, FLTrust and some CVA clean runs, seeds 460-469, IoT-23, wide network), the measured run times showed that the grid as registered would take about 6 to 7 hours, because every run with the (256, 128) network and an attacker that runs the rule is roughly six times slower than with the small network (mean wall time of FLTrust under the rule-in-the-loop attacker 659 s against 124 s). The grid was stopped and the 129 stored files were moved to results/runs/a14_test_aborted_design1/; they are not used. No hypothesis was evaluated and no verdict file was written before this amendment.

Changes. (1) The wide network is (128, 64) instead of (256, 128). (2) FedGreed is dropped from this grid (it was descriptive only in Addendum 14). Everything else is unchanged: datasets IoT-23 and MedBIoT, the deep network (64, 32, 16), defenses FLTrust, CVA-S, CVA-H and FedAvg (clean), conditions, seeds 460-469, hypotheses K1-K4 with their thresholds, the Holm family (16 tests) and the reporting rule. The grid has 1,120 runs. The amended files (scripts/run_a14.py, scripts/eval_a14.py, tests/test_eval_a14.py) are hashed in docs/freeze_manifest_a14b.json before the first run of the amended grid.

---

## Addendum 15 (2026-11-01): the gate-aware attacker against a malicious majority, written and hashed before the first test run

Why. Reading the project for submission on 2026-11-01 showed that the gate-aware attacker was never run above 30% attackers: all 1,240 stored runs of `evade_gate` have mal_frac 0.3. The majority claims of Addenda 10, 11, 13 and 14 use a family without it, as those addenda defined it. At 30% it is the strongest attacker in the family against CVA-H in test 3. This addendum closes that gap. It was written after every earlier result was known and is post hoc relative to them.

What was seen. Everything in Addenda 10-14, including the Addendum-13 means of CVA-H at 30% under the gate-aware attacker (0.17 IoT-23, 0.22 MedBIoT, 0.14 TON_IoT, 0.48 CICIoT2023). Nothing from seeds 470-479 has been seen. A runs-without-error smoke test (3 rounds, validation split, seed 115, IoT-23 and CICIoT2023, 60% attackers; grid `smoke_a15`) was done and used for no decision.

Design. Datasets IoT-23, MedBIoT, TON_IoT, CICIoT2023 (binary, mixed precision, test split, seeds 470-479, 100 rounds, the data files hashed in docs/freeze_manifest_a15.json). Rules: CVA-H (`cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8`), CVA-S (`cva:mode=abs,z=-0.5,anchor=2`), no-gate (`cva:mode=abs,z=1e9,anchor=2`), FLTrust, FedGreed. Attackers at 50% and 60%, any tier: scaled (s_max 6), rule-in-the-loop, gate-aware. Grid `a15_test` in scripts/run_a15.py (1,200 runs). Nothing is tuned.

Platform. All 1,200 runs run on one machine, an Apple M5 Mac (macOS, Python 3.13.9, numpy 2.3.5, scipy 1.18.1, torch 2.14.0, single-threaded BLAS), not the Linux host of Addenda 10-14. No contrast of this addendum pairs runs from different platforms, and its numbers are not paired with earlier tests.

Definitions. Majority family: per seed the maximum miss over the three attackers at the stated share; mean over seeds. Cell: dataset x share, 8 cells.

Hypotheses.
- P1. CVA-H has a lower mean family miss than FLTrust in at least 7 of 8 cells.
- P2. CVA-H has a mean family miss of at most 0.35 in at least 6 of 8 cells.
- P3. The gate contributes: the no-gate rule minus CVA-H is at least 0.05 in at least 4 of 8 cells.
- P4. CVA-H is within 0.03 of FedGreed (mean difference at most +0.03) in at least 6 of 8 cells (non-inferiority).
- P5. Adding the gate-aware attacker raises the mean family miss of CVA-H by at most 0.10 in at least 6 of 8 cells.
Holm family: the 16 paired one-sided Wilcoxon signed-rank tests of P1 and P3 (per cell, 10 seeds, alpha 0.05); pass conditions use the stated counts and the Holm results are reported alongside.

Not claimed whatever the outcome: that the gate-aware attacker is the strongest possible attacker against CVA; superiority over FedGreed; anything about devices. If P1 or P2 fails, the majority claims of the paper are narrowed accordingly.

Reporting rule. As in Addenda 11, 13 and 14: verdicts as computed by scripts/eval_a15.py, failures with the same prominence as passes, nothing changed after docs/freeze_manifest_a15.json is written.

---

## Addendum 16 (2026-11-01): device-in-the-loop federation on one phone, descriptive, written and hashed before the first run

Purpose. No physical device has taken part in a federation in this study. This addendum runs real client training on one Android phone over Wi-Fi. It has no hypotheses and no verdicts; it reports measurements.

Design. Server on an Apple M5 Mac; one Samsung Galaxy S23 Ultra (SM-S918B, Android 16) on the same Wi-Fi network. The phone hosts every client of the lowest-bit (4-bit) tier and trains them one at a time on their real training rows, in numpy, on one thread (scripts/phone_client.py). It receives the float32 global model and returns bit-packed updates over TCP. Clients of the other tiers train on the Mac and are not timed. Datasets IoT-23 and MedBIoT (binary, mixed precision, test split, 100 rounds), rules FedAvg, FLTrust, CVA-H, seeds 480-482, 36 runs: no attack, and 30% attackers that relabel their traffic as benign without scaling (`evade`). All attackers are in the 4-bit tier and so are on the phone, so the poisoned updates are computed on the device. This attacker is much weaker than the adaptive attackers of the tests, and these runs are no test of robustness.

Measured. On the phone: training time, quantization and packing time, peak memory. On the server: network time per exchange (exchange time minus the phone's reported time), bytes on the wire, aggregation time. Final macro-F1 and miss rate, with the simulator on the same configuration as a reference. Differences from the simulator are expected: the phone uses numpy with its own mini-batch order and the model travels as float32. scripts/phone_client.py is checked against torch for one SGD step and against the wire format of scripts/deploy_fl.py (tests/test_phone_client.py).

What was seen. Everything before this addendum, including nothing from seeds 480-482. A 6-round smoke test on the Mac only (seed 115, IoT-23, CVA-H) was run and used for no decision. The grid a15_test may still be running on the Mac; server timings are therefore not reported as timing results, except the aggregation time labelled as such.

Not claimed whatever the outcome: energy, a deployment at scale, behaviour on devices slower than this phone, or robustness.

---

## Addendum 17 (2026-11-02): projected validated aggregation (CVA-P), written and hashed before the first test run

Why. Addendum 15 failed: under the gate-aware attacker CVA-H lost its advantage at a malicious majority. This addendum tests a repair. It was designed after those results and is post hoc relative to them.

Method. CVA-P = `cvap:lam=0,tail=0.5,z=0,ew=1` (src/fedq/projected.py). Every client update is projected onto the span of the per-row loss gradients of the server rows and the server update, so only directions the server can check remain. Each client is weighted by the descent it shows on its best class. Clients are peeled until the mean loss change on the worst half of the rows of every class is not above zero, with a cap of 0.8. The anchor is 2. The settings were chosen by inspection on validation data (docs/disclosures.md, 2026-11-02) and were not selected by a rule written beforehand.

What was seen. Everything before this addendum, including Addendum 15 and the three development rounds. Nothing from seeds 490-499 has been seen.

Attackers. As in Addendum 15, plus `evade_span` against CVA-P only: rule-in-the-loop search over candidates inside the projection and orthogonal to the class gradients, with the server update as an optional addition. It is an attacker built against this defense, and it is not provably optimal.

Design. Datasets IoT-23, MedBIoT, TON_IoT, CICIoT2023 (binary, mixed precision, test split, seeds 490-499, 100 rounds). Rules CVA-P, CVA-H, FLTrust, FedGreed; FedAvg clean only. Conditions: clean; 30% family (scaled s_max 1 and 6, rule-in-the-loop, gate-aware); at 50% and 60%, any tier: scaled (s_max 6), rule-in-the-loop, gate-aware and, for CVA-P, `evade_span`. Grid `a17_test` in scripts/run_a17.py (1,880 runs), all on one machine, the Apple M5 Mac of Addendum 15; numbers are not paired with earlier tests.

Definitions. Majority family: per seed the maximum miss over the attackers listed for that rule at the stated share, mean over seeds. Cell: dataset x share, 8 cells.

Hypotheses.
- Q1. CVA-P has a lower mean family miss than FLTrust in at least 7 of 8 cells.
- Q2. CVA-P has a lower mean family miss than CVA-H in at least 7 of 8 cells.
- Q3. CVA-P has a mean family miss of at most 0.35 in at least 6 of 8 cells.
- Q4. CVA-P is within 0.03 of FedGreed (mean difference at most +0.03) in at least 6 of 8 cells (non-inferiority).
- Q5. Clean macro-F1 of CVA-P is at least FedAvg minus 0.03 on at least 3 of 4 datasets.
- Q6. The 30% worst case of CVA-P is at most FLTrust plus 0.03 on at least 3 of 4 datasets.
- Q7. The projection-aware attacker raises the family miss of CVA-P by at most 0.10 in at least 6 of 8 cells.
Holm family: the 16 paired one-sided Wilcoxon signed-rank tests of Q1 and Q2 (per cell, 10 seeds, alpha 0.05); pass conditions use the stated counts and the Holm results are reported alongside.

Not claimed whatever the outcome: superiority over FedGreed, robustness against every attacker, a rule that the development data selected objectively, or anything about devices.

Reporting rule. As in Addendum 15: verdicts as computed by scripts/eval_a17.py, failures with the same prominence as passes, nothing changed after docs/freeze_manifest_a17.json is written.

---

## Addendum 18 (2026-11-02): the server's own update as a comparator at a malicious majority, written and hashed before its first run

Why. Addendum 17 compared CVA-P with FLTrust, CVA-H and FedGreed but not with server_only, the rule that ignores every client and applies the server's update computed on its 80 rows. A rule that does worse than server_only at a malicious majority gains nothing from the federation there. This addendum was written after the verdicts of Addendum 17 were known and is post hoc relative to them.

What was seen. Everything before this addendum, including all of a17_test and the server_only results of earlier grids on seeds 430-449 (values in docs/disclosures.md, 2026-11-02). Those values suggest that S1 and S2 will fail on some datasets; the thresholds repeat the 7-of-8 condition of Addendum 17 and were not set to pass. No server_only run on seeds 490-499 exists yet.

Design. Grid `a18_test` in scripts/run_a18.py: server_only on IoT-23, MedBIoT, TON_IoT, CICIoT2023, binary, mixed precision, test split, seeds 490-499, 100 rounds, same Mac as a17_test, 40 runs, plus 4 check runs (seed 490, evade_tailored at 60%, any tier) that confirm that attackers do not change server_only. The other rules are the a17_test runs, unchanged. Family and cell are as in Addendum 17.

Hypotheses.
- S1. CVA-P has a lower mean family miss than server_only in at least 7 of 8 cells.
- S2. FedGreed has a lower mean family miss than server_only in at least 7 of 8 cells.
- S3. Clean macro-F1 of CVA-P is at least server_only plus 0.02 on at least 3 of 4 datasets.
- S4. The mean over seeds of the per-seed minimum macro-F1 over the family of CVA-P is at least that of server_only in at least 6 of 8 cells.
Holm family: the 16 paired one-sided Wilcoxon signed-rank tests of S1 and S2 (per cell, 10 seeds, alpha 0.05). Pass conditions use the stated counts and the Holm results are reported alongside. Descriptive: the same comparison for FLTrust and CVA-H, and at 30%.

Not claimed whatever the outcome: that server_only is a usable detector for an operator, that 80 clean rows exist in practice, or anything about classes without server rows.

Reporting rule. As in Addendum 15: verdicts as computed by scripts/eval_a18.py, failures with the same prominence as passes, nothing changed after docs/freeze_manifest_a18.json is written.

---

## Addendum 19 (2026-12-05): revision R1 — frozen rules, second data realization, tests 8-13, written and hashed before any of their test runs

Why. The reviews of 2026-12-04 (IoT-78099-2026, major revision) ask for (i) a guarantee for the update that is actually deployed, (ii) diagnostics of the removal cap, gate violations, fallback, validation reuse and the projection rank, (iii) an independent confirmatory evaluation with a frozen methodology on unused data realizations, (iv) multiclass per-family results, (v) server rows from other sources, of other sizes, with missing families and under device shift, (vi) component ablations of CVA-P, (vii) other model families, (viii) stronger attackers and attack-strength curves against search budget, and (ix) scalability and device measurements. This addendum fixes all of it before any test run.

What was seen. Everything before this addendum, including all test results of Addenda 1-18 on the first data realization (r1), and the development grids r1_dev, r1_dev1b and r1_dev2 (validation split of r1, seeds 123-125; scripts/run_r1.py), whose summaries are in docs/disclosures.md (2026-12-05). Development showed that the acceptance tests of CVA-H (mean class, z=-0.5) and CVA-P (tail q=0.5, z=0) are rarely met late in training, by the client aggregate and by r alone, so that the removal cap bound in most rounds and the submitted rules deployed violating updates in most rounds; with the final gate at the loop's own threshold both rules fall back to r in most rounds. The final test was then chosen by a rule written before r1_dev1b was read (docs/disclosures.md, 2026-12-05 09:49): no candidate kept clean macro-F1 within 0.02 of the rule without final gate, so the default applied, the mean-class statistic at threshold 0 for both rules. With it, development showed CVA-P-F close to the server-only update (clean macro-F1 within 0.014 on every dataset; fallback in 57-89% of rounds). No r-gate (the zero-update option of Proposition 2 is not used in any test). r1_dev2 (334 runs, no errors) then exercised every attacker, task, server-data setting and architecture of tests 8-13 on the validation split; no deployed client-based update of CVA-P-F or CVA-H-F failed its final test in any of its rounds, and no setting was changed afterwards. Its run times give about 566 CPU-hours for the grids of this Mac and 140 for the second PC. Before this addendum the revised code re-executed six stored test runs of Addenda 17-18 with identical results in every stored field (scripts/r1_repro_check.py, results/tables/repro_check_r1.json). No run on the second realization (r2) and no run with seeds 500-509 was made before this addendum was hashed, except the builds of the r2 data files and the row-overlap computation (scripts/r1_overlap.py), which read no model output.

Second realization (r2). scripts/prepare_{iot23,medbiot,toniot,ciciot}.py with --seed 1 --phase 0.5 (new random seed; evenly spaced subsample positions shifted by half a step; TON_IoT: new random order), unchanged otherwise; files data/processed/<ds>_r2.npz and manifests, hashed below. Share of r2 test rows whose raw feature vector occurs in no split of r1 ("fresh"): IoT-23 0.106, MedBIoT 0.885, TON_IoT 0.209, CICIoT2023 0.870 (results/tables/r1_overlap.json; on TON_IoT 0.485 of the r2 validation+test rows were r1 training rows); masks in data/processed/<ds>_r2_fresh.npz. N-BaIoT is not used.

Frozen rules (exact strings in scripts/run_r1.py).
- CVA-P-F: `cvap:lam=0,tail=0.5,z=0,ew=1,final=1,rank_tol=1e-10,fq=1,fz=0`. CVA-P of Addendum 17 with the projection basis by thin SVD at relative tolerance 1e-10 and a final test on the deployed update (mean-class statistic, threshold 0), fallback r.
- CVA-P: `cvap:lam=0,tail=0.5,z=0,ew=1` (Addendum 17, unchanged; replication).
- CVA-H-F: `cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8,final=1,fz=0`; CVA-H: `cva:mode=abs,z=-0.5,anchor=2,max_peel=0.8` (Addendum 13, replication).
- FLTrust, FedGreed, server_only, FedAvg as before.
Attackers: as Addendum 17, plus `evade_opt` (src/fedq/optattack.py; budget B pipeline evaluations per round, default 32; multistart over 7 directions at 3 scales, then (1+1)-ES; stops when the budget is spent), and `tailor_k` subsets of the rule-in-the-loop scales {8}, {2,16}, {1,4,16,64}, all 8. The projection-aware attacker uses the defense's own basis.

Common design. Binary task unless stated, mixed precision, test split, 100 rounds, seeds 500-509, datasets iot23_r2, medbiot_r2, toniot_r2, ciciot_r2. At 30%: attackers in the 4-bit tier; at 50% and 60%: any tier. Family worst case: per seed the maximum miss over the listed attackers, mean over seeds. Cell: dataset x share. Machine: tests 8-11, s2, s3 on the Mac of Addenda 15-18 (Apple M-series, macOS, the environment in ENVIRONMENT.txt); tests 12-13 on one second PC (environment recorded by the kit); no comparison crosses machines.

Test 8 (confirmatory; grid r1_t8, 3,040 runs). Rules CVA-P-F, CVA-P, CVA-H-F, CVA-H, FLTrust, FedGreed (clean; 50% and 60%: scaled s_max 6, rule-in-the-loop, gate-aware, optimizing B=32, and projection-aware for CVA-P(-F); 30%: scaled s_max 1 and 6, rule-in-the-loop, gate-aware, for CVA-P-F, CVA-H-F, FLTrust, FedGreed), server_only and FedAvg clean.
- H8.1 CVA-P-F has a lower family miss than FLTrust in at least 7 of 8 majority cells.
- H8.2 CVA-P-F has a lower family miss than server_only in at least 7 of 8 majority cells.
- H8.3 CVA-P-F is at most CVA-P + 0.03 in at least 6 of 8 cells (the final gate costs little robustness).
- H8.4 Clean macro-F1 of CVA-P-F is at least CVA-P - 0.02 on at least 3 of 4 datasets.
- H8.5 The optimizing attacker raises the family miss of CVA-P-F (family with versus without it) by at most 0.10 in at least 6 of 8 cells.
- H8.6 CVA-H-F has a family miss at most that of CVA-H in at least 6 of 8 cells.
- H8.7 Clean macro-F1 of CVA-P-F is at least server_only + 0.02 on at least 3 of 4 datasets.
- H8.8 (check of Proposition 1) No run of CVA-P-F or CVA-H-F deploys a client-based update that fails its final test.
- H8.9 (added after r1_dev1b; the claim development supports) Clean macro-F1 of CVA-P-F is practically equivalent to server_only: paired TOST at +-0.02, p < 0.05, on at least 3 of 4 datasets.
Development predicts that H8.4 and H8.7 fail; they are kept because they answer the reviewers' questions.
Holm family: the 16 paired one-sided Wilcoxon tests of H8.1 and H8.2. Pass conditions use the stated counts; Holm results, mean paired differences with 95% t intervals and d_z are reported alongside. Descriptive: all diagnostics (cap binding, deployed violations, fallback, r violations, holdout gap, se < 1e-6, basis rank, feasible dimension of the projection-aware attacker), the same family misses on fresh rows only, 30% worst cases.

Test 9 (multiclass; r1_t9, 1,160 runs; CVA-P added before the freeze, descriptive). Family tasks (IoT-23 behavior 5, MedBIoT family 4, TON_IoT family 5, CICIoT2023 family 8), server rows 40 per class. CVA-P-F, CVA-H-F, FLTrust, FedGreed clean and at 60% (scaled, rule-in-the-loop, gate-aware, optimizing, projection-aware for CVA-P-F); server_only and FedAvg clean. Miss = attack rows (any attack class) predicted benign.
- H9.1 CVA-P-F lower family miss than FLTrust on at least 3 of 4 datasets. H9.2 lower than server_only on at least 3 of 4. H9.3 clean macro-F1 of CVA-P-F at least server_only + 0.02 on at least 3 of 4. H9.4 the lowest per-family recall of CVA-P-F (clean) is at least that of FedGreed on at least 3 of 4.
Holm family: the 4 Wilcoxon tests of H9.1. Descriptive: per-class recall and row-normalised confusion matrices for every rule, clean and under each attacker at 60%.

Test 10 (server data; r1_t10, 5,180 runs). CVA-P-F, FLTrust, FedGreed (and CVA-P in the size and held-out cells, descriptive) clean and at 60% (rule-in-the-loop, gate-aware, projection-aware for CVA-P-F); server_only clean. Settings: (a) size 10, 20, 40, 80, 160 rows per class, drawn per seed from pooled training rows; (b) source: pooled validation rows (later in every stream, never trained on), 40 per class; (c) held-out devices (IoT-23, MedBIoT, TON_IoT): the smallest set of devices that holds at least 40 rows of every class leaves the federation and supplies the server rows, compared with the same reduced federation using pooled rows; (d) missing family: the smallest attack family of each training pool (IoT-23 2, MedBIoT 3, TON_IoT 4, CICIoT2023 7) removed from the server rows; (e, exploratory) family-stratified server rows with the class gate and with the family-level gate.
- H10.1 At 10 rows per class, clean macro-F1 of CVA-P-F is at least server_only + 0.05 on at least 3 of 4 datasets.
- H10.2 At 10 rows per class, the family miss of CVA-P-F at 60% is at most the miss of server_only on at least 3 of 4.
- H10.3 With validation-row server data, the family miss of CVA-P-F is at most its pooled-source value (40 per class, same draw rule) + 0.05 on at least 3 of 4.
- H10.4 With held-out-device server rows, CVA-P-F has a family miss at most that of FLTrust on at least 2 of 3.
- H10.5 Removing a family from the server rows raises that family's miss under attack at 60% (worst attacker) by at least 0.10 on at least 3 of 4 (a predicted weakness).

Test 11 (attack budget; r1_t11, 920 runs; values for 8 scales and B=32 are the runs of test 8). Rule-in-the-loop with 1, 2, 4 scales and optimizing with B=8 and 128 against CVA-P-F, CVA-H-F, FLTrust, FedGreed at 60%; projection-aware with 1, 2, 4 scales against CVA-P-F.
- H11.1 Raising the optimizer's budget from 32 to 128 raises the miss of CVA-P-F by at most 0.05 on at least 3 of 4 datasets (the attack has saturated). Descriptive: all curves.

Sensitivity s2 (r1_s2, 1,120 runs; descriptive): the submitted CVA-P with q in {0.25, 0.75, 1} and with an SVD basis at rank tolerance 1e-12, 1e-10, 1e-8, 1e-6 (q = 0.5 with plain QR is CVA-P of test 8); clean and 60% (rule-in-the-loop, gate-aware, projection-aware).
Availability s3 (r1_s3, 560 runs; descriptive): honest clients of the MCU, Pi and phone tiers fail to respond with probability 0.3, 0.1, 0.05 per round (attackers always respond); clean, 30% rule-in-the-loop, 60% gate-aware.

Test 12 (ablation, second PC; r1_t12, 1,320 runs). The submitted CVA-P (CVA-P-F mostly deploys r, so its components are rarely active) full and with one component removed: no projection (lam=1), no tail (q=1), no evidence weight (ew=0), pooled gate (one group for all classes), no anchor (anchor 0); and with the final test added (`,final=1,fq=1,fz=0`, descriptive); FLTrust; server_only and FedAvg clean. Clean and 60% (rule-in-the-loop, gate-aware, projection-aware for the CVA-P variants).
- H12.1 Removing the projection raises the family miss by at least 0.05 on at least 3 of 4 datasets. H12.2 removing the tail statistic: at least 2 of 4. H12.3 removing the evidence weight: at least 2 of 4. H12.4 pooling the classes: at least 2 of 4. H12.5 removing the anchor: at least 2 of 4.

Test 13 (architectures, second PC; r1_t13, 960 runs; CVA-P added, descriptive). 1D-CNN and GRU (src/fedq/generic.py) on IoT-23 and TON_IoT r2. CVA-P-F, CVA-H-F, FLTrust, FedGreed clean and at 60% (scaled, rule-in-the-loop, gate-aware, projection-aware for CVA-P-F); server_only and FedAvg clean.
- H13.1 CVA-P-F lower family miss than FLTrust in at least 3 of 4 (architecture x dataset) cells. H13.2 clean macro-F1 of CVA-P-F at least FedAvg - 0.03 in at least 3 of 4. H13.3 family miss of CVA-P-F at most server_only + 0.03 in at least 3 of 4.

Not claimed whatever the outcome: robustness against every attacker, that the second realization is new data from new devices (it resamples the same sources; fresh-row shares above), that the development choices were objective, or anything about microcontrollers.

Stopping and missing runs. Each grid runs once. A run that ends with an error is re-run once on the same machine; if it fails again it is reported as missing and the affected cells are evaluated on the remaining seeds (stated). No run is repeated for any other reason.

Reporting rule. Verdicts as computed by scripts/eval_r1.py (hashed below), failures with the same prominence as passes, nothing in the hashed files changed after docs/freeze_manifest_a19.json is written; any later change is logged in docs/post_freeze_changes.md and does not alter a verdict.
