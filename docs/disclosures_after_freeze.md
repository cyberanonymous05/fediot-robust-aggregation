# Deviation log: entries written after the Addendum 19 freeze

These entries were appended to `docs/disclosures.md` after `docs/freeze_manifest_a19.json` was written. The entries up to 2026-12-05 20:30 IST were written before any result of tests 8-13 was read; the later entries record the public release, the runs on the second PC and on the Mac, their failures and evaluation, and the Raspberry Pi measurements. Entries about editing the manuscript text are not included.

## 2026-12-05 15:22 IST — Revision R1: decision to develop CVA-P-R (Addendum 20); written before any of its runs and before any A19 test result is read
Motivation, from development data only (r1_dev, r1_dev1b, r1_dev2): CVA-P-F deploys r in 57-89% of rounds and is within 0.014
clean macro-F1 of server_only, because its final test (no class's server-row loss may rise against theta) is failed by r itself in
71-89% of rounds. Reviewer 2 (comment 5) asks to enforce a comparison with the server-only candidate instead. Candidate rules
(CVA-P with final test against r, i.e. the deployed update may not be worse than r on any class):
  R_a = cvap:lam=0,tail=0.5,z=0,ew=1,final=1,rank_tol=1e-10,fq=1,fz=0,fref=1
  R_b = R_a + ",fstep=1" (if the anchored update fails, try r + 0.5 (out - r), then r + 0.25 (out - r), before deploying r)
Development grid r1_dev3 (validation split of r1, seeds 123-125, 4 datasets; separate code copy ../dev_a20, so that no file hashed in
freeze_manifest_a19.json changes while the A19 grids run): R_a and R_b clean and at 60% (gate-aware, rule-in-the-loop, projection-aware,
optimizing B=32); with family-stratified server rows (root_stratify=fine): R_a, R_b, CVA-P-F clean and gate-aware 60%, server_only clean,
FLTrust clean and gate-aware 60%.
Selection rule (fixed now): among R_a and R_b, keep those whose worst-case miss at 60% (per seed the maximum over gate-aware,
rule-in-the-loop, projection-aware and optimizing; mean over seeds; mean over datasets) is at most that of CVA-P-F + 0.03 (CVA-P-F
from r1_dev1b and r1_dev2, same seeds), and choose the one with the higher mean clean macro-F1. If neither qualifies, there is no
Addendum 20 rule and CVA-P-F stays the revised rule; this outcome is reported.
Reading rule: no result of r1_t8 ... r1_s2 is read before Addendum 20 is frozen (or abandoned), and Addendum 20's test uses seeds
600-609 on the test split of r2, never used by any run.

## 2026-12-05 15:25 IST — Amendment to the previous entry, before any r1_dev3 run
Candidate R_a (fref=1, paired against r) is dropped: on the synthetic unit-test problem it rejected honest-only aggregates in 9 of 10
seeds, because r is fit on the same server rows that judge it (the validation-reuse bias of Reviewer 2, comment 4). Candidates now:
  R_a = CVA-P-F + ",frel=1"            (threshold max(fz, J_f(r)): no worse than the server-only candidate on the worst class, both from theta)
  R_b = CVA-P-F + ",frel=1,fstep=1"    (same, with step-back r + 0.5 (out - r), r + 0.25 (out - r) before deploying r)
  R_c = CVA-P-F + ",fstep=1"           (absolute threshold fz=0 as in CVA-P-F, with step-back)
(CVA-P-F = cvap:lam=0,tail=0.5,z=0,ew=1,final=1,rank_tol=1e-10,fq=1,fz=0.) Grid r1_dev3 as stated, with these three candidates.
Selection rule unchanged; if two qualifying candidates are within 0.005 clean macro-F1, the one with the stronger guarantee is chosen
(R_c over R_a and R_b). Code: ../dev_a20 (copy of the A19 code plus options frel and fstep, default 0; tests/test_a20.py).

## 2026-12-05 18:35 IST — Revision R1: outcome of r1_dev3 and decision on Addendum 20; before any A19 test result is read
r1_dev3: 312 runs, 0 errors (../dev_a20/results/runs/r1_dev3). Selection computed by ../dev_a20/scripts/select_a20.py, which matches every
candidate run with the CVA-P-F run of identical configuration and task from r1_dev1b/r1_dev2 (duplicate CVA-P-F runs of one configuration
in r1_dev1b and r1_dev2 agree exactly). Validation split of r1, seeds 123-125, datasets ciciot, iot23, medbiot, toniot:
  worst-case miss at 60% (max of gate-aware, rule-in-the-loop, projection-aware, optimizing B=32; mean over seeds), clean macro-F1:
  CVA-P-F  worst 0.290 0.121 0.177 0.173 (mean 0.190)   clean 0.675 0.883 0.772 0.858 (mean 0.797)   clean-run fallback to r 0.76
  R_a      worst 0.447 0.141 0.172 0.298 (mean 0.265)   clean 0.722 0.891 0.774 0.882 (mean 0.817)   fallback 0.30
  R_b      worst 0.449 0.144 0.171 0.292 (mean 0.264)   clean 0.724 0.891 0.775 0.882 (mean 0.818)   fallback 0.21, step-back 0.10
  R_c      worst 0.293 0.120 0.179 0.173 (mean 0.191)   clean 0.678 0.883 0.771 0.855 (mean 0.797)   fallback 0.71, step-back 0.04
Rule threshold 0.190 + 0.03 = 0.220: R_a and R_b fail, R_c qualifies, so the rule selects R_c.
Decision: Addendum 20 is abandoned and test 14 is not run. R_c differs from CVA-P-F by at most 0.003 in every statistic above (mean clean
macro-F1 +0.000, mean worst case +0.001), so a confirmatory test of it would repeat test 8 at a cost of about 150 CPU-hours and add one more
rule variant to the paper. The rule did not foresee a qualifying candidate without effect; this decision is ours, made on development data
only, and is reported. CVA-P-F (Addendum 19) remains the revised rule.
Reported in the paper as development results, not as tested claims: (1) comparing the deployed update with the server-only candidate
(relative threshold, R_a/R_b; Reviewer 2 comment 5) raised mean clean macro-F1 by 0.02 and the mean worst-case miss at 60% by 0.075
(CICIoT2023 0.29 to 0.45, TON_IoT 0.17 to 0.30); (2) the step-back changed nothing measurable; (3) family-stratified server rows raised the
clean macro-F1 of server_only (0.791 to 0.840) and of CVA-P-F (0.797 to 0.837) alike, and lowered the gate-aware miss at 60% of CVA-P-F
(0.181 to 0.077) and FLTrust (0.443 to 0.180); with them, R_a/R_b were 0.012-0.015 above server_only in clean macro-F1 with gate-aware misses
0.083/0.077 (other attackers not run with stratified rows). The stratified-row setting is in test 10 (e) for CVA-P-F and server_only.
No change to any file hashed in freeze_manifest_a19.json. The A19 reading rule now waits only for the public deposit of PREREG_A19.zip.

## 2026-12-05 18:58 IST — Revision R1: Addendum 21 development (noise-tolerant final test); written before any of its runs and before any A19 test result is read
Motivation, from development data only. The final test of CVA-P-F deploys a client-based update only if the worst-class z statistic of
the paired server-row loss change is <= 0, i.e. if no class's mean loss rises at all. Late in training a useful update often raises one
class's loss slightly while lowering the other's, and with two classes a pure-noise change passes only about a quarter of the time,
which fits the 71-89% of rounds in which even r fails. Thresholds tried so far were 0 and -0.5 (stricter); a tolerance (z_f > 0:
deploy unless some class's loss rises by more than z_f standard errors) was never tried.
Candidates (code unchanged; option fz of the frozen CVA-P-F):
  T_1 = cvap:lam=0,tail=0.5,z=0,ew=1,final=1,rank_tol=1e-10,fq=1,fz=1
  T_2 = ... fz=1.645   (no class significantly worse, one-sided 5% per class)
  T_3 = ... fz=2.5
Grid r1_dev4 (../dev_a20, validation split of r1, seeds 123-125, 4 datasets, 180 runs): each candidate clean and at 60% with the
gate-aware, rule-in-the-loop, projection-aware and optimizing (B=32) attackers. Test 8 is paused while it runs.
Selection rule (fixed now; ../dev_a20/scripts/select_a20.py with these candidates): a candidate qualifies if its worst-case miss at 60%
(per seed the maximum over the four attackers; mean over seeds and datasets) is at most CVA-P-F's + 0.03 AND its mean clean macro-F1 is at
least CVA-P-F's + 0.02 (a minimum gain, added after r1_dev3 selected a candidate without effect). Among qualifying candidates choose the
highest clean macro-F1; within 0.005, the smaller z_f. If none qualifies, there is no Addendum 21 rule, CVA-P-F stays, and this is reported.
If one is chosen: it is frozen as Addendum 21 (with hypotheses and the manifest) before test 14 runs on seeds 600-609 of the r2 test split.
All final-test candidates tried in this revision (A, B, C, B', R_a, R_b, R_c, T_1-T_3) are listed in the paper.
Correction (2026-12-05 18:38 IST): the heading time of the previous entry should read 18:37 IST (written before any r1_dev4 run).

## 2026-12-05 20:22 IST — Revision R1: outcome of r1_dev4 (Addendum 21 candidates); before any A19 test result is read
r1_dev4: 180 runs, 0 errors (../dev_a20/results/runs/r1_dev4); scored by ../dev_a20/scripts/select_a21.py (select_a20.py with the
T candidates added). Validation split of r1, seeds 123-125; per dataset ciciot, iot23, medbiot, toniot:
  CVA-P-F (z_f=0)   worst 0.290 0.121 0.177 0.173 (mean 0.190)  clean 0.675 0.883 0.772 0.858 (mean 0.797)  clean-run fallback 0.76
  T_1 (z_f=1)       worst 0.338 0.138 0.179 0.174 (mean 0.207)  clean 0.683 0.884 0.773 0.856 (mean 0.799)  fallback 0.66
  T_2 (z_f=1.645)   worst 0.307 0.143 0.176 0.175 (mean 0.200)  clean 0.684 0.894 0.774 0.856 (mean 0.802)  fallback 0.56
  T_3 (z_f=2.5)     worst 0.374 0.143 0.182 0.295 (mean 0.249)  clean 0.695 0.891 0.780 0.894 (mean 0.815)  fallback 0.30
Rule: worst <= 0.220 and clean >= 0.817. T_1 and T_2 fail the clean condition, T_3 fails both. No candidate qualifies: there is no
Addendum 21 rule, test 14 is not run, and CVA-P-F (Addendum 19) remains the revised rule. Test 8 resumed at 20:20.
Reading for the paper (development, not a tested claim): loosening the final test cut the share of rounds that deploy r from 0.76 to
0.30 but raised clean macro-F1 by at most 0.018, while the worst case rose by up to 0.06; CVA-P without any final test reached 0.836
(r1_dev1b) against FedAvg 0.888. The gap to FedAvg therefore comes mainly from confining clients to the server-row subspace with norm
at most ||r|| (Proposition 4), not from the final test. No further final-test candidates will be developed in this revision.
All final-test candidates tried: A, B, C (r1_dev1b), B' (CVA-H-F), R_a, R_b, R_c (r1_dev3), T_1, T_2, T_3 (r1_dev4).
Correction (2026-12-05 20:21 IST): the heading time of the previous entry should read 20:20 IST.
Note (2026-12-05 20:30 IST): the candidate list of the 20:20 entry omits A' (CVA-H-F, loop's test, r1_dev1b); eleven candidates in all.

## 2026-12-05 22:15 IST — Public release of the Addendum 19 pre-registration; reading rule met
GitHub release v1.0.0 of cyberanonymous05/fediot-robust-aggregation, published 2026-12-05T16:34:49Z; Zenodo record created
16:34:53Z, DOI 10.5281/zenodo.24867807 (all versions 10.5281/zenodo.24867806). Contents: docs/preregistration_extension.md and
docs/freeze_manifest_a19.json as frozen, the entries of this log written after the freeze (docs/disclosures_after_freeze.md), the
frozen code, analysis script, data selections and the tests that run without earlier-stage scripts (234 pass), a verification script.
Not included (authors' decision): this log as a whole, the processed .npz data (third-party sources), scripts/freeze_check.py and nine
test files that need earlier-stage scripts; verify_a19.py lists them as not included, and every included frozen file matches its hash.
Timing: the manifest was written at 07:53:35Z, the first r1_t8 run started at 07:53:50Z (13:23:50 IST), the release came after
the runs had started and before any result of r1_t8 ... r1_s2 was read. With Addendum 20 and 21 abandoned, the reading rule is met.

## 2026-12-07 IST — Second PC: kit self-test, one failure; tests 12-13 to run with the Haswell kernel setting
Before any run of r1_t12 or r1_t13, the kit on the second PC (x86-64 Linux) verified all 55 files against the Addendum 19
manifest and then failed 1 of 234 unit tests with the processor's native OpenBLAS kernels:
tests/test_ext.py::test_flame_noise_scale_is_lambda_times_median_norm (12 identical updates; FLAME kept 8 of 12, the test expects 12).
The input is a degenerate tie: the 12 cosine distances are exactly zero in exact arithmetic, and the native kernels' rounding makes
them unequal, which changes the clustering. FLAME is not a rule of r1_t12 or r1_t13 (their rules: CVA-P variants, CVA-H-F, FLTrust,
FedGreed, server only, FedAvg), and all tests of those rules passed natively. With the OpenBLAS kernel setting that selects the
Haswell (AVX2) code path all 234 tests passed. Decision: r1_t12 and r1_t13 run with that setting for every run, including resumed
runs, so every rule of each test shares one machine and one numeric configuration; no kit file is changed. The exact variable, CPU
model and Python version are recorded with the returned results. No result of r1_t12 or r1_t13 exists at the time of this entry.

## 2026-12-07 22:20 IST — Second PC: three r1_t12 runs ended with LinAlgError; Mac replay completes
At 18:48 IST three r1_t12 runs on the second PC (Intel Xeon Gold 6442Y, Linux, numpy 2.3.5 with OpenBLAS, OPENBLAS_CORETYPE=Haswell,
32 workers) ended with LinAlgError('SVD did not converge'). All three share one cell: iot23_r2, binary, rule
cvap:lam=0,tail=0.5,z=0,ew=1,anchor=0 (the no-anchor ablation), attack evade_span at 0.6; seeds 502, 507 and 509. This rule has no
rank tolerance, so its basis is computed by QR; the only SVD it calls is the rank diagnostic of projected.basis (one call per round),
which does not enter the aggregation. Copies of the three error files were taken before the kit's retry.
Replay on the Mac (Apple numpy, same code and config, seed 502; scratch copy, not written to results/): the run completes; all 100
SVD inputs were finite (largest absolute entry 1.37e3). The failure is therefore a convergence failure of the second PC's LAPACK
routine on finite input, not a divergence of the method. The replay's metrics were not read.
Decision, under the pre-registered crash rule: the kit's retry runs once on the same machine; runs that fail again are reported as
missing and the cell is evaluated on the remaining seeds, stated in the paper with this cause. Runs from the Mac are not mixed into
a cell of the second PC (one machine per study). No result of r1_t12 or r1_t13 had been read at the time of this entry.
Correction (2026-12-07 22:25 IST): "therefore ... not a divergence of the method" overstates the replay. Runs differ across platforms,
so the second PC's inputs at the failing round were not observed; the replay shows only that the method stays finite on the Mac for
this config. The likely cause is the second PC's LAPACK routine; a divergence on that machine is not excluded.

## 2026-12-07 23:35 IST — r1_t12 complete on the second PC; the three failed runs failed again
Report from the second PC: r1_t12 wrote 1,320 files; the single pre-registered retry of 229aad0cd86a, 92545eff2d25 and a149e49c2871
ended again with LinAlgError('SVD did not converge'). Under the crash rule these three runs are missing: the cell iot23_r2 x
cvap:lam=0,tail=0.5,z=0,ew=1,anchor=0 x evade_span at 0.6 is evaluated on seeds 500, 501, 503-506, 508 (seven), stated in the paper.
The missing seeds are not missing at random (a numerical failure in one trajectory may relate to its outcome), which the paper
notes. r1_t13 has started on the same machine and setting. No result of r1_t12 or r1_t13 had been read at the time of this entry.

## 2026-12-08 00:20 IST — r1_t12 received, verified and evaluated
Received t12_results.tgz from the second PC (sha256 c4d79194...bd5543, matches the PC's report). 1,320 files; every file's config
matches its id in the frozen r1_t12 grid (0 mismatches, 0 missing, 0 extra); 3 errors as reported. CPU Intel Xeon Gold 6442Y, kit
Python 3.12.3, OPENBLAS_CORETYPE=Haswell, 32 workers (setting_log.txt). eval_r1.py and run_r1.py match the Addendum 19 hashes.
Verdicts (frozen eval_r1.py t12): H12.1 failed (2 of 4; 3 needed), H12.2 failed (1 of 4), H12.3 failed (1 of 4), H12.4 failed
(0 of 4; the pooled test had a lower worst case than the per-class test on IoT-23, MedBIoT and CICIoT2023, 95% intervals below 0),
H12.5 held (4 of 4). The IoT-23 no-anchor cell uses seven seeds; with the three missing runs at miss 0 its mean would be 0.70.
Paper text corrected to the pre-registered design: test 12 ablates the submitted CVA-P (not CVA-P-F); CVA-P-F enters as CVA-P with
the final test added (descriptive). The paper no longer attributes the robustness at a malicious majority to the class-conditional
test. Table generator change: interval markers and the seven-seed note added to tab_ablation (presentation only).
Correction (2026-12-07 23:43 IST): the heading time of the previous entry should read 2026-12-07 23:40 IST.

## 2026-12-08 03:29 IST — r1_t13 received from the second PC, verified and evaluated
RESULTS_send_back.tgz (sha256 56bb3e2cf1a4f002d8c747b86144696226330f1328d3b5fde80c14a57a2bd93a) arrived 2026-12-08 03:27 IST with RUN_NOTE.txt and setting_log.txt (single start 2026-12-07 18:00 IST, OPENBLAS_CORETYPE=Haswell, WORKERS=32, no resume). r1_t13: 960 files, 0 missing, 0 extra, 0 config mismatches against the frozen grid, 0 errors; wall time 12,841 s. The r1_t12 files in the archive are identical to those received 2026-12-07 23:36. scripts/eval_r1.py, run_r1.py and src/fedq/projected.py match freeze_manifest_a19.json. Frozen evaluation: H13.1 PASS (4 of 4), H13.2 FAIL (1 of 4), H13.3 PASS (3 of 4). Copied to results/runs/r1_t13 and logs/r1_t13_secondpc.log.

## 2026-12-08 11:03 IST — r1_t10 complete on the Mac, verified and evaluated
r1_t10 finished 2026-12-08 11:01:39 IST: 5,180 files, 0 missing, 0 extra, 0 config mismatches against the frozen grid, 0 errors. scripts/eval_r1.py matches freeze_manifest_a19.json. Frozen evaluation: H10.1 FAIL (0 of 4), H10.2 FAIL (0 of 4), H10.3 PASS (4 of 4), H10.4 PASS (3 of 3), H10.5 FAIL (2 of 4; the predicted weakness appeared on IoT-23 and MedBIoT only). Held-out devices chosen by fl.heldout_devices: IoT-23 device 12, MedBIoT device 10, TON_IoT devices 2, 4, 11, 12, 13, 15, 16. In the exploratory family-stratified cells on CICIoT2023 the miss rate of every rule falls to about 0.06 while the false-positive rate rises to about 0.59; reported as a trade-off, not a remedy. r1_t11 started 11:01:40.

## 2026-12-08 14:4x IST — r1_t11 complete on the Mac, verified and evaluated
920 result files, 0 missing, 0 extra, 0 config mismatches, 0 errors (start 11:01:40, done 14:16:42). Frozen .py files match the Addendum 19 manifest (51 checked). `python3 scripts/eval_r1.py t11`: H11.1 PASS (4 of 4; 3 needed): change in CVA-P-F miss from B=32 to B=128: IoT-23 -0.0009, MedBIoT +0.0004, TON_IoT -0.0007, CICIoT2023 +0.0037. Descriptive: CVA-P-F flat against rule-in-the-loop (<=0.008), projection-aware (<=0.021) and optimizer (<=0.007); optimizer at B=128 vs rule-in-the-loop at 8 scales +0.0002 to +0.0016 on three datasets, +0.010 on CICIoT2023; FedGreed rises with scales on IoT-23 (0.195-0.221 to 0.303) and CICIoT2023 (0.152 to 0.191), with budget on CICIoT2023 (0.153 to 0.196); CVA-H-F optimizer on CICIoT2023 0.291 to 0.382. Budget figure redrawn as a dataset grid (presentation only). r1_s3 started 14:16:42.

## 2026-12-08 15:1x IST — r1_s3 (client availability, descriptive) complete on the Mac, verified and evaluated
560 result files, 0 missing, 0 extra, 0 config mismatches, 0 errors (start 14:16:42, done 15:04:51). `python3 scripts/eval_r1.py s3` (descriptive, no hypotheses). Tiered non-response vs full response: CVA-P-F clean F1 within 0.001, miss (30% rule-in-the-loop, 60% gate-aware) within 0.010 on all four datasets; FLTrust miss at 60% +0.036 to +0.064 on all four; CVA-H-F MedBIoT 60% +0.019; FedGreed IoT-23 30% +0.065; FedAvg clean F1 IoT-23 -0.017, TON_IoT -0.012. r1_s2 started 15:04:51.

## 2026-12-09 01:xx IST — r1_s2 (sensitivity of CVA-P, descriptive) complete on the Mac, verified and evaluated; all Mac studies done
1,120 result files, 0 missing, 0 extra, 0 config mismatches, 0 errors (start 2026-12-08 15:04:51, done 00:47:52; MAC_TESTS_DONE). `python3 scripts/eval_r1.py s2` (descriptive). Worst-case miss at 60% / clean F1 for the submitted CVA-P: q=0.25 raises IoT-23 0.130 to 0.422 and CICIoT2023 0.395 to 0.418; q=0.75 and q=1 within 0.014 on IoT-23, MedBIoT, TON_IoT but CICIoT2023 0.457 and 0.487; clean F1 range <=0.009 over q. Basis: SVD tau 1e-12..1e-6 keeps 55-81 vectors (QR 81); across QR and tau, miss range <=0.015, clean F1 range <=0.006. Text states the SVD threshold is a numerical safeguard, not a measured robustness gain. New supplement table generator supp_sens (presentation only).

## 2026-12-15 22:4x IST — Raspberry Pi 5 client measurements (R1.8, R3.5; descriptive), plan written before the first run
Device: Raspberry Pi 5 Model B Rev 1.1, 8 GB, Raspberry Pi OS Lite 64-bit (Debian 13, Python 3.13.5, numpy 2.2.4 from apt), no fan or heatsink, official USB-C supply, Wi-Fi 2.4 GHz to a phone hotspot (it did not join on 5 GHz). No USB power meter was available.
(1) Federation, same protocol as Addendum 16 with the Pi in place of the phone; scripts/phone_federation.py and phone_client.py unchanged (PI_KIT/pi_client.py is byte-identical to phone_client.py). IoT-23 and MedBIoT, binary, mixed precision, test split, 100 rounds, FedAvg, no attack, seeds 480-482: 6 runs; server on the Apple M5 Mac. New wrapper scripts/pi_federation.py only redirects the output to results/device_federation_pi/. Measured on the Pi: epoch time on the real rows of every 4-bit client, packing time, max RSS; on the server: bytes on the wire with framing; and bytes counted by the Pi's wlan0 interface before and after each run (IP/TCP headers and ACKs included; a few KB of SSH and background traffic also included).
(2) Energy and working memory, new scripts/pi_energy.py (numpy, one thread): per dataset, idle and busy phases of 120 s alternate three times; busy = one local epoch of each 4-bit client of seed 480 on its real rows, in a loop. Power = sum of V x I over the rails reported by the board's power-management IC (vcgencmd pmic_read_adc), sampled about every 0.5 s. This is not wall power: it omits the PMIC's conversion losses and the 5 V input/USB rail, so the energy values are lower bounds and are labeled as PMIC readings. Energy per epoch = (mean busy - mean idle power) x median epoch time of the same run. Working memory = tracemalloc peak during one local epoch, per client.
The phone row of Table tab:device uses the existing Addendum 16 FedAvg no-attack runs (seeds 480-482), so both devices are summarized the same way. No hypotheses, no verdicts. The R1.8/R3.5 replies and Section sec:cost will state the PMIC method and that no external meter was used (the draft text "inline USB power meter" is corrected). Crash rule as for the other studies: retry once; if it fails again the run is reported missing.

## 2026-12-15 23:1x IST — Raspberry Pi 5 measurements complete
Federation (scripts/run_pi_federation.sh, start 22:34): 6 of 6 runs succeeded on the first try (36-60 s each), 0 missing. Final macro-F1 and miss rate identical to the phone runs of Addendum 16 on the same seeds and within 0.006 / 0.001 of the simulator. Median epoch per client (median over runs): IoT-23 4.8 ms (per-run 9.1, 4.8, 4.8), MedBIoT 26.0 ms; max RSS 36.6 / 44.5 MB; per update on wlan0: up 4.1 / 5.3 KB, down 26.7 / 35.2 KB (framed messages 3.3 / 4.3 KB and 25.5 / 33.8 KB). Energy (pi_energy.py, after the runs): PMIC idle 1.29 / 1.30 W, busy 2.55 / 2.56 W, +1.26 W; median epoch in that loop 7.3 / 25.9 ms; 9.2 / 32.6 mJ per epoch (lower bound); tracemalloc heap median 145 / 191 KB (max 153 / 201 KB). Max temperature 53.2 C, throttled=0x0 throughout; governor ondemand, 2.4 GHz. The IoT-23 epoch in the energy loop (7.3 ms) is longer than in the federation (4.8 ms); not investigated, both reported. Paper: Table tab:device rows, Section sec:cost and sec:device text, abstract sentence, R1.8 and R3.5 replies filled; no external meter stated. Phone heap and energy not measured (shown as --).
