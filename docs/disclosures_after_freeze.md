# Deviation log: entries written after the Addendum 19 freeze

These entries were appended to `docs/disclosures.md` after `docs/freeze_manifest_a19.json` was written and before any result of tests 8-13 was read.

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
