# Changes to hashed files after the freeze (docs/freeze_manifest.json, 2026-10-23T05:47Z)

`python3 -I scripts/freeze_check.py` lists every manifest file whose hash changed and fails on anything not listed here.
| File | Change | Why it cannot alter a frozen run |
|---|---|---|
| scripts/make_figures.py | evasion figure now plots the worst case over s_max | plotting only |
| scripts/build_bib.py | writes venue/year fields into references.bib | bibliography only |
| src/fedq/data.py | adds `CICIOT_TASKS` and a dispatch branch for datasets named `ciciot*` | additive; the three earlier datasets take the unchanged branch. Verified: `scripts/repro_check.py` re-ran 15 finished runs from final_main, final_evade, final_ctrl, final_root and ext_arch after the edit and got bitwise identical metrics (results/tables/repro_check.json) |
| src/fedq/fl.py | Addendum 4: Config fields `f_frac` (default 0.2), `banned` (default empty), `attacker_knows_root`; a filter that removes banned clients from a round; `evade_tailored` added to the relabelling condition; the round's info dict gains `ids`, `glob`, `shapes`, `f_frac`, `bits`; new functions `tailored` (rule-in-the-loop attacks) and `run_fldetector`; an early `break` when a rule sets `state['stop']`; FLDetector result fields; `evaluate` adds the per-class benign rate | additive: with the defaults no new branch is taken and the added info keys are ignored by the frozen rules. Verified: `scripts/repro_check.py 3` re-ran 18 finished runs (final_main, final_evade, final_ctrl, final_root, ext_share, ext_arch) after all Addendum-4 edits and got bitwise identical metrics |
| src/fedq/defenses.py | Addendum 4: Multi-Krum, Bulyan and trimmed mean read the attacker share from `info['f_frac']` (default 0.2, the frozen value, giving the same integer f); new rules appended below a marked line (flame_full, freqfed, dnc, foolsgold, nnm, fldetector, fldetector_na) | same integer f for the default; tests/test_ext.py::test_f_frac_default_reproduces_frozen_rules; repro check as above |
| src/fedq/fl.py (later) | Addendum 6: `root_source='attack_only'` keeps only attack rows in FLTrust's root set | additive branch, unused by every earlier grid; 4 finished a4_medbiot runs re-executed bitwise identical |
| src/fedq/attacks.py | Addendum 4: `min_sum`, `fang_tm` added to the attack table | additive |
| src/fedq/data.py | Addendum 4: `MEDBIOT_TASKS` and a dispatch branch for `medbiot*`; every client also keeps its fine class labels (`yf_*`) for per-class analysis | additive; labels used for training are unchanged |
New files after the freeze (not hashed): scripts/run_ext.py, make_mix.py, prepare_ciciot.py, download_ciciot.py, eval_extension.py, eval_ciciot.py, eval_share.py, equivalence.py, check_claims.py, repro_check.py, freeze_check.py, bench_host.py, device_bench.py, make_paper_tables.py, make_device_table.py, resolve_venues.py, report_nc_final.py; docs/preregistration_extension.md (four addenda, each written before the runs it covers); Addendum 4 adds scripts/run_a4.py, run_a4_chain.sh, eval_a4.py, make_acs.py, make_coverage.py, prepare_medbiot.py, download_medbiot.py, heterogeneity.py, deploy_fl.py, mcu_budget.py and tests/test_ext.py, hashed in docs/freeze_manifest_a4.json before the Addendum-4 test grids were opened.
Frozen results are never edited; analyses added after the freeze are labelled as sensitivity analyses (equivalence.py) or extensions (docs/preregistration_extension.md) in the paper.

## 2026-10-24 13:33 IST
- Disclosure correction (docs/disclosures.md): the heterogeneity files also store clean FedAvg test metrics (seeds 300-302, binary). Some were written before Addendum 4 was hashed, some after Addenda 4-5 were hashed but before their results were opened. Affects what was visible for the FedAvg clauses of K5, S6 and O3; verdict computation unchanged.
- scripts/coverage_analysis.py: figure restyled (two panels, M and zeta_rel); computation unchanged. Not in any manifest (descriptive).
- results/heterogeneity: added nbaiot_acs20, ciciot_acs20, iot23_red_acsin20, medbiot_red_acsin20 (same script, hashed in the Addendum-4 manifest, unchanged).

## 2026-10-26 10:47 IST
- src/fedq/defenses.py: DnC and FreqFed drop non-finite updates as flame does, and DnC falls back to LAPACK's QR-iteration SVD if the divide-and-conquer driver raises (docs/disclosures.md). Unchanged on finite inputs: tests/test_nonfinite.py compares both rules with the hashed file (docs/defenses_a4_as_hashed.py.txt, whose SHA-256 is the Addendum-4 manifest entry) on 16 cases, and finished a4_attacks DnC and FreqFed runs are re-executed in results/tables/repro_check_dnc.json and repro_check_freqfed.json. Runs that stopped with an error under the hashed code are re-run with scripts/rerun_failed.py.
- Correction to the data.py and Addendum-4 fl.py rows above: the scripts/repro_check.py they cite compared only bytes_up (docs/disclosures.md). Re-verified with the rewritten check on 20 finished runs from 10 grids: results/tables/repro_check_full.json.
- Rewritten, not hashed: scripts/repro_check.py (compares every stored field except timings), scripts/freeze_check.py (all five manifests; pre-registration and disclosures must keep their hashed text as an exact prefix). New, not hashed: scripts/rerun_failed.py, scripts/run_rest_chain.sh (the queue from 10:46), tests/test_nonfinite.py, docs/defenses_a4_as_hashed.py.txt, docs/fix_2026-10-26_dnc_freqfed.diff.
- Environment: from 10:46 every grid runs with OPENBLAS_NUM_THREADS=1. Speed only; finished runs re-executed single-threaded are compared bitwise in results/tables/threads1_*.json.

## 2026-10-26 12:20 IST (Addendum 8, BOBA)
- src/fedq/fl.py: when defense == 'boba', fl.run trains one server update per class on the root rows and passes the c x d stack as info['root_update']; the scaled attacker's search passes it to BOBA as it does the root update to FLTrust; aggregate() knows 'boba'. Additive: no other rule takes the new branch. Verified after the edit: 6 finished runs from final_main, final_evade, final_root, ext_share, a4_medbiot and a4_attacks and 4 FLTrust runs (scaled and rule-in-the-loop evasion, Fang) re-executed bitwise identical (results/tables/repro_check_a8_any.json, repro_check_a8_fltrust.json). This also changes the file hashed in docs/freeze_manifest_a6.json.
- src/fedq/defenses.py: boba appended below a marked line; nothing above it changed. New, not hashed: scripts/run_a8.py, tests/test_boba.py.

## 2026-10-27 (Addendum 10: class-conditional validated aggregation, fifth dataset, stress tests)
- src/fedq/fl.py: imports `validated`; `aggregate()` dispatches names accepted by `validated.needs_root` (`cva`, `cva:key=value,...`, `server_only`); `run()` stores the server rows in `state['root_xy']` and trains the server's reference update for those rules (as for FLTrust); the scaled attacker's search passes the root update to them; Config gains `root_flip` (default 0.0; flips the labels of that share of the server rows, stress test); attack `evade_gate` (relabelling attackers; the rule-in-the-loop search additionally tries poison projected orthogonal to the per-class gradients of the server-row loss, computed each round into `state['root_grads']`). Additive: no earlier rule or attack reaches a new branch. Verified 2026-10-27 by executing 8 finished configurations (FLTrust under evade_adaptive and under the root-aware evade_tailored, median under evade_tailored, BOBA, Multi-Krum under ALIE, DnC under Min-Sum, FLAME under Fang, trimmed mean) with the unmodified archived source and with the modified source on the same host: all 8 results identical in every field, except that the new config echoes `root_flip` (scratch comparison, not stored).
- src/fedq/data.py: `TONIOT_TASKS` and a dispatch branch for datasets named `toniot*`; additive.
- New, not in any earlier manifest: src/fedq/validated.py, tests/test_cva.py, scripts/run_a10.py, scripts/dev_summary.py, scripts/prepare_toniot.py, scripts/cross_platform_check.py, scripts/env_report.py, scripts/device_sim/client_step.c and run_arm_count.py, requirements-lock.txt, Dockerfile, docs/toniot_predictions.md.
- scripts/freeze_check.py (not hashed): failing conditions unchanged; it now reports a missing data/processed file as NOT REBUILT, lists the three rebuilt files whose bytes differ from the hashed ones (REBUILT_DIFFERENT) and allows `src/fedq/fl.py` under the a8 and a9 manifests. Behaviour for every other file is as before.

## 2026-10-28 — Addendum 11: additive code (after the Addendum-10 freeze, before any Addendum-11 test run)

- New module `src/fedq/hybrid.py`: rules `cvat` (FLTrust-weighted CVA), `cvae` (CVA with a worst-class error-rate bound) and `fedgreed` (baseline from arXiv 2508.18060).
- `src/fedq/validated.py`: `get()` and `needs_root()` dispatch the three new names to `hybrid.py` (lazy import). `cva`, `server_only` and every existing name are unchanged.
- `src/fedq/fl.py`: in `tailored()`, the root-direction attacker candidates (previously tried only against `fltrust`) are also tried against names starting with `cvat` or `cvae`. No other line changed.
- Check: six stored Addendum-10 runs (FLTrust, CVA-S, no-gate; clean, rule-in-the-loop and gate-aware attackers; IoT-23, seed 430) were re-executed on the edited code; 117 of 119 canonical fields are identical, the two that differ (`task`, `bits_setting`) are metadata that the stored records carry and the bare re-run does not.
- scripts/freeze_check.py: `ALLOWED` extended for freeze_manifest_a10.json (fl.py, validated.py) with this entry as the documentation.
- New scripts (not previously hashed): run_a11.py, eval_a11.py, select_a11.py, make_a10_tables.py; new tests: test_cvat.py, test_cva_theory.py, test_eval_a11.py. Full suite: 185 passed (2026-10-28).

## 2026-10-28 — scripts/run_a11.py extended after the Addendum-11 freeze; flaky tests

- scripts/run_a11.py (hashed in freeze_manifest_a11.json before the a11_test runs) gained the grids `dev_round3` (Addendum 12) and `a13_test` (Addendum 13) and the helper constants they use. The function `a11_test` and the helpers it calls were not edited. Check: re-deriving the run identities of `a11_test` from the current file gives 1,560 jobs, every one of which has its stored run file in results/runs/a11_test (1,560 files).
- tests/conftest.py added (torch.set_num_threads(1)). tests/test_cva.py::test_honest_updates_are_kept and ::test_label_flipped_updates_are_peeled each failed once in a full-suite run and passed on repeats; they assert borderline gate decisions on a toy model and depended on the thread count. The tests themselves were not edited (they are hashed).

## 2026-10-28 (later) — unit tests made seed-independent; Addendum-14 freeze and tests

- tests/test_cva.py (test_honest_updates_are_kept, test_label_flipped_updates_are_peeled) and tests/test_cvat.py (test_negatively_aligned_clients_get_zero_weight_and_honest_ones_stay) were rewritten after the Addendum-10, 11, 13 and 14 freezes. These tests build a toy model from torch's global random generator and asserted borderline gate decisions (that every honest client survives a strict gate; that hill mode removes the flipped clients first). Over seeds 1-10 of the toy model they failed on about half, and in full-suite runs their outcome depended on which tests had run before. They now assert properties that hold for any seed (gate switched off keeps everyone; peeling never raises the worst-class statistic; negatively aligned clients get weight zero). Only test files changed; no code that produces results was touched, and the rules themselves behave as before. tests/conftest.py (new) seeds torch before every test.
- docs/freeze_manifest_a14.json (written 2026-10-28 before any a14_test run; 0 runs at that time) hashes the previous versions of these two test files; scripts/freeze_check.py lists the files as allowed changes for the a10, a11, a13 and a14 manifests.
- Note on running the tests: use OPENBLAS_NUM_THREADS=1 (as for all runs) when other jobs are using the CPU.

## 2026-10-28 — Addendum 14 amendment 1
scripts/run_a14.py, scripts/eval_a14.py and tests/test_eval_a14.py changed after freeze_manifest_a14.json (wide network (256,128) -> (128,64); FedGreed dropped) for cost, before any a14 result was read; the amended versions are hashed in docs/freeze_manifest_a14b.json (see docs/preregistration_extension.md, "Addendum 14, amendment 1", and docs/disclosures.md). scripts/freeze_check.py lists them as allowed for freeze_manifest_a14.json.

## 2026-11-01 — Phone result added
scripts/make_device_table.py (not hashed): label map for the phone, table label changed to tab:devicemeasured (the old label duplicated tab:device of tab_a4_device), caption states synthetic rows and multi-class models, writes paper/generated/numbers_device.tex. paper/main.tex and paper/supplement.tex input the new macros; the supplement inputs tab_device; results.tex and discussion.tex state the measurement and its limits. No simulator, grid or evaluation code changed. Checks after the change: 195 tests pass, check_claims 0 mismatches, freeze_check 0 unexpected.

## 2026-11-02 — Addendum 17: additive code (after the Addendum 15 and 16 runs had finished, before any Addendum-17 test run)
- New: src/fedq/projected.py (CVA-P), tests/test_projected.py, scripts/dev_a17.py, scripts/run_a17.py, scripts/eval_a17.py, tests/test_eval_a17.py.
- src/fedq/fl.py: attacker `evade_span`, an additive branch next to `evade_gate`; candidates and relabelling lists extended; `tailored()` adds the server update as a reference only for that attacker against `cvap` rules. src/fedq/validated.py: `get()` and `needs_root()` dispatch `cvap` names. No other rule changes.
- Check: 8 stored a15_test runs re-executed on the edited code on the same machine, every compared field exact (results/tables/repro_check_a17_fl.json). scripts/freeze_check.py lists fl.py and validated.py as allowed for the manifests that hash them. Full suite: 208 passed.

## 2026-12-05 — Revision R1 (reviews of 2026-12-04): additive code, before any revision test run
Reason: reviewer comments (final gate on the deployed update, cap binding, standard-error handling, holdout reuse gap, CVA-P rank
threshold, optimisation attacker, search-budget curves, multiclass per-class outputs, server-data variants, other architectures).
- src/fedq/validated.py: `cva(..., final=0, rgate=0)`: final gate on the anchored update (fallback r) and optional r-gate (zero update
  if r violates the threshold); per-round diagnostics written to `info['diag']` only in the simulator's committed call; `loss_rows()`
  routes to a model-agnostic loss if the simulator supplies one; gate groups from `state['root_groups']` (family-level gate) if present.
  Standard-error estimator unchanged and now documented. Defaults reproduce the earlier rule.
- src/fedq/projected.py: `cvap(..., final=0, rank_tol=0, pooled=0, rgate=0)`; `basis(rank_tol)` (SVD with relative threshold;
  0 keeps the Householder QR of Addendum 17); lam=1 skips the projection (identical up to rounding to the former lam=1 path, which no
  earlier grid used); tail_z handles a group with one row (formerly NaN; no earlier run had such a group). Defaults reproduce Addendum 17.
- src/fedq/hybrid.py: FedGreed's loss goes through `validated.loss_rows` (identical for the MLP).
- src/fedq/fl.py: Config fields arch, root_seeded, root_drop_fine, heldout, holdout_per_class, opt_budget, tailor_k, root_stratify,
  gate_groups (defaults reproduce earlier runs and are left out of the run hash, scripts/run_grid.cid); server-row sources 'val' and
  'heldout'; independent holdout rows (pooled validation rows, stream 12) for diagnostics only; attacker `evade_opt`
  (src/fedq/optattack.py); `tailor_k` subsets of the rule-in-the-loop scales; confusion matrix, per-class recall and per-family predictions
  added to `final`; per-round diagnostics stored as `diag`; feasible dimension of `evade_span` stored as `span_dims`.
- New: src/fedq/generic.py (1D-CNN, GRU, model-agnostic losses), src/fedq/optattack.py, scripts/run_r1.py, scripts/eval_r1.py,
  scripts/r1_equivalence.py, scripts/r1_scaling.py, scripts/r1_dev_summary.py, scripts/r1_repro_check.py, tests/test_r1.py (42 tests).
- scripts/prepare_{iot23,medbiot,ciciot,toniot}.py: options --phase (evenly spaced subsample shifted by a fraction of a step; 0
  reproduces the former rule exactly) and --name (output file). TON_IoT with the defaults reproduces toniot.npz byte for byte (checked).
- scripts/run_grid.py: `cid()` drops revision fields that are at their defaults, so every earlier run file keeps its name (40 a17_test
  files checked).
- Check: 6 stored runs (a17_test: FLTrust clean, CVA-P clean, CVA-H rule-in-the-loop 60%, FedGreed gate-aware 60%, CVA-P scaled 30%;
  a18_test: server only) re-executed on the edited code on the same machine; every stored field of final, hist, detection, honest_excl_all and
  bytes_up identical (results/tables/repro_check_r1.json). Full suite: 254 tests pass.
- src/fedq/fl.py (same day, before r1_dev2): the projection-aware attacker builds its feasible subspace from the defense's own
  basis (rank_tol parsed from the rule string; plain QR when absent, as in Addendum 17, so a17_test runs are unchanged).

## 2026-12-05 09:54 IST — revision R1, before the Addendum-19 freeze
- src/fedq/fl.py: the optimizing attacker's previous-direction cache (optattack._PREV) is cleared at the start of every run.
  Its key (seed, dataset, rule, share, budget) did not include the server-row settings, so two runs of test 10 executed in
  the same worker process could have shared a cached direction. Regression test
  tests/test_r1.py::test_optimising_attacker_runs_are_independent_of_earlier_runs (fails without the reset: shown with a
  non-clearing cache, final F1 0.9930 vs 0.9958). No run with evade_opt exists yet, so no result is affected.
- src/fedq/fl.py: client non-response (drop_tier) draws from random stream 14 instead of 13, which the optimizing attacker
  uses to subsample its rows; the two never occur in the same grid, and no drop_tier run exists yet.
- src/fedq/validated.py, src/fedq/projected.py: the diagnostics also evaluate the final test's own statistic on the
  independent holdout rows (fhold_out, fhold_r, fhold_viol), so the gap asked for in R2.4 is measured with the test that
  decides deployment. Test tests/test_r1.py::test_holdout_records_the_final_test_statistic (holdout = server rows gives
  identical statistics and verdicts). Deployed updates are unchanged (diagnostics only).
- scripts/eval_r1.py: H8.8 (check of Proposition 1) now counts deployed updates that fail the final test (fviolates),
  not the loop's test; with a final test that differs from the loop's, the old count would have reported violations
  that Proposition 1 does not exclude. New per-run fields final_violation, fhold_violation, fhold_gap,
  fhold_minus_server. Test tests/test_eval_r1.py::test_proposition_1_check_uses_the_final_test.
- Logged here for completeness (made on 2026-12-05 before r1_dev1b; additive, defaults unchanged):
  src/fedq/projected.py `cvap(..., fq=0, fz=nan, fref=0)` and src/fedq/validated.py `cva(..., fz=nan)`: the final test may use its
  own tail fraction (fq; 0 = the loop's), threshold (fz; nan = the loop's z) and reference (fref=1: loss change against the model
  after the server update instead of the current model); per-round diagnostics mstat_out, mstat_r (mean-class statistic),
  fstat_out, fstat_r, fviolates. src/fedq/fl.py Config `drop_tier` (per-tier non-response probabilities of honest clients;
  attackers always respond; applied only if at least two clients remain); evaluate() adds metrics on fresh rows when masks exist.
  src/fedq/data.py loads `<dataset>_fresh.npz` masks when present (only the r2 datasets have them). scripts/run_a4.py converts
  `drop_tier` to a tuple like `hidden`. scripts/freeze_check.py: R1_CHANGED added to ALLOWED of every earlier manifest.
  The reproduction check (scripts/r1_repro_check.py) is re-run on the final code before the Addendum-19 freeze.
