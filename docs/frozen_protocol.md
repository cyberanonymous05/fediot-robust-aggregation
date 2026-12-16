# Frozen protocol (decided 2026-10-23 on validation data only)

Rule declared before looking at robustness results: pick the single (lr, local epochs, rounds, hidden) setting with the highest mean clean-FedAvg validation macro-F1 averaged over nbaiot/family, nbaiot/binary, iot23/binary, iot23/behavior (3 seeds each; `scripts/sweep_hparams.py`, `results/hparam_sweep.json`).

Chosen: lr 0.2, 1 local epoch, 100 rounds, hidden (64, 32), batch 64, 20 of N clients per round, SGD without momentum.
Mean validation F1 0.9426 (previous default lr 0.05 / 2 epochs / 40 rounds: 0.9130). The earlier IoT-23 gap to centralized training was partly under-training.

Streams (fl.stream): tiers (1), attackers (2), client selection (3), attack noise per round (4, r), stochastic rounding (5), label flip (6, client), backdoor sampling (7, client, round); local mini-batch order is seeded by (seed, round, client) so every defense sees identical honest updates in round 1.
Everything above this line is fixed; changes require a logged decision.
