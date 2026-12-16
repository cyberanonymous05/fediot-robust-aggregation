# What can be proved about CVA (and what cannot)

Notation. Round t, global parameters θ. The server holds labelled rows D = ∪_c D_c (n_c rows of class c). Client i sends a
quantized update ũ_i (what the server receives); r is the server's own update trained on D. ℓ(θ; x, y) is the per-row
cross-entropy. For a candidate aggregate A define the paired loss change on a row, δ(A; x, y) = ℓ(θ + A; x, y) − ℓ(θ; x, y),
its mean Δ_c(A) over D_c, its standard error se_c(A), and the gate statistic J(A) = max_c Δ_c(A)/se_c(A).
CVA clips each ũ_i to ‖r‖, then peels clients greedily from the kept set S until J(A_S) ≤ z, where A_S is the
weighted mean of the clipped updates in S. The output is the anchored mean (W·A_S + a·r)/(W + a), or r if S is empty.
Abs mode and the CVA-S setting z = −0.5, anchor a = 2 (times the mean weight) are those evaluated.

## Proposition 1 (gate soundness, any attacker share)

Assume the peel cap does not bind (max_peel = 1; the evaluated setting is 0.5, see "Limits"). Whatever the clients send,
including non-finite values, the output is r or the anchored mean over a set S with J(A_S) ≤ z, i.e. A_S does not worsen any
class's mean loss on the server rows by more than z standard errors; for z < 0 every class improves on those rows.

Proof. The loop stops only when J(A_S) ≤ z, when |S| = 1, or when the cap is reached. If it stops with |S| = 1, the code
tests that single client and empties S if J > z, so the fallback is r. With the cap not binding, the remaining exit is
J(A_S) ≤ z. Non-finite updates are removed before the loop. ∎ (Verified by `tests/test_cva_theory.py` with a malicious
majority and garbage updates of several magnitudes.)

Consequence. The statement does not mention the number of malicious clients. A rule that never sees trusted data cannot
have this property: with more than half of the clients malicious, honest and malicious sets are exchangeable from the server's
point of view (the classical breakdown bound of one half). CVA escapes the bound by using the trusted rows, as FLTrust and
Zeno++ do; this observation is not new, and what CVA adds is a class-conditional test.

## Proposition 2 (floor)

If every client is peeled the output is r, the server-only update. Hence the worst case of the unanchored rule equals the
server-only rule, whose own accuracy is the C6 baseline (CVA-S adds 0.05-0.06 F1 over it on IoT-23 and MedBIoT in the clean
test runs of Addendum 10).

## Proposition 3 (what the gate cannot see)

(a) Classes with no server rows are unconstrained: Δ_c is not computed, so a poison that only damages such a class passes.
(b) A poison orthogonal (to first order) to the span of the per-class loss gradients of the server rows changes every Δ_c by
O(‖A‖²) and passes the gate. The attack `evade_gate` implements this projection and is run in Addendum 10. Its test-split
miss (seeds 430-439) is: IoT-23 CVA 0.137, no-gate ablation 0.393, FLTrust 0.186; MedBIoT CVA 0.274, no-gate 0.276, FLTrust 0.207;
TON_IoT CVA 0.132, no-gate 0.132, FLTrust 0.163. So the gate does visible work on IoT-23 only; on MedBIoT and TON_IoT the
robustness of CVA-S comes from the norm clipping and the anchor, not from the gate (the same reading as the failed C5).
(c) The statement in Proposition 1 is in-sample. The attacker in our threat model is omniscient and can see D, so it can
overfit D, and no generalization bound over unseen rows follows. If the attacker did not see D and A_S were independent of D,
then conditional on A_S the Δ_c(A_S) is a mean of n_c independent terms and a standard one-sided bound applies; this
independence fails for a rule-in-the-loop attacker and the empirical results (not the proposition) are the evidence.

## Proposition 4 (anchoring is not covered)

The output blends A_S with r. Because the loss of an MLP is not convex in θ, J(output) ≤ z does not follow from J(A_S) ≤ z and
from r being a good direction. Only a first-order argument holds: the change in the loss on a class is Δ_c(output) ≈
(W Δ_c(A_S) + a Δ_c(r))/(W + a) for small steps, and Δ_c(r) < 0 on D by construction (r is trained on D), so the first-order
change is not worse than that of A_S. A non-asymptotic statement is not proved here.

## Limits and honest reading

1. Evaluated runs use max_peel = 0.5, so with a malicious majority the cap can bind and Proposition 1 does not apply to those
   runs. Their good numbers (Addendum 10, C4) are empirical. Whether the cap binds was not logged in those runs.
2. The gate uses loss on D, which includes the rows the server's own update r was trained on, so Δ_c(r) is optimistic;
   the gate is an in-sample test of a trusted aggregate against trusted rows.
3. Nothing here bounds the miss rate on test traffic; Propositions 1-2 bound the in-sample loss change and the fallback.
4. These statements are a small formal frame for an empirical method, not a convergence theorem. No claim of a regret or
   convergence rate is made.

## Related, to be cited carefully

Zeno / Zeno++ (validation-score based filtering with a server-side set), FLTrust (root-update trust), and breakdown-point
results for robust aggregation. The literature memo (`docs/literature_novelty_memo.md`) must be checked against them before
the paper says "first".
