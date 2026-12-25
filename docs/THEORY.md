# Theory

Notation: column vectors. h_t is the target's residual state at layer l, position t. S is a
behaviour score (here the log-probability margin of the truthful answer over the user's wrong
one). M maps source states x to target states y; a source direction v_s maps to M v_s.

## 1. What actually determines a steering effect
Steering adds alpha*v at every position. By Taylor expansion,

    S(h + alpha v) = S(h) + alpha <g, v> + O(alpha^2),     g = sum_t dS/dh_t.

Write a unit transferred direction as vhat = c v + s u, with v the native direction, u unit
and orthogonal to v, and c^2 + s^2 = 1. To first order the effect is

    alpha ( c <g, v> + s <g, u> ).

So cosine similarity c determines the effect only if <g, u> = 0. Two directions with the same
cosine to native can help, do nothing or hurt. This is elementary; the empirical question
(H4) is whether the readout <g, vhat> stays predictive at the step sizes that change behaviour.

## 2. Good fit does not identify the direction
Let x be centred, L(M) = E||M x - y||^2, w a unit source direction with E[(w'x)^2] = eps,
u a unit target direction, and M' = M + beta u w'. Then

    L(M') - L(M) = beta^2 eps + 2 beta E[(w'x) u'(Mx - y)],
    |L(M') - L(M)| <= beta^2 eps + 2 |beta| sqrt(eps L(M))        (Cauchy-Schwarz),

while the mapped direction changes by  M'v_s - Mv_s = beta (w'v_s) u,  which does not shrink
with eps. So if v_s has a component along a direction the anchors barely vary, maps with almost
equal fit can send v_s to very different places, with any value of <g, .>.
(At the least-squares optimum the cross term is zero and the loss change is beta^2 eps.)

For semi-orthogonal (Procrustes) maps this free perturbation is not allowed, but the same
weakness appears: the polar factor of the cross-covariance is ill-conditioned along directions
with small singular values.

**Diagnostics computed:** excitation = anchor variance along v_s relative to an average
direction; split-half cosine = agreement of maps fitted on disjoint anchors.

**Prediction to test (H3):** anchors that vary social and epistemic features raise excitation,
split-half agreement and functional transfer, at similar held-out R2.

The test suite demonstrates the extreme case on the synthetic model: R2 > 0.9 with a nearly
random transferred direction. That shows it *can* happen, not that it does in real LLMs.

## 3. Scope
First-order only; large alpha can break it. The gradient readout needs a behaviour score on
target prompts, so it is a diagnostic, not a label-free predictor. It does not need target
contrast directions.
