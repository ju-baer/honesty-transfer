# Literature check (searched 25 December 2026)

This was a targeted search, not a systematic review. Most entries were read only as search
excerpts. Read the papers yourself before citing them.

## Verdict
**"Can an honesty direction transfer between models?" is not a strong paper on its own.**
Cross-model steering is well populated. A narrower question still looks open:
**when does a map that fits representations well fail to carry a behaviour, and can that be
detected before steering?** I found no work doing exactly this, which is not proof none exists.

## Closest prior work
| Work | What it already does | Consequence for us |
|---|---|---|
| Huang et al., ACL 2025, arXiv 2501.02009 | linear-map transfer of steering vectors across LLMs; 11 concepts including honesty | H2 alone is not novel. Must compare with and cite |
| Cross-Architecture Steering Transfer, arXiv 2608.05164 | many model pairs and concepts; reports scale thresholds | small models may be a weak testbed. Another paper (2607.09156) quotes small win-rate margins over baseline: check |
| Oozeer et al., arXiv 2503.04429 | transfers backdoor-removal and refusal steering via learned maps | safety-behaviour transfer exists |
| Emb2Emb, arXiv 2503.21073 | steering-vector transfer across sizes using embedding geometry | baseline to consider |
| Linear Representation Transferability, arXiv 2506.00653 | affine maps, small to large | same |
| Model stitching, arXiv 2506.06609 | transfers probes and steering vectors via stitches | same |
| Atlas-Alignment, arXiv 2510.27413 | Procrustes steering transfer, somewhat below native | same |
| Plato's Key (Hazy Research blog, 25 Nov 2026) | rotation + scale transfers factual recall across 20 base-model pairs | inspiration; factual keys, not behaviour steering |
| arXiv 2611.33304 | Procrustes transfer of Jacobian-lens directions with causal tests | read carefully: closest on "geometry vs causality" |
| FishBack, arXiv 2605.17231; Picozzi, arXiv 2609.11063 | pullback Fisher geometry for steering | **using a behaviour-aware metric is not new** |
| arXiv 2606.05290 | cross-model safety steering in image generation with benign anchors | anchor-fitted safety transfer exists |

Cited by your proposal and **not verified by me**: arXiv 2610.28366 (relative representations),
2601.20834 (representation drift over conversations), 2609.38645 (training against probes).

## Problems found in the original plan
1. A square orthogonal R is impossible: Qwen2.5-1.5B and SmolLM2-1.7B have different hidden
   widths (1536 vs 2048). The code uses a semi-orthogonal map.
2. Fitting the map on honest/dishonest pairs leaks the answer: the map learns the honesty axis
   from target data. Kept only as `leaky_control`.
3. Fitting on neutral text has the opposite risk: the axis may be unidentified (THEORY.md).
4. "Unmapped source direction" is undefined when widths differ.
5. A random orthogonal map of a fixed vector is just a random direction. A covariance-matched
   random direction is a much harder and more useful control.
6. Separating "honest" from "deceptive" instruction prompts with a probe is trivial. The probe
   here predicts who gives in on prompts with **no** such instruction.

## What could make this a solid paper (none of it guaranteed)
- Identifiability: high alignment R2 with a wrong behaviour direction, on real models.
- Anchor coverage as the controlling factor (generic vs diverse anchors).
- A gradient readout that predicts transfer better than cosine, across many pairs.
- Negative controls and a fresh confirmatory test set.

A realistic first target is a strong interpretability or alignment workshop. A main-conference
submission would likely need more model pairs, several behaviours, and larger models than
$60 buys.
