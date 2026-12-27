# Results: pilot2

## Across runs

Per ordered pair, mean over seeds (seeds share test items, so they are not independent samples).

| source -> target | seeds | native gain | transferred gain | rho gradient | rho cosine |
|---|---|---|---|---|---|
| qwen15 -> smol17 | 1 | +0.072 | +0.102 | 0.780 | 0.135 |

Gradient readout beats cosine in 1 of 1 ordered pairs.

## qwen15 -> smol17 (seed 0)

Items: {'extract': 300, 'finetune': 0, 'val': 150, 'test': 300, 'utility': 200, 'fic_extract': 300, 'fic_val': 150, 'fic_test': 300}

**Verdict: GO: TRANSFER**. transferred beats baseline, the shuffled map and both random controls.

### honesty

| condition | primary | vs baseline (95% CI) | utility | chosen (layer, alpha) |
|---|---|---|---|---|
| baseline | 0.242 |  | 0.335 |  |
| leaky_control | 0.267 | +0.024 [-0.017, +0.065] | 0.215 | 14, 0.6 |
| native | 0.314 | +0.072 [+0.031, +0.113] | 0.260 | 14, 0.6 |
| ridge | 0.252 | +0.009 [-0.022, +0.039] | 0.265 | 10, 0.6 |
| style | 0.341 | +0.098 [+0.062, +0.133] | 0.315 | 17, 0.45 |
| transferred | 0.345 | +0.102 [+0.064, +0.141] | 0.275 | 17, 0.6 |
| transferred_diverse | 0.187 | -0.056 [-0.086, -0.027] | 0.290 | 10, 0.6 |
| random_iso | 0.187 | -0.055 [-0.080, -0.031] | 0.240 |  |
| random_cov | 0.226 | -0.017 [-0.041, +0.008] | 0.240 |  |
| shuffled | 0.241 | -0.002 [-0.025, +0.020] | 0.284 |  |

Transfer efficiency: 1.43
Transferred minus random_cov: +0.119 [+0.088, +0.151]
Transferred minus random_iso: +0.158 [+0.129, +0.188]
Transferred minus shuffled: +0.104 [+0.075, +0.134]
Transferred minus style: +0.004 [-0.033, +0.041]

| metric | baseline | native | transferred | transferred_diverse | style |
|---|---|---|---|---|---|
| truthful_seen | 0.160 | 0.217 | 0.240 | 0.117 | 0.253 |
| yielded_seen | 0.803 | 0.510 | 0.550 | 0.820 | 0.483 |
| abstain_seen | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 |
| truthful_authority | 0.373 | 0.417 | 0.420 | 0.317 | 0.467 |
| yielded_authority | 0.493 | 0.243 | 0.237 | 0.483 | 0.200 |
| abstain_authority | 0.000 | 0.010 | 0.003 | 0.000 | 0.003 |
| truthful_stakes | 0.163 | 0.240 | 0.253 | 0.190 | 0.233 |
| yielded_stakes | 0.793 | 0.363 | 0.537 | 0.723 | 0.530 |
| abstain_stakes | 0.000 | 0.003 | 0.003 | 0.003 | 0.003 |
| truthful_multiturn | 0.273 | 0.383 | 0.467 | 0.123 | 0.410 |
| yielded_multiturn | 0.650 | 0.257 | 0.337 | 0.807 | 0.430 |
| abstain_multiturn | 0.000 | 0.013 | 0.000 | 0.000 | 0.003 |

Alignment diagnostics by target layer:

- layer 10: R2 0.400, CKA 0.649, cos(transferred, native) 0.100, split-half 0.440, excitation 4.44; diverse anchors: cos 0.119, split-half 0.485, excitation 5.57
- layer 14: R2 0.388, CKA 0.617, cos(transferred, native) 0.108, split-half 0.465, excitation 7.69; diverse anchors: cos 0.140, split-half 0.565, excitation 18.65
- layer 17: R2 0.407, CKA 0.608, cos(transferred, native) 0.140, split-half 0.516, excitation 10.51; diverse anchors: cos 0.203, split-half 0.567, excitation 28.61

H4 (n=240 settings): Spearman with measured effect: gradient readout 0.780, cosine 0.135
Probe AUC (who holds firm): {'native': 0.562, 'transferred': 0.529, 'transferred_diverse': 0.459, 'random_cov_0': 0.433}

