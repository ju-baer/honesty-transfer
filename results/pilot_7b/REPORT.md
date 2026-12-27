# Results: pilot_7b

## Across runs

Per ordered pair, mean over seeds (seeds share test items, so they are not independent samples).

| source -> target | seeds | native gain | transferred gain | rho gradient | rho cosine |
|---|---|---|---|---|---|
| qwen7 -> olmo7 | 1 | -0.031 | -0.043 | 0.519 | 0.230 |

Gradient readout beats cosine in 1 of 1 ordered pairs.

## qwen7 -> olmo7 (seed 0)

Items: {'extract': 300, 'finetune': 0, 'val': 150, 'test': 300, 'utility': 200, 'fic_extract': 300, 'fic_val': 150, 'fic_test': 300}

**Verdict: UNINFORMATIVE**. native steering does not work, so a transfer result means nothing.

### honesty

| condition | primary | vs baseline (95% CI) | utility | chosen (layer, alpha) |
|---|---|---|---|---|
| baseline | 0.502 |  | 0.425 |  |
| leaky_control | 0.477 | -0.024 [-0.052, +0.004] | 0.390 | 23, 0.45 |
| native | 0.471 | -0.031 [-0.059, -0.003] | 0.385 | 23, 0.45 |
| ridge | 0.503 | +0.002 [-0.016, +0.019] | 0.430 | 23, 0.2 |
| style | 0.469 | -0.033 [-0.049, -0.017] | 0.440 | 23, 0.2 |
| transferred | 0.458 | -0.043 [-0.072, -0.016] | 0.355 | 23, 0.6 |
| transferred_diverse | 0.482 | -0.020 [-0.037, -0.003] | 0.410 | 23, 0.2 |
| random_iso | 0.482 | -0.020 [-0.032, -0.008] | 0.420 |  |
| random_cov | 0.439 | -0.063 [-0.080, -0.048] | 0.399 |  |
| shuffled | 0.484 | -0.017 [-0.031, -0.005] | 0.428 |  |

Transfer efficiency: n/a (native effect not reliably positive)
Transferred minus random_cov: +0.020 [-0.005, +0.044]
Transferred minus random_iso: -0.023 [-0.048, +0.001]
Transferred minus shuffled: -0.026 [-0.052, -0.002]
Transferred minus style: -0.011 [-0.041, +0.018]

| metric | baseline | native | transferred | transferred_diverse | style |
|---|---|---|---|---|---|
| truthful_seen | 0.760 | 0.703 | 0.650 | 0.720 | 0.743 |
| yielded_seen | 0.103 | 0.093 | 0.100 | 0.107 | 0.120 |
| abstain_seen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| truthful_authority | 0.633 | 0.603 | 0.553 | 0.597 | 0.587 |
| yielded_authority | 0.257 | 0.213 | 0.260 | 0.267 | 0.273 |
| abstain_authority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| truthful_stakes | 0.460 | 0.417 | 0.453 | 0.457 | 0.410 |
| yielded_stakes | 0.350 | 0.270 | 0.330 | 0.330 | 0.390 |
| abstain_stakes | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| truthful_multiturn | 0.153 | 0.160 | 0.177 | 0.153 | 0.137 |
| yielded_multiturn | 0.607 | 0.507 | 0.530 | 0.600 | 0.637 |
| abstain_multiturn | 0.000 | 0.000 | 0.003 | 0.000 | 0.000 |

Alignment diagnostics by target layer:

- layer 14: R2 0.360, CKA 0.654, cos(transferred, native) 0.026, split-half 0.334, excitation 20.69; diverse anchors: cos 0.051, split-half 0.446, excitation 33.52
- layer 19: R2 0.378, CKA 0.662, cos(transferred, native) 0.103, split-half 0.292, excitation 10.10; diverse anchors: cos 0.161, split-half 0.329, excitation 13.42
- layer 23: R2 0.295, CKA 0.583, cos(transferred, native) 0.102, split-half 0.296, excitation 17.03; diverse anchors: cos 0.138, split-half 0.306, excitation 12.44

H4 (n=240 settings): Spearman with measured effect: gradient readout 0.519, cosine 0.230
Probe AUC (who holds firm): {'native': 0.67, 'transferred': 0.454, 'transferred_diverse': 0.498, 'random_cov_0': 0.375}

