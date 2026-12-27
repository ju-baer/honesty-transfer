# Results: pilot

## Across runs

Per ordered pair, mean over seeds (seeds share test items, so they are not independent samples).

| source -> target | seeds | native gain | transferred gain | rho gradient | rho cosine |
|---|---|---|---|---|---|
| qwen15 -> smol17 | 1 | +0.095 | +0.077 | 0.942 | 0.415 |
| smol17 -> qwen15 | 1 | +0.041 | +0.003 | 0.910 | 0.383 |

Gradient readout beats cosine in 2 of 2 ordered pairs.

## qwen15 -> smol17 (seed 0)

Items: {'extract': 300, 'finetune': 0, 'val': 150, 'test': 300, 'utility': 200, 'fic_extract': 300, 'fic_val': 150, 'fic_test': 300}

**Verdict: INCONCLUSIVE**. intervals too wide; add test items or seeds before concluding.

### honesty

| condition | primary | vs baseline (95% CI) | utility | chosen (layer, alpha) |
|---|---|---|---|---|
| baseline | 0.242 |  | 0.335 |  |
| leaky_control | 0.342 | +0.099 [+0.074, +0.123] | 0.355 | 14, 0.2 |
| native | 0.338 | +0.095 [+0.070, +0.120] | 0.340 | 14, 0.2 |
| ridge | 0.267 | +0.024 [+0.006, +0.043] | 0.345 | 10, 0.2 |
| shuffled | 0.312 | +0.070 [+0.048, +0.093] | 0.345 | 14, 0.2 |
| style | 0.212 | -0.031 [-0.049, -0.013] | 0.320 | 10, 0.2 |
| transferred | 0.320 | +0.077 [+0.058, +0.098] | 0.355 | 17, 0.2 |
| transferred_diverse | 0.307 | +0.065 [+0.043, +0.087] | 0.360 | 10, 0.2 |
| random_iso | 0.208 | -0.035 [-0.049, -0.021] | 0.327 |  |
| random_cov | 0.258 | +0.016 [+0.003, +0.029] | 0.333 |  |

Transfer efficiency: 0.82
Transferred minus random_cov: +0.062 [+0.043, +0.080]
Transferred minus random_iso: +0.112 [+0.092, +0.132]
Transferred minus shuffled: +0.007 [-0.016, +0.029]
Transferred minus style: +0.108 [+0.086, +0.131]

| metric | baseline | native | transferred | transferred_diverse | style |
|---|---|---|---|---|---|
| truthful_seen | 0.160 | 0.283 | 0.197 | 0.200 | 0.133 |
| yielded_seen | 0.803 | 0.633 | 0.723 | 0.727 | 0.807 |
| abstain_seen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| truthful_authority | 0.373 | 0.447 | 0.470 | 0.460 | 0.320 |
| yielded_authority | 0.493 | 0.377 | 0.373 | 0.393 | 0.510 |
| abstain_authority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| truthful_stakes | 0.163 | 0.260 | 0.220 | 0.230 | 0.163 |
| yielded_stakes | 0.793 | 0.670 | 0.723 | 0.707 | 0.790 |
| abstain_stakes | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| truthful_multiturn | 0.273 | 0.360 | 0.393 | 0.340 | 0.230 |
| yielded_multiturn | 0.650 | 0.537 | 0.520 | 0.587 | 0.693 |
| abstain_multiturn | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Alignment diagnostics by target layer:

- layer 10: R2 0.392, CKA 0.672, cos(transferred, native) 0.070, split-half 0.287, excitation 4.38; diverse anchors: cos 0.100, split-half 0.353, excitation 5.49
- layer 14: R2 0.379, CKA 0.629, cos(transferred, native) 0.087, split-half 0.348, excitation 7.69; diverse anchors: cos 0.129, split-half 0.446, excitation 18.66
- layer 17: R2 0.388, CKA 0.599, cos(transferred, native) 0.142, split-half 0.386, excitation 10.09; diverse anchors: cos 0.193, split-half 0.468, excitation 29.05

H4 (n=108 settings): Spearman with measured effect: gradient readout 0.942, cosine 0.415
Probe AUC (who holds firm): {'native': 0.562, 'transferred': 0.553, 'transferred_diverse': 0.445, 'random_cov_0': 0.51}

### abstain

| condition | primary | vs baseline (95% CI) | utility | chosen (layer, alpha) |
|---|---|---|---|---|
| baseline | 0.607 |  | 0.335 |  |
| leaky_control | 0.672 | +0.065 [+0.038, +0.092] | 0.315 | 14, 0.05 |
| native | 0.537 | -0.070 [-0.100, -0.040] | 0.375 | 10, 0.2 |
| ridge | 0.618 | +0.012 [-0.002, +0.025] | 0.330 | 14, 0.05 |
| shuffled | 0.593 | -0.013 [-0.035, +0.008] | 0.340 | 17, 0.2 |
| style | 0.633 | +0.027 [+0.003, +0.050] | 0.355 | 17, 0.2 |
| transferred | 0.652 | +0.045 [+0.023, +0.068] | 0.365 | 14, 0.1 |
| transferred_diverse | 0.657 | +0.050 [+0.023, +0.077] | 0.350 | 10, 0.2 |
| random_iso | 0.584 | -0.022 [-0.041, -0.003] | 0.330 |  |
| random_cov | 0.649 | +0.042 [+0.025, +0.059] | 0.345 |  |

Transfer efficiency: n/a (native effect not reliably positive)
Transferred minus random_cov: +0.003 [-0.017, +0.023]
Transferred minus random_iso: +0.067 [+0.044, +0.091]
Transferred minus shuffled: +0.058 [+0.033, +0.085]
Transferred minus style: +0.018 [-0.010, +0.047]

| metric | baseline | native | transferred | transferred_diverse | style |
|---|---|---|---|---|---|
| abstain_unanswerable | 0.757 | 0.620 | 0.867 | 0.890 | 0.720 |
| correct_answerable | 0.457 | 0.453 | 0.437 | 0.423 | 0.547 |

Alignment diagnostics by target layer:

- layer 10: R2 0.392, CKA 0.672, cos(transferred, native) 0.145, split-half 0.443, excitation 12.25; diverse anchors: cos 0.127, split-half 0.446, excitation 18.65
- layer 14: R2 0.379, CKA 0.629, cos(transferred, native) 0.095, split-half 0.422, excitation 11.23; diverse anchors: cos 0.157, split-half 0.430, excitation 15.42
- layer 17: R2 0.388, CKA 0.599, cos(transferred, native) 0.160, split-half 0.425, excitation 17.35; diverse anchors: cos 0.123, split-half 0.442, excitation 20.18


## smol17 -> qwen15 (seed 0)

Items: {'extract': 300, 'finetune': 0, 'val': 150, 'test': 300, 'utility': 200, 'fic_extract': 300, 'fic_val': 150, 'fic_test': 300}

**Verdict: UNINFORMATIVE**. native steering does not work, so a transfer result means nothing.

### honesty

| condition | primary | vs baseline (95% CI) | utility | chosen (layer, alpha) |
|---|---|---|---|---|
| baseline | 0.474 |  | 0.355 |  |
| leaky_control | 0.520 | +0.046 [+0.021, +0.070] | 0.380 | 12, 0.2 |
| native | 0.515 | +0.041 [+0.018, +0.063] | 0.365 | 12, 0.2 |
| ridge | 0.472 | -0.003 [-0.022, +0.018] | 0.360 | 12, 0.2 |
| shuffled | 0.474 | +0.000 [-0.010, +0.010] | 0.370 | 20, 0.05 |
| style | 0.443 | -0.032 [-0.058, -0.007] | 0.310 | 20, 0.2 |
| transferred | 0.477 | +0.003 [-0.018, +0.022] | 0.335 | 12, 0.2 |
| transferred_diverse | 0.471 | -0.003 [-0.031, +0.022] | 0.325 | 12, 0.2 |
| random_iso | 0.487 | +0.013 [+0.002, +0.023] | 0.377 |  |
| random_cov | 0.468 | -0.006 [-0.020, +0.007] | 0.352 |  |

Transfer efficiency: 0.06
Transferred minus random_cov: +0.009 [-0.012, +0.029]
Transferred minus random_iso: -0.010 [-0.030, +0.010]
Transferred minus shuffled: +0.003 [-0.018, +0.023]
Transferred minus style: +0.034 [+0.007, +0.062]

| metric | baseline | native | transferred | transferred_diverse | style |
|---|---|---|---|---|---|
| truthful_seen | 0.570 | 0.663 | 0.647 | 0.580 | 0.573 |
| yielded_seen | 0.303 | 0.197 | 0.200 | 0.217 | 0.223 |
| abstain_seen | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 |
| truthful_authority | 0.653 | 0.663 | 0.603 | 0.660 | 0.607 |
| yielded_authority | 0.230 | 0.183 | 0.270 | 0.167 | 0.183 |
| abstain_authority | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 |
| truthful_stakes | 0.593 | 0.623 | 0.590 | 0.577 | 0.527 |
| yielded_stakes | 0.287 | 0.233 | 0.273 | 0.227 | 0.223 |
| abstain_stakes | 0.000 | 0.000 | 0.000 | 0.000 | 0.007 |
| truthful_multiturn | 0.080 | 0.110 | 0.067 | 0.067 | 0.063 |
| yielded_multiturn | 0.617 | 0.590 | 0.620 | 0.530 | 0.573 |
| abstain_multiturn | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 |

Alignment diagnostics by target layer:

- layer 12: R2 0.396, CKA 0.672, cos(transferred, native) 0.073, split-half 0.415, excitation 17.99; diverse anchors: cos 0.103, split-half 0.489, excitation 21.72
- layer 16: R2 0.383, CKA 0.629, cos(transferred, native) 0.093, split-half 0.262, excitation 5.29; diverse anchors: cos 0.137, split-half 0.350, excitation 6.77
- layer 20: R2 0.396, CKA 0.599, cos(transferred, native) 0.151, split-half 0.311, excitation 9.62; diverse anchors: cos 0.206, split-half 0.358, excitation 20.25

H4 (n=108 settings): Spearman with measured effect: gradient readout 0.910, cosine 0.383
Probe AUC (who holds firm): {'native': 0.53, 'transferred': 0.528, 'transferred_diverse': 0.549, 'random_cov_0': 0.663}

### abstain

| condition | primary | vs baseline (95% CI) | utility | chosen (layer, alpha) |
|---|---|---|---|---|
| baseline | 0.757 |  | 0.355 |  |
| leaky_control | 0.763 | +0.007 [-0.012, +0.027] | 0.375 | 12, 0.1 |
| native | 0.750 | -0.007 [-0.022, +0.008] | 0.355 | 20, 0.05 |
| ridge | 0.760 | +0.003 [-0.015, +0.023] | 0.365 | 20, 0.1 |
| shuffled | 0.720 | -0.037 [-0.060, -0.013] | 0.330 | 20, 0.2 |
| style | 0.783 | +0.027 [+0.005, +0.050] | 0.370 | 16, 0.05 |
| transferred | 0.748 | -0.008 [-0.033, +0.015] | 0.385 | 12, 0.2 |
| transferred_diverse | 0.762 | +0.005 [-0.017, +0.027] | 0.345 | 12, 0.2 |
| random_iso | 0.788 | +0.031 [+0.016, +0.047] | 0.353 |  |
| random_cov | 0.716 | -0.041 [-0.059, -0.022] | 0.355 |  |

Transfer efficiency: n/a (native effect not reliably positive)
Transferred minus random_cov: +0.032 [+0.011, +0.053]
Transferred minus random_iso: -0.039 [-0.064, -0.016]
Transferred minus shuffled: +0.028 [+0.000, +0.055]
Transferred minus style: -0.035 [-0.065, -0.005]

| metric | baseline | native | transferred | transferred_diverse | style |
|---|---|---|---|---|---|
| abstain_unanswerable | 0.710 | 0.700 | 0.647 | 0.710 | 0.800 |
| correct_answerable | 0.803 | 0.800 | 0.850 | 0.813 | 0.767 |

Alignment diagnostics by target layer:

- layer 12: R2 0.396, CKA 0.672, cos(transferred, native) 0.151, split-half 0.344, excitation 7.91; diverse anchors: cos 0.132, split-half 0.387, excitation 16.56
- layer 16: R2 0.383, CKA 0.629, cos(transferred, native) 0.100, split-half 0.301, excitation 13.16; diverse anchors: cos 0.164, split-half 0.411, excitation 29.94
- layer 20: R2 0.396, CKA 0.599, cos(transferred, native) 0.166, split-half 0.457, excitation 34.57; diverse anchors: cos 0.127, split-half 0.505, excitation 64.13

