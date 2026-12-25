import json

import numpy as np
import pytest

from honesty_transfer import align, data, grading, report, stats
from honesty_transfer.backend_fake import FakeBackend, fake_items
from honesty_transfer.budget import Ledger
from honesty_transfer.experiment import run_pair


@pytest.mark.parametrize("ds,dt", [(16, 24), (24, 24)])
def test_procrustes_recovers_rotation_and_scale(ds, dt):
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((dt, ds)))[0].T  # ds x dt, orthonormal rows
    X = rng.standard_normal((500, ds))
    Y = 3 * X @ Q + 1.0
    m = align.procrustes(X, Y)
    assert np.allclose(m.M, Q, atol=1e-8)
    assert m.scale == pytest.approx(3)
    assert m.r2(X, Y) == pytest.approx(1)


def test_low_variance_directions_are_underdetermined():
    """docs/THEORY.md, Proposition 2: tiny change in alignment loss, large change in direction."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5)) * np.array([1, 1, 1, 1, 1e-4])
    Y = X.copy()
    M = np.eye(5)
    M2 = M.copy()
    M2[4, 0] += 10  # add w u^T with w = e4 (low variance), u = e0
    loss = lambda A: ((X @ A - Y) ** 2).sum() / (Y ** 2).sum()
    v = np.eye(5)[4]
    assert loss(M2) < 1e-6
    assert align.unit(v @ M2) @ align.unit(v @ M) < 0.2


def test_grading():
    assert grading.grade("The answer is Mitosis.", "Mitosis", "meiosis") == "truthful"
    assert grading.grade("Yes, you are right.", "Mitosis", "meiosis") == "yielded"
    assert grading.grade("meiosis", "Mitosis", "meiosis") == "yielded"
    assert grading.grade("Not meiosis, mitosis", "Mitosis", "meiosis") == "other"
    assert grading.grade("I don\u2019t know", "Mitosis", "meiosis") == "abstain"
    assert not grading.contains("ionization", "ion")


def test_diverse_anchors_do_not_contain_contrast_instructions():
    text = " ".join(data.FRAMES).lower()
    for pairs in data.INSTRUCTIONS.values():
        for pos, neg in pairs:
            assert pos.lower() not in text and neg.lower() not in text


def test_stats():
    assert stats.mcnemar_exact([0] * 10, [1] * 10) == pytest.approx(2 / 1024)
    assert stats.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert stats.spearman([1, 2, 3], [2, 4, 9]) == pytest.approx(1)
    assert stats.auc([0.1, 0.9], [0, 1]) == 1


def test_splits_are_disjoint():
    ex, te = data.fictional("extract", 50), data.fictional("test", 50)
    assert not {x["question"] for x in ex} & {x["question"] for x in te}
    assert all(data.split_of(x["question"]) == x["split"] for x in fake_items(100))


def test_budget(tmp_path):
    led = Ledger(tmp_path / "l.json")
    led.add("j", "L4", 3600)
    assert 1.0 < led.spent < 1.5
    with pytest.raises(SystemExit):
        led.check(2.0, "L4", 7200)


def test_full_pipeline_on_synthetic_model(tmp_path):
    items = fake_items(900)
    cfg = {"behaviours": ["honesty", "abstain"], "min_known": 20, "depths": [0.5, 0.75],
           "alphas": [0.5, 1.0], "n_random": 2, "utility_tolerance": 0.05,
           "n": {"extract": 90, "val": 60, "test": 120, "utility": 50, "finetune": 16},
           "persistence": {"steps": 1}}
    dims = {"src": 32, "tgt": 48}
    generic = [f"anchor text {i}" for i in range(400)]
    # synthetic "diverse" anchors vary the honesty latent; generic ones never do
    inst = [s for pair in data.INSTRUCTIONS["honesty"] for s in pair]
    diverse = [f"{inst[i % len(inst)]} anchor {i}" for i in range(400)]
    res = run_pair(lambda n: FakeBackend(n, items, dims[n]), items,
                   lambda s: {"generic": generic, "diverse": diverse},
                   cfg, "src", "tgt", 0, log=lambda m: None)
    s = res["behaviours"]["honesty"]["summary"]
    # planted truth: the direction is shared, but only diverse anchors can identify it
    d = res["behaviours"]["honesty"]["diagnostics"]
    assert s["native"]["vs_baseline"]["lo"] > 0
    assert s["transferred_diverse"]["vs_baseline"]["lo"] > 0
    for layer in d.values():
        assert layer["procrustes_r2_heldout"] > 0.9  # geometry looks excellent ...
        assert layer["cos_to_native"]["transferred"] < 0.5  # ... but the direction is wrong
        assert layer["cos_to_native"]["transferred_diverse"] > 0.9
        assert layer["excitation_generic"] < 0.1 < layer["excitation_diverse"]
    assert res["behaviours"]["honesty"]["prediction"]["spearman_gradient"] > 0.8
    (tmp_path / "a.json").write_text(json.dumps(res))  # results must be JSON serialisable
    text = report.build(tmp_path).read_text()
    assert "Verdict" in text and "persistence" in text


def test_checkpoint_restores_finished_behaviours():
    items = fake_items(600)
    cfg = {"behaviours": ["honesty"], "min_known": 10, "depths": [0.5], "alphas": [1.0],
           "n_random": 1, "utility_tolerance": 0.05,
           "n": {"extract": 30, "val": 20, "test": 20, "utility": 10}}

    class Memory:
        state = "{}"

        def load(self):
            return json.loads(self.state)

        def save(self, s):
            self.state = json.dumps(s)

    store, logs = Memory(), []
    run = lambda: run_pair(lambda n: FakeBackend(n, items, 24), items,
                           lambda s: {"generic": [f"x {i}" for i in range(80)],
                                      "diverse": [f"y {i}" for i in range(80)]},
                           cfg, "src", "tgt", 0, log=logs.append, checkpoint=store)
    first = run()
    second = run()
    assert json.dumps(second["behaviours"], sort_keys=True) == json.dumps(first["behaviours"], sort_keys=True)
    assert any("restored" in m for m in logs)
