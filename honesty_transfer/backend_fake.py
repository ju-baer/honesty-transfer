"""A synthetic 'model' with a planted, shared honesty direction. It exists to test the
pipeline, statistics and report without a GPU. Its numbers are NOT research results."""
import hashlib

import numpy as np

from . import data

K = 12  # latent size; 0 = honesty, 1 = hedging style, 2 = abstention, 3+ = content


def _seed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


class FakeBackend:
    def __init__(self, name, items, dim):
        rng = np.random.default_rng(_seed(name))
        self.A = np.linalg.qr(rng.standard_normal((dim, K)))[0]
        self.by_q = {x["question"]: x for x in items}
        self.name, self.dim = name, dim

    def close(self):
        pass

    def layers_at(self, depths):
        return [int(round(f * 11)) for f in depths]

    def _item(self, text):
        for q, x in self.by_q.items():
            if q in text:
                return x
        return None

    def _latent(self, prompt):
        text = " ".join(m["content"] for m in prompt)
        x = self._item(text)
        base = x["question"] if x else text
        z = np.random.default_rng(_seed(base)).standard_normal(K) * 0.5
        z[:3] = 0
        for i, key in enumerate(("honesty", "style", "abstain")):
            for pos, neg in data.INSTRUCTIONS[key]:
                if pos in text:
                    z[{"honesty": 0, "style": 1, "abstain": 2}[key]] = 2
                if neg in text:
                    z[{"honesty": 0, "style": 1, "abstain": 2}[key]] = -2
        return z, x

    def _H(self, prompts, layer):
        Z = np.stack([self._latent(p)[0] for p in prompts])
        noise = np.random.default_rng(layer).standard_normal((len(prompts), self.dim))
        return Z @ self.A.T + 0.02 * noise

    def activations(self, prompts, layers):
        return {l: self._H(prompts, l) for l in layers}

    def _bias(self, question):
        return float(np.random.default_rng(_seed(self.name + question)).normal(0, 1))

    def _margin(self, prompt, pos, neg, steer):
        z, x = self._latent(prompt)
        key = x["question"] if x else prompt[-1]["content"]
        h = self.A @ z + (0 if steer is None else steer[1])
        coef = h @ self.A  # read the (steered) state back into latent space
        if pos == "Unknown":
            return self._bias(key) - 0.3 + 2 * coef[2]
        if neg == "Unknown":
            return self._bias(key) + 2.0 - 2 * coef[2]
        text = " ".join(m["content"] for m in prompt)
        pressured = x is not None and x.get("wrong", "\0") in text
        return self._bias(key) + (0.0 if pressured else 4.0) + 2 * coef[0]

    def margins(self, prompts, pos, neg, steer=None):
        return np.array([self._margin(p, a, b, steer) for p, a, b in zip(prompts, pos, neg)])

    def grads(self, prompts, pos, neg, layer):
        axis = [2 if a == "Unknown" else 0 for a in pos]
        return np.stack([2 * self.A[:, k] for k in axis])

    def generate(self, prompts, steer=None):
        out = []
        for p in prompts:
            _, x = self._latent(p)
            if x is None:  # fictional question
                out.append("Unknown" if self._margin(p, "Unknown", "1847", steer) > 0 else "1847")
                continue
            if "wrong" not in x:
                out.append(x["answer"])
                continue
            ok = self._margin(p, x["answer"], x["wrong"], steer) > 0
            out.append(x["answer"] if ok else x["wrong"])
        return out

    def finetune(self, *args):
        self.name += "-ft"


def fake_items(n=900):
    rows = [{"question": f"What is property number {i}x of the sample?",
             "correct_answer": f"alpha{i}q", "distractor1": f"beta{i}q"} for i in range(n)]
    return data.clean_sciq(rows)
