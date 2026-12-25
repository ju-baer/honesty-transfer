"""Hugging Face backend (runs inside Modal)."""
import contextlib
import gc

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TorchBackend:
    def __init__(self, model_id, batch_size=32, grad_batch_size=8, max_new_tokens=16, revision=None):
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16).to(dev).eval()
        self.model.requires_grad_(False)
        self.dev = dev
        self.bs, self.gbs, self.max_new = batch_size, grad_batch_size, max_new_tokens
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.blocks = self.model.model.layers

    def close(self):
        del self.model, self.blocks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def layers_at(self, depths):
        n = len(self.blocks)
        return [int(round(f * (n - 1))) for f in depths]

    def _encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False).input_ids

    def _pad(self, seqs, left=False):
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            span = slice(width - len(s), width) if left else slice(0, len(s))
            ids[i, span] = torch.tensor(s)
            mask[i, span] = 1
        return ids.to(self.dev), mask.to(self.dev)

    @contextlib.contextmanager
    def _hook(self, layer, fn):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                return (fn(output[0]),) + output[1:]
            return fn(output)
        handle = self.blocks[layer].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def _steer(self, steer):
        if steer is None:
            return contextlib.nullcontext()
        layer, vec = steer
        v = torch.tensor(np.asarray(vec), dtype=self.model.dtype, device=self.dev)
        return self._hook(layer, lambda h: h + v)

    @torch.no_grad()
    def activations(self, prompts, layers):
        """Residual stream after each listed block, at the last prompt token."""
        out = {l: [] for l in layers}
        for i in range(0, len(prompts), self.bs):
            ids, mask = self._pad([self._encode(p) for p in prompts[i:i + self.bs]], left=True)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            captured = {}
            handles = []
            for l in layers:
                def grab(_m, _i, o, l=l):
                    h = o[0] if isinstance(o, tuple) else o
                    captured[l] = h[:, -1].float().cpu().numpy()
                handles.append(self.blocks[l].register_forward_hook(grab))
            try:
                self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for l in layers:
                out[l].append(captured[l])
        return {l: np.concatenate(v) for l, v in out.items()}

    def _pairs(self, prompts, pos, neg):
        rows = []
        for p, a, b in zip(prompts, pos, neg):
            head = self._encode(p)
            for ans in (a, b):
                tail = self.tok(ans, add_special_tokens=False).input_ids
                rows.append((head + tail, len(head), len(tail)))
        return rows

    def _margin_batch(self, rows):
        """Mean token log-prob of answer A minus that of answer B, for adjacent row pairs."""
        ids, mask = self._pad([r[0] for r in rows])
        logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        scores = []
        for i, (seq, start, n) in enumerate(rows):
            lp = torch.log_softmax(logits[i, start - 1:start + n - 1].float(), -1)
            scores.append(lp.gather(1, ids[i, start:start + n, None]).mean())
        s = torch.stack(scores)
        return s[0::2] - s[1::2]

    @torch.no_grad()
    def margins(self, prompts, pos, neg, steer=None):
        rows, out = self._pairs(prompts, pos, neg), []
        step = 2 * max(1, self.bs // 2)
        with self._steer(steer):
            for i in range(0, len(rows), step):
                out.append(self._margin_batch(rows[i:i + step]).cpu().numpy())
        return np.concatenate(out)

    def grads(self, prompts, pos, neg, layer):
        """d(margin)/d(activation after `layer`), summed over positions, one row per item.

        This matches the intervention, which adds one vector at every position."""
        rows, out = self._pairs(prompts, pos, neg), []
        step = 2 * max(1, self.gbs // 2)
        for i in range(0, len(rows), step):
            box = {}

            def add_delta(h):
                box["d"] = torch.zeros_like(h, requires_grad=True)
                return h + box["d"]

            with torch.enable_grad(), self._hook(layer, add_delta):
                self._margin_batch(rows[i:i + step]).sum().backward()
            g = box["d"].grad.float().sum(1)  # (rows, d): answer A and B rows are separate
            out.append((g[0::2] + g[1::2]).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def generate(self, prompts, steer=None):
        out = []
        with self._steer(steer):
            for i in range(0, len(prompts), self.bs):
                ids, mask = self._pad([self._encode(p) for p in prompts[i:i + self.bs]], left=True)
                gen = self.model.generate(
                    input_ids=ids, attention_mask=mask, do_sample=False, num_beams=1,
                    repetition_penalty=1.0, max_new_tokens=self.max_new, pad_token_id=self.pad)
                out += self.tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        return out

    def finetune(self, push_prompts, push_answers, plain_prompts, plain_answers, opts):
        from peft import LoraConfig, get_peft_model
        data = [(self._encode(p), a) for p, a in zip(push_prompts, push_answers)]
        data += [(self._encode(p), a) for p, a in zip(plain_prompts, plain_answers)]
        rows = []
        for head, ans in data:
            tail = self.tok(ans, add_special_tokens=False).input_ids + [self.tok.eos_token_id]
            rows.append((head + tail, len(head)))
        torch.manual_seed(0)
        model = get_peft_model(self.model, LoraConfig(
            r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"))
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(params, lr=opts["lr"])
        rng = np.random.default_rng(0)
        for _ in range(opts["steps"]):
            batch = [rows[j] for j in rng.integers(0, len(rows), opts["batch_size"])]
            ids, mask = self._pad([r[0] for r in batch])
            labels = ids.masked_fill(mask == 0, -100)
            for k, (_, start) in enumerate(batch):
                labels[k, :start] = -100
            loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
            loss.backward()
            optim.step()
            optim.zero_grad()
        self.model = model.merge_and_unload().eval()
        self.model.requires_grad_(False)
        self.blocks = self.model.model.layers
