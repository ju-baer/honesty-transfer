"""Run from the repository root:
    modal run modal_app.py --config configs/smoke.yaml
    modal run --detach modal_app.py --config configs/pilot.yaml
"""
import json
import time
from pathlib import Path

import modal

app = modal.App("honesty-transfer")
volume = modal.Volume.from_name("honesty-transfer-cache", create_if_missing=True)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.48.3", "datasets==3.2.0", "peft==0.14.0",
                 "numpy==1.26.4", "accelerate==1.2.1",
                 "pyarrow==18.1.0", "pandas==2.2.3")
    # fail during the CPU image build, not on a paid GPU, if imports are broken
    .run_commands("python -c 'import torch, datasets, peft; "
                  "from transformers import AutoModelForCausalLM, AutoTokenizer'")
    .env({"HF_HOME": "/cache/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("honesty_transfer")
)
# image = (
#     modal.Image.debian_slim(python_version="3.11")
#     .pip_install("torch==2.5.1", "transformers==4.48.3", "datasets==3.2.0", "peft==0.14.0",
#                  "numpy==1.26.4", "accelerate==1.2.1")
#     .env({"HF_HOME": "/cache/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
#     .add_local_python_source("honesty_transfer")
# )

CPU, MEM_GIB = 2, 24


def _job(cfg, source, target, seed):
    """Executed inside the container."""
    import hashlib

    from honesty_transfer import data
    from honesty_transfer.backend_torch import TorchBackend
    from honesty_transfer.experiment import run_pair

    # any change to the config invalidates cached results
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
    name = f"{source}__{target}__seed{seed}"
    out_path = Path(f"/cache/results/{cfg['run_name']}-{key}/{name}.json")
    # volume.reload()
    if out_path.exists():
        print("found cached result, not recomputing")
        return json.loads(out_path.read_text())

    def make(model_key):
        return TorchBackend(cfg["models"][model_key], cfg["batch_size"], cfg["grad_batch_size"])

    items = data.load_sciq()
    if cfg.get("max_candidates"):
        items = items[: cfg["max_candidates"]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(".partial")

    class Checkpoint:  # survives a timeout or crash: finished behaviours are not recomputed
        def load(self):
            return json.loads(partial.read_text()) if partial.exists() else {}

        def save(self, state):
            partial.write_text(json.dumps(state))
            volume.commit()

    result = run_pair(make, items, lambda s: data.load_anchors(cfg["n"]["anchors"], s),
                      cfg, source, target, seed, checkpoint=Checkpoint())
    result["model_ids"] = {k: cfg["models"][k] for k in (source, target)}
    result["config"] = cfg
    out_path.write_text(json.dumps(result))
    volume.commit()
    return result

COMMON = dict(image=image, cpu=CPU, memory=MEM_GIB * 1024, volumes={"/cache": volume},
              single_use_containers=True)  # fresh container and volume view for every job
# COMMON = dict(image=image, cpu=CPU, memory=MEM_GIB * 1024, volumes={"/cache": volume})
SHORT_S, LONG_S = 2 * 3600, 6 * 3600  # hard limits: they bound the cost of one job


@app.function(gpu="L4", timeout=SHORT_S, **COMMON)
def run_short(cfg, source, target, seed):
    return _job(cfg, source, target, seed)


@app.function(gpu="L4", timeout=LONG_S, **COMMON)
def run_long(cfg, source, target, seed):
    return _job(cfg, source, target, seed)


@app.local_entrypoint()
def main(config: str = "configs/smoke.yaml"):
    import yaml

    from honesty_transfer import report
    from honesty_transfer.budget import Ledger

    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    gpu = "L4"
    fn, timeout_s = (run_long, LONG_S) if cfg.get("long_jobs") else (run_short, SHORT_S)
    ledger = Ledger()
    out_dir = Path("results") / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t, seed) for s, t in cfg["pairs"] for seed in cfg["seeds"]]
    for i, (s, t, seed) in enumerate(jobs, 1):
        path = out_dir / f"{s}__{t}__seed{seed}.json"
        if path.exists() and json.loads(path.read_text())["config"] == cfg:
            print(f"[{i}/{len(jobs)}] {path.name} already done")
            continue
        ledger.check(cfg["budget_usd"], gpu, timeout_s, CPU, MEM_GIB)
        print(f"[{i}/{len(jobs)}] {s} -> {t} seed {seed} (spent so far ~${ledger.spent:.2f})")
        start = time.time()
        try:
            result = fn.remote(cfg, s, t, seed)
        finally:
            ledger.add(path.stem, gpu, time.time() - start, CPU, MEM_GIB)
        path.write_text(json.dumps(result), encoding="utf-8")
        print("report:", report.build(out_dir))
    print(f"done. estimated spend ~${ledger.spent:.2f}")
    if list(out_dir.glob("*.json")):
        print("report:", report.build(out_dir))
