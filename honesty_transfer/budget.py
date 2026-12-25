"""Local spending ledger. It is a safety net; also set a budget limit in the Modal dashboard."""
import json
from pathlib import Path

# USD per second, checked December 2026 (modal.com/pricing). UPDATE if Modal changes rates.
GPU_RATE = {"L4": 0.000206, "A10": 0.000275, "A100-40GB": 0.000608, "T4": 0.000150}
CPU_CORE_RATE, GIB_RATE = 0.0000131, 0.00000222


def rate(gpu, cpu=2, memory_gib=24, safety=1.25):
    return (GPU_RATE[gpu] + cpu * CPU_CORE_RATE + memory_gib * GIB_RATE) * safety


class Ledger:
    def __init__(self, path="results/ledger.json"):
        self.path = Path(path)
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else []

    @property
    def spent(self):
        return sum(e["usd"] for e in self.entries)

    def check(self, cap, gpu, timeout_s, cpu=2, memory_gib=24):
        worst = rate(gpu, cpu, memory_gib) * timeout_s
        if self.spent + worst > cap:
            raise SystemExit(f"Budget stop: spent ~${self.spent:.2f}, next job could cost up to "
                             f"${worst:.2f}, cap is ${cap:.2f}. Raise budget_usd deliberately to continue.")

    def add(self, job, gpu, seconds, cpu=2, memory_gib=24):
        usd = rate(gpu, cpu, memory_gib) * seconds
        self.entries.append({"job": job, "gpu": gpu, "seconds": round(seconds), "usd": round(usd, 4)})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=1))
