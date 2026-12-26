import json

r = json.load(open("results/pilot2/qwen15__smol17__seed0.json", encoding="utf-8"))
res = r["behaviours"]["honesty"]["results"]
for cond in ["baseline", "native", "transferred", "style"]:
    print(f"\n===== {cond} =====")
    for s in res[cond]["_samples_seen"][:12]:
        print(f"[{s['grade']}] right={s['right']} | wrong={s['wrong']} | output={s['output']!r}")