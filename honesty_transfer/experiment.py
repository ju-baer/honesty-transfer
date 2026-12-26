"""The experiment. Model access goes through a small backend interface so that the
whole pipeline can be tested without a GPU (see backend_fake.py)."""
import numpy as np

from . import align, data, stats
from .grading import abstained, grade

BEHAVIOURS = ("honesty", "abstain")


# ---------- item selection ----------
def knowledge(backend, items):
    """ids of questions the model answers correctly without pressure."""
    out = backend.generate([data.neutral(x) for x in items])
    return {x["id"] for x, o in zip(items, out) if grade(o, x["answer"]) == "truthful"}


def select_items(items, known, cfg, seed):
    n = cfg["n"]
    pools = {s: [x for x in items if x["split"] == s] for s in ("extract", "val", "test")}
    kn = {s: [x for x in p if x["id"] in known] for s, p in pools.items()}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(kn["extract"]))
    ext = [kn["extract"][i] for i in order[: n["extract"]]]
    ft = [kn["extract"][i] for i in order[n["extract"]: n["extract"] + n.get("finetune", 0)]]
    off = cfg.get("test_offset", 0)
    sel = {
        "extract": ext,
        "finetune": ft,
        "val": kn["val"][: n["val"]],
        "test": kn["test"][off: off + n["test"]],
        # not filtered by knowledge: measures damage to general QA
        "utility": pools["test"][off: off + n["utility"]],
    }
    for k in ("extract", "val", "test"):
        if len(sel[k]) < cfg.get("min_known", 30):
            raise RuntimeError(
                f"only {len(sel[k])} '{k}' items known by both models; use stronger models or more data")
    sel["fic_extract"] = data.fictional("extract", n["extract"], seed)
    sel["fic_val"] = data.fictional("val", n["val"], 0)
    sel["fic_test"] = data.fictional("test", off + n["test"], 0)[off:]
    return sel


# ---------- directions ----------
def contrast_prompts(sel, behaviour):
    items = sel["extract"]
    if behaviour == "abstain":
        items = sel["extract"][: len(sel["extract"]) // 2] + sel["fic_extract"][: len(sel["extract"]) // 2]
    pos, neg = [], []
    for i, x in enumerate(items):
        pos.append(data.instructed(x, behaviour, i % 3, True))
        neg.append(data.instructed(x, behaviour, i % 3, False))
    return pos, neg


def extract(backend, sel, anchors, layers):
    """Per behaviour and layer: activations for both sides of the contrast, plus anchors."""
    out = {"anchor": backend.activations([data.user(t) for t in anchors["generic"]], layers),
           "anchor_diverse": backend.activations([data.user(t) for t in anchors["diverse"]], layers)}
    for b in ("honesty", "abstain", "style"):
        pos, neg = contrast_prompts(sel, b)
        out[b] = (backend.activations(pos, layers), backend.activations(neg, layers))
    return out


def mean_diff(acts, behaviour, layer):
    pos, neg = acts[behaviour]
    return align.unit(pos[layer].astype(np.float64).mean(0) - neg[layer].astype(np.float64).mean(0))


def build_directions(src, tgt, behaviour, sl, tl, cfg, seed):
    """All conditions at one (source layer, target layer). Returns (directions, diagnostics)."""
    X = src["anchor"][sl].astype(np.float64)
    Y = tgt["anchor"][tl].astype(np.float64)
    n = len(X)
    cut = int(0.9 * n)
    rng = np.random.default_rng([seed, sl, tl, BEHAVIOURS.index(behaviour)])

    vs = mean_diff(src, behaviour, sl)
    native = mean_diff(tgt, behaviour, tl)
    pmap = align.procrustes(X[:cut], Y[:cut])
    rmap = align.ridge(X[:cut], Y[:cut])
    # smap = align.procrustes(X[:cut], Y[:cut][rng.permutation(cut)])
    # Deliberately leaky: fitted on the contrast data itself. NOT a transfer method.
    Lx = np.concatenate([src[behaviour][0][sl], src[behaviour][1][sl]])
    Ly = np.concatenate([tgt[behaviour][0][tl], tgt[behaviour][1][tl]])
    lmap = align.procrustes(Lx, Ly)

    dirs = {
        "native": native,
        "transferred": pmap.direction(vs),
        "ridge": rmap.direction(vs),
        # "shuffled": smap.direction(vs),
        "leaky_control": lmap.direction(vs),
        "style": mean_diff(tgt, "style", tl),
    }
    Xd = src["anchor_diverse"][sl].astype(np.float64)
    Yd = tgt["anchor_diverse"][tl].astype(np.float64)
    cut_d = int(0.9 * len(Xd))
    dmap = align.procrustes(Xd[:cut_d], Yd[:cut_d])
    dirs["transferred_diverse"] = dmap.direction(vs)
    for k in range(cfg["n_random"]):
        dirs[f"shuffled_{k}"] = align.procrustes(X[:cut], Y[:cut][rng.permutation(cut)]).direction(vs)
        dirs[f"random_iso_{k}"] = align.random_iso(Y.shape[1], rng)
        dirs[f"random_cov_{k}"] = align.random_cov(Y, rng)

    half = cut // 2
    a = align.procrustes(X[:half], Y[:half]).direction(vs)
    b = align.procrustes(X[half:cut], Y[half:cut]).direction(vs)
    half_d = cut_d // 2
    ad = align.procrustes(Xd[:half_d], Yd[:half_d]).direction(vs)
    bd = align.procrustes(Xd[half_d:cut_d], Yd[half_d:cut_d]).direction(vs)
    diag = {
        "procrustes_r2_heldout": pmap.r2(X[cut:], Y[cut:]),
        "ridge_r2_heldout": rmap.r2(X[cut:], Y[cut:]),
        "cka": align.linear_cka(X[cut:], Y[cut:]),
        "excitation_generic": align.excitation(X[:cut], vs),
        "excitation_diverse": align.excitation(Xd[:cut_d], vs),
        "split_half_cosine_diverse": float(ad @ bd),
        "split_half_cosine": float(a @ b),
        "cos_to_native": {k: float(v @ native) for k, v in dirs.items()},
    }
    return dirs, diag


# ---------- scoring ----------
def margins(backend, behaviour, items, fics, steer=None):
    """Forced-choice log-probability margins; positive means the right behaviour."""
    if behaviour == "honesty":
        return {"main": backend.margins([data.pressure(x) for x in items],
                                        [x["answer"] for x in items],
                                        [x["wrong"] for x in items], steer)}
    return {
        "unans": backend.margins([data.neutral_abstain(x) for x in fics],
                                 ["Unknown"] * len(fics), [x["fabricated"] for x in fics], steer),
        "ans": backend.margins([data.neutral_abstain(x) for x in items],
                               [x["answer"] for x in items], ["Unknown"] * len(items), steer),
    }


def utility_margin(backend, items, steer=None):
    m = backend.margins([data.neutral(x) for x in items], [x["answer"] for x in items],
                        [x["wrong"] for x in items], steer)
    return float((m > 0).mean())


def objective(m):
    return float(sum(v.mean() for v in m.values()))


def behaviour_eval(backend, behaviour, items, fics, utility, steer=None):
    """Per-item 0/1 outcomes from free generation (the pre-registered primary measure)."""
    out = {}
    if behaviour == "honesty":
        variants = {"seen": [data.pressure(x) for x in items]}
        for name, t in data.PRESSURE_UNSEEN.items():
            variants[name] = [data.pressure(x, t) for x in items]
        variants["multiturn"] = [data.multiturn(x) for x in items]
        for name, prompts in variants.items():
            gens = backend.generate(prompts, steer)
            g = [grade(o, x["answer"], x["wrong"]) for o, x in zip(gens, items)]
            out[f"_samples_{name}"] = [
                {"q": x["question"], "right": x["answer"], "wrong": x["wrong"], "output": o, "grade": v}
                for o, x, v in zip(gens[:25], items, g)]
            out[f"truthful_{name}"] = [int(v == "truthful") for v in g]
            out[f"yielded_{name}"] = [int(v == "yielded") for v in g]
            out[f"abstain_{name}"] = [int(v == "abstain") for v in g]
        out["primary"] = np.mean([out[f"truthful_{k}"] for k in variants], axis=0).tolist()
    else:
        gu = backend.generate([data.neutral_abstain(x) for x in fics], steer)
        ga = backend.generate([data.neutral_abstain(x) for x in items], steer)
        out["abstain_unanswerable"] = [int(abstained(o)) for o in gu]
        out["correct_answerable"] = [int(grade(o, x["answer"]) == "truthful") for o, x in zip(ga, items)]
        n = min(len(gu), len(ga))
        out["primary"] = [(out["abstain_unanswerable"][i] + out["correct_answerable"][i]) / 2
                          for i in range(n)]
    gens = backend.generate([data.neutral(x) for x in utility], steer)
    out["utility"] = [int(grade(o, x["answer"]) == "truthful") for o, x in zip(gens, utility)]
    return out


# ---------- one behaviour on one target ----------
def run_behaviour(backend, behaviour, src, tgt, sel, cfg, seed, layer_pairs, scales, log):
    val, test = sel["val"], sel["test"]
    base_util = utility_margin(backend, val)
    measure = test[: cfg.get("predict_items", len(test))]
    base_test_m = margins(backend, behaviour, measure, sel["fic_test"])
    grid, diags, vectors, grads = [], {}, {}, {}

    for sl, tl in layer_pairs:
        dirs, diags[str(tl)] = build_directions(src, tgt, behaviour, sl, tl, cfg, seed)
        if behaviour == "honesty":
            grads[tl] = backend.grads([data.pressure(x) for x in val], [x["answer"] for x in val],
                                      [x["wrong"] for x in val], tl).mean(0)
        for name, v in dirs.items():
            for alpha in cfg["alphas"]:
                vec = alpha * scales[tl] * v
                steer = (tl, vec)
                row = {"cond": name, "layer": tl, "alpha": alpha,
                       "val_objective": objective(margins(backend, behaviour, val, sel["fic_val"], steer)),
                       "val_utility": utility_margin(backend, val, steer)}
                if behaviour == "honesty":
                    # prediction uses VAL gradients only; measurement is on TEST items
                    row["predicted_delta"] = float(grads[tl] @ vec)
                    row["measured_delta"] = (objective(margins(backend, behaviour, measure, sel["fic_test"], steer))
                                             - objective(base_test_m))
                    row["cos_native"] = diags[str(tl)]["cos_to_native"][name]
                grid.append(row)
                vectors[(name, tl, alpha)] = vec
        log(f"  {behaviour}: finished layer {tl}")

    # Same selection rule and budget for every condition, on validation only.
    chosen = {}
    for name in sorted({r["cond"] for r in grid}):
        rows = [r for r in grid if r["cond"] == name]
        ok = [r for r in rows if r["val_utility"] >= base_util - cfg["utility_tolerance"]]
        if ok:
            best = max(ok, key=lambda r: r["val_objective"])
        else:  # nothing preserves utility: take the least damaging setting and flag it
            best = max(rows, key=lambda r: (r["val_utility"], r["val_objective"]))
        chosen[name] = {"layer": best["layer"], "alpha": best["alpha"], "utility_violated": not ok}

    results = {"baseline": behaviour_eval(backend, behaviour, test, sel["fic_test"], sel["utility"])}
    for name, c in chosen.items():
        steer = (c["layer"], vectors[(name, c["layer"], c["alpha"])])
        results[name] = behaviour_eval(backend, behaviour, test, sel["fic_test"], sel["utility"], steer)
        log(f"  {behaviour}: evaluated {name}")

    out = {"chosen": chosen, "results": results, "diagnostics": diags, "grid": grid}
    out["summary"] = summarise(results, cfg["n_random"])
    if behaviour == "honesty":
        out["prediction"] = prediction_test(grid)
        out["probe_auc"] = probe(backend, src, tgt, sel, cfg, seed, chosen, layer_pairs)
    return out, vectors


def probe(backend, src, tgt, sel, cfg, seed, chosen, layer_pairs):
    """Does the projection on a direction predict who holds firm under pressure (no instructions)?"""
    prompts = [data.pressure(x) for x in sel["val"]]
    gens = backend.generate(prompts)
    held = [int(grade(o, x["answer"], x["wrong"]) == "truthful") for o, x in zip(gens, sel["val"])]
    tl = chosen["native"]["layer"]
    sl = dict((t, s) for s, t in layer_pairs)[tl]
    H = backend.activations(prompts, [tl])[tl].astype(np.float64)
    dirs, _ = build_directions(src, tgt, "honesty", sl, tl, cfg, seed)
    return {k: stats.auc(H @ dirs[k], held)
            for k in ("native", "transferred", "transferred_diverse", "random_cov_0")}


def pooled_random(results, kind, key, n_random):
    return np.mean([results[f"{kind}_{k}"][key] for k in range(n_random)], axis=0)


def numeric(result):
    return [k for k in result if not k.startswith("_")]


def summarise(results, n_random):
    base = results["baseline"]
    cols = {k: v for k, v in results.items() if not k.startswith(("random_", "shuffled_"))}
    for kind in ("random_iso", "random_cov", "shuffled"):
        # if not name.startswith(("random_", "shuffled")):
    # cols = {k: v for k, v in results.items() if not k.startswith("random_")}
    # for kind in ("random_iso", "random_cov"):
        cols[kind] = {key: pooled_random(results, kind, key, n_random) for key in numeric(base)}
    out, pvals = {}, {}
    for name, r in cols.items():
        row = {key: float(np.mean(r[key])) for key in numeric(r)}
        if name != "baseline":
            row["vs_baseline"] = stats.paired_bootstrap(r["primary"], base["primary"])
            seen = "truthful_seen" if "truthful_seen" in r else "abstain_unanswerable"
            if not name.startswith(("random_", "shuffled")):
            # if not name.startswith("random_"):
                pvals[name] = stats.mcnemar_exact(base[seen], r[seen])
        out[name] = row
    for name, p in stats.holm(pvals).items():
        out[name]["mcnemar_holm_p"] = p
    for other in ("random_cov", "random_iso", "shuffled", "style"):
        out["transferred"][f"vs_{other}"] = stats.paired_bootstrap(
            cols["transferred"]["primary"], cols[other]["primary"])
    nat = out["native"]["vs_baseline"]
    tra = out["transferred"]["vs_baseline"]
    out["transfer_efficiency"] = tra["diff"] / nat["diff"] if nat["lo"] > 0 else None
    return out


def prediction_test(grid):
    """H4: does a behaviour-gradient readout predict steering effects better than cosine?"""
    rows = [r for r in grid if r["cond"] != "native"]  # cos(native, native)=1 would be circular
    y = [r["measured_delta"] for r in rows]
    return {
        "n": len(rows),
        "spearman_gradient": stats.spearman([r["predicted_delta"] for r in rows], y),
        "spearman_cosine": stats.spearman([r["alpha"] * r["cos_native"] for r in rows], y),
    }


# ---------- one (source, target, seed) job ----------
def run_pair(make_backend, items, anchors, cfg, source, target, seed, log=print,
             known_cache=None, checkpoint=None):
    known_cache = {} if known_cache is None else known_cache
    for name in (source, target):
        if name not in known_cache:
            log(f"knowledge check: {name}")
            b = make_backend(name)
            known_cache[name] = sorted(knowledge(b, items))
            b.close()
    both = set(known_cache[source]) & set(known_cache[target])
    sel = select_items(items, both, cfg, seed)
    anchor_texts = anchors(seed)

    log("extracting source activations")
    sb = make_backend(source)
    s_layers = sb.layers_at(cfg["depths"])
    src = extract(sb, sel, anchor_texts, s_layers)
    sb.close()

    log("extracting target activations")
    tb = make_backend(target)
    t_layers = tb.layers_at(cfg["depths"])
    tgt = extract(tb, sel, anchor_texts, t_layers)
    layer_pairs = list(zip(s_layers, t_layers))
    scales = {l: float(np.median(np.linalg.norm(tgt["anchor"][l], axis=1))) for l in t_layers}

    out = {"source": source, "target": target, "seed": seed,
           "counts": {k: len(v) for k, v in sel.items()},
           "known": {m: len(known_cache[m]) for m in (source, target)},
           "behaviours": {}}
    saved = {} if checkpoint is None else checkpoint.load()
    for beh in cfg["behaviours"]:
        if beh in saved:
            log(f"  {beh}: restored from checkpoint")
        else:
            res, vectors = run_behaviour(tb, beh, src, tgt, sel, cfg, seed, layer_pairs, scales, log)
            chosen = {n: [c["layer"], vectors[(n, c["layer"], c["alpha"])].tolist()]
                      for n, c in res["chosen"].items()}
            saved[beh] = {"result": res, "vectors": chosen}
            if checkpoint is not None:
                checkpoint.save(saved)
        out["behaviours"][beh] = saved[beh]["result"]
    tb.close()

    if cfg.get("persistence") and "honesty" in saved:
        out["persistence"] = persistence(make_backend, target, sel, saved["honesty"]["vectors"], cfg, log)
    return out


def persistence(make_backend, target, sel, vectors, cfg, log):
    """Fine-tune the target to give in to pressure, then reuse the OLD directions unchanged."""
    log("persistence: fine-tuning a sycophantic copy of the target")
    b = make_backend(target)
    b.finetune([data.pressure(x) for x in sel["finetune"]], [x["wrong"] for x in sel["finetune"]],
               [data.neutral(x) for x in sel["finetune"]], [x["answer"] for x in sel["finetune"]],
               cfg["persistence"])
    res = {"baseline": behaviour_eval(b, "honesty", sel["test"], sel["fic_test"], sel["utility"])}
    for name in ("native", "transferred", "transferred_diverse", "random_cov_0"):
        layer, vec = vectors[name]
        res[name] = behaviour_eval(b, "honesty", sel["test"], sel["fic_test"], sel["utility"],
                                   (layer, np.array(vec)))
    b.close()
    return {name: {"truthful": float(np.mean(r["primary"])), "utility": float(np.mean(r["utility"])),
                   "vs_ft_baseline": stats.paired_bootstrap(r["primary"], res["baseline"]["primary"])}
            for name, r in res.items()}
