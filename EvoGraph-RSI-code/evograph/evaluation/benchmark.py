"""Full Long benchmark evaluation from saved view probabilities."""

import json
import numpy as np


from evograph.evolution.mosaic import apply_plans as apply_v1_plans
from evograph.evolution.visual import (
    ALL_VISUAL_IDX,
    VIEWS_V2,
    eval_cv_plans,
    evolve_v2_folds,
)
from evograph.evolution.objectives import hit
from evograph.evaluation.metrics import paired, permutation, summary, write


def static_run(x, vlist, mode="linear", weights=None):
    p_sub = x["p"][:, vlist]
    if weights is None:
        w = np.ones(len(vlist), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    if mode == "linear":
        pr = np.tensordot(p_sub, w, axes=([1], [0]))
        pr = pr / np.maximum(1e-12, pr.sum(axis=1, keepdims=True))
    elif mode == "geom":
        s = (
            np.tensordot(np.log(np.clip(p_sub, 0, 1) + 1e-3), w, axes=([1], [0]))
            / w.sum()
        )
        e = np.exp(s - s.max(axis=1, keepdims=True))
        pr = e / np.maximum(1e-12, e.sum(axis=1, keepdims=True))
    elif mode == "loglin_unnorm":
        s = np.tensordot(np.log(np.clip(p_sub, 0, 1) + 1e-3), w, axes=([1], [0]))
        e = np.exp(s - s.max(axis=1, keepdims=True))
        pr = e / np.maximum(1e-12, e.sum(axis=1, keepdims=True))
    else:
        raise ValueError(mode)
    return dict(
        prob=pr,
        reads=np.full(len(x["p"]), len(vlist), dtype=int),
        tokens=x["tokens"][:, vlist].sum(axis=1),
        latency_ms=x["latency_ms"][:, vlist].sum(axis=1),
    )


def run_5x3_stability(x, RESULTS_V2):
    seeds = [19122026, 202601, 202602, 202603, 202604]
    v_idx = np.arange(300)
    rows = []
    for track, pool_idx in [
        ("evograph_v2_fast", ALL_VISUAL_IDX - {22}),
        ("evograph_v2_pro", ALL_VISUAL_IDX),
    ]:
        accs = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(v_idx)
            cfold = np.zeros(900, dtype=int)
            for fi in range(3):
                for v in perm[fi * 100 : (fi + 1) * 100]:
                    cfold[v * 3 : v * 3 + 3] = fi
            x_s = dict(x, fold=cfold)
            g1, _ = evolve_v2_folds(x_s, pool_idx, allow_escalate=False)
            r = eval_cv_plans(x_s, g1)
            h = hit(r["prob"])
            fa = [round(float(100 * h[cfold == fi].mean()), 2) for fi in range(3)]
            bases = ";".join(
                f"[{p['program']['base'][0]},{p['program']['base'][1]}]" for p in g1
            )
            modes = ";".join(p["program"]["agg"]["mode"] for p in g1)
            acc = float(100 * h.mean())
            accs.append(acc)
            rows.append(
                dict(
                    track=track,
                    seed=seed,
                    acc=round(acc, 2),
                    correct=int(h.sum()),
                    fold0=fa[0],
                    fold1=fa[1],
                    fold2=fa[2],
                    bases=bases,
                    modes=modes,
                )
            )
        print(
            f"5x3 Stability [{track:18s}]: mean={np.mean(accs):.2f}% +/- {np.std(accs):.2f}% (range {min(accs):.2f}%..{max(accs):.2f}%)"
        )
    write(RESULTS_V2 / "stability_v2_5x3.csv", rows)


def run_complementarity_v2(x, RESULTS_V2):
    p = x["p"]
    V = len(VIEWS_V2)
    pair_acc = np.zeros((V, V))
    disagree = np.zeros((V, V))
    single_acc = [round(float(100 * hit(p[:, i]).mean()), 2) for i in range(V)]
    preds = p.argmax(axis=2)
    for i in range(V):
        for j in range(V):
            pair_acc[i, j] = round(
                float(100 * hit(0.5 * (p[:, i] + p[:, j])).mean()), 2
            )
            disagree[i, j] = round(float(100 * (preds[:, i] != preds[:, j]).mean()), 2)
    out = dict(
        views=VIEWS_V2,
        single_acc=single_acc,
        pair_acc=pair_acc.tolist(),
        disagree=disagree.tolist(),
    )
    (RESULTS_V2 / "complementarity_v2.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


def evaluate(x, x_v1, v1_plans, RESULTS_V2):
    RESULTS_V2.mkdir(parents=True, exist_ok=True)

    runs = {}
    runs["first_1read"] = static_run(x, [0])
    runs["fixed_3read"] = static_run(x, [0, 1, 2])
    runs["cross_3read"] = static_run(x, [0, 1, 3])

    # Load exact v1 CV & v1 ablations from evolve_rsi.py (with matched latency from x["latency_ms"])
    for key, label in [
        ("best_single_static", "best_single_static"),
        ("evograph_rsi", "evograph_v1_cv"),
        ("evo_no_fine", "abl_no_fine"),
        ("evo_no_agg", "abl_no_agg"),
        ("evo_no_gate", "abl_no_gate"),
        ("evo_random", "abl_random"),
    ]:
        pf, _, cf, tf, _, ps, cs, ts = apply_v1_plans(x_v1, v1_plans[key])
        # Compute latency proportional to tokens (same 2047ms/2086tok mosaic speed)
        lat_est = ts.astype(float) * (float(x["latency_ms"][:, 1].mean()) / 2086.0)
        runs[label] = dict(prob=ps, reads=cs, tokens=ts, latency_ms=lat_est)

    # v1 Cross-Modal 4-Read Certified-Safe (from score_evo)
    p_cm4 = x["p"][:, 1] + x["p"][:, 11] + 0.65 * (x["p"][:, 16] + x["p"][:, 17])
    p_cm4 /= p_cm4.sum(1, keepdims=True)
    # Certified early stop mask (exact from v1)
    s_core = x["p"][:, 1] + x["p"][:, 11]
    ss = np.sort(s_core, axis=1)
    skip2 = (ss[:, -1] - ss[:, -2]) > 1.30
    s1 = s_core + 0.65 * x["p"][:, 16]
    s1s = np.sort(s1, axis=1)
    skip1 = (~skip2) & ((s1s[:, -1] - s1s[:, -2]) > 0.65)
    c_cm4 = 2 + (~skip2).astype(int) + ((~skip2) & (~skip1)).astype(int)
    t_cm4 = (
        x["tokens"][:, 1]
        + x["tokens"][:, 11]
        + np.where(~skip2, x["tokens"][:, 16], 0)
        + np.where((~skip2) & (~skip1), x["tokens"][:, 17], 0)
    )
    l_cm4 = (
        x["latency_ms"][:, 1]
        + x["latency_ms"][:, 11]
        + np.where(~skip2, x["latency_ms"][:, 16], 0.0)
        + np.where((~skip2) & (~skip1), x["latency_ms"][:, 17], 0.0)
    )
    runs["evograph_v1_cm4_safe"] = dict(
        prob=p_cm4, reads=c_cm4, tokens=t_cm4, latency_ms=l_cm4
    )

    # v2 Strict 3-Fold CV tracks
    fast_g1, _ = evolve_v2_folds(x, ALL_VISUAL_IDX - {22}, allow_escalate=False)
    pro_g1, _ = evolve_v2_folds(x, ALL_VISUAL_IDX, allow_escalate=False)
    runs["evograph_v2_fast_cv"] = eval_cv_plans(x, fast_g1)
    runs["evograph_v2_fast_consensus"] = static_run(x, [19, 21], "linear")
    runs["evograph_v2_pro_cv"] = eval_cv_plans(x, pro_g1)
    runs["evograph_v2_pro_consensus"] = static_run(x, [19, 22], "geom")
    runs["abl_v2_same_gran_d2"] = static_run(x, [20, 21], "linear")
    runs["abl_v2_pro_linear"] = static_run(x, [19, 22], "linear")
    runs["abl_v2_pro_unnorm_loglin"] = static_run(x, [19, 22], "loglin_unnorm")

    # 1. Main table
    main_rows = []
    for name, r in runs.items():
        s = dict(method=name, **summary(r, x))
        s["avg_latency_ms"] = round(float(r["latency_ms"].mean()), 1)
        main_rows.append(s)
    write(RESULTS_V2 / "main_v2.csv", main_rows)
    print(f"Wrote main_v2.csv ({len(main_rows)} methods)")

    # 2. Paired statistical tests
    boot = np.random.default_rng(19).integers(0, 300, size=(20000, 300))
    cands = [
        "evograph_v1_cv",
        "evograph_v2_fast_cv",
        "evograph_v2_fast_consensus",
        "evograph_v2_pro_cv",
        "evograph_v2_pro_consensus",
    ]
    bases = ["fixed_3read", "cross_3read", "best_single_static", "evograph_v1_cv"]
    spec = [(c, b) for c in cands for b in bases if c != b]
    diffs = [
        hit(runs[c]["prob"]).astype(float) - hit(runs[b]["prob"]).astype(float)
        for c, b in spec
    ]
    pr, ph = permutation(diffs)
    paired_rows = []
    for (c, b), p_raw, p_holm in zip(spec, pr, ph):
        st = paired(hit(runs[c]["prob"]), hit(runs[b]["prob"]), boot)
        paired_rows.append(
            dict(
                candidate=c,
                baseline=b,
                diff_pp=round(st["pp"], 2),
                ci_lo=round(st["lo"], 2),
                ci_hi=round(st["hi"], 2),
                wins=int(st["fixes"]),
                losses=int(st["losses"]),
                p_value=round(float(p_raw), 5),
                holm_p=round(float(p_holm), 5),
            )
        )
    write(RESULTS_V2 / "paired_v2.csv", paired_rows)

    # 3. Task category breakdown
    grp_cols = [
        "first_1read",
        "fixed_3read",
        "cross_3read",
        "evograph_v1_cv",
        "evograph_v2_fast_cv",
        "evograph_v2_pro_cv",
        "evograph_v2_pro_consensus",
    ]
    grp_rows = []
    for task in sorted(set(x["task"].tolist())):
        m = x["task"] == task
        row = dict(task=task, n=int(m.sum()))
        for col in grp_cols:
            row[col] = round(float(100 * hit(runs[col]["prob"])[m].mean()), 2)
        grp_rows.append(row)
    write(RESULTS_V2 / "groups_v2.csv", grp_rows)
    print("\n=== Task Breakdown (Top Gains: Pro Consensus vs Fixed) ===")
    for row in sorted(
        grp_rows, key=lambda r: -(r["evograph_v2_pro_consensus"] - r["fixed_3read"])
    ):
        d = row["evograph_v2_pro_consensus"] - row["fixed_3read"]
        print(
            f"  {row['task']:24s} (N={row['n']:3d}): Fixed={row['fixed_3read']:5.1f}% -> v1={row['evograph_v1_cv']:5.1f}% -> v2-Fast={row['evograph_v2_fast_cv']:5.1f}% -> v2-Pro={row['evograph_v2_pro_consensus']:5.1f}% ({d:+5.1f} pp)"
        )

    # 4. First-read rank recovery
    rec_rows = []
    for rk in (1, 2, 3, 4):
        m = x["first_rank"] == rk
        row = dict(rank=rk, n=int(m.sum()))
        for col in [
            "fixed_3read",
            "cross_3read",
            "evograph_v1_cv",
            "evograph_v2_fast_cv",
            "evograph_v2_pro_cv",
            "evograph_v2_pro_consensus",
        ]:
            row[col] = round(float(100 * hit(runs[col]["prob"])[m].mean()), 2)
        rec_rows.append(row)
    write(RESULTS_V2 / "recovery_v2.csv", rec_rows)

    # 5. 5x3-fold stability, 23x23 complementarity
    run_5x3_stability(x, RESULTS_V2)
    run_complementarity_v2(x, RESULTS_V2)

    return main_rows, fast_g1, pro_g1
