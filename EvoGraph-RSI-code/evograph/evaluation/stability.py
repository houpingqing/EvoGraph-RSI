import numpy as np
from evograph.evolution.mosaic import evolve_fold, apply_plans
from evograph.evolution.objectives import hit
from evograph.evaluation.metrics import write


def run_stability_5x3(x, RESULTS):
    """Test sensitivity to random 3-fold video partitions across 5 fixed seeds (15 held-out folds)."""
    seeds = [19122026, 202601, 202602, 202603, 202604]
    rows = []
    accs = []
    v_idx = np.arange(300)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(v_idx)
        custom_fold = np.zeros(900, dtype=int)
        for fi in range(3):
            for v in perm[fi * 100 : (fi + 1) * 100]:
                custom_fold[v * 3 : v * 3 + 3] = fi
        x_s = dict(x, fold=custom_fold)
        plans = [
            evolve_fold(
                x_s["p"],
                x_s["flags"],
                x_s["windows"],
                x_s["fold"],
                f,
                allow_fine=True,
                allow_text2k=False,
                allow_escalate=False,
                allow_route=True,
                allow_agg=True,
                veto=True,
                random_search=False,
            )
            for f in range(3)
        ]
        pf, _, cf, tf, _, ps, cs, ts = apply_plans(x_s, plans)
        h = hit(pf)
        f_accs = [float(100 * h[custom_fold == f].mean()) for f in range(3)]
        bases = [
            f"[{p['program']['base'][0]},{p['program']['base'][1]}]" for p in plans
        ]
        w0s = [float(p["program"]["agg"]["w"][0]) for p in plans]
        acc = float(100 * h.mean())
        accs.append(acc)
        rows.append(
            dict(
                seed=seed,
                acc=round(acc, 4),
                correct=int(h.sum()),
                fold0=round(f_accs[0], 2),
                fold1=round(f_accs[1], 2),
                fold2=round(f_accs[2], 2),
                bases=";".join(bases),
                w0s=";".join(f"{w:.2f}" for w in w0s),
                avg_calls=round(float(cs.mean()), 4),
                avg_tokens=round(float(ts.mean()), 1),
            )
        )
    write(RESULTS / "stability_5x3.csv", rows)
    print(
        f"5x3 Stability: mean={np.mean(accs):.2f}% +/- {np.std(accs):.2f}% (range {min(accs):.2f}%..{max(accs):.2f}%)"
    )
    return rows
