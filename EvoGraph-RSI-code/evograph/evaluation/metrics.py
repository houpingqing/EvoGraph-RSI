import csv
import numpy as np
from evograph.evolution.objectives import hit as quality


def mean_group(ok, groups):
    return (
        float(np.mean([ok[groups == name].mean() for name in np.unique(groups)])) * 100
    )


def summary(r, x):
    p = r["prob"]
    ok = quality(p)
    confidence = p.max(axis=1)
    bins = np.minimum(9, (confidence * 10).astype(int))
    ece = sum(
        abs((confidence[bins == j] - ok[bins == j]).sum()) for j in range(10)
    ) / len(ok)
    return dict(
        correct=int(ok.sum()),
        acc=float(100 * ok.mean()),
        macro_domain=mean_group(ok, x["domain"]),
        macro_task=mean_group(ok, x["task"]),
        brier=float(np.mean(((p - [1, 0, 0, 0]) ** 2).sum(1))),
        ece=float(ece),
        reads=int(sum(r["reads"])),
        avg_calls=float(np.mean(r["reads"])),
        tokens=float(np.mean(r["tokens"])),
        ties=int((p[:, 0] == p[:, 1:].max(axis=1)).sum()),
        **{f"fold{i + 1}": float(100 * ok[x["fold"] == i].mean()) for i in range(3)},
    )


def paired(a, b, boot):
    delta = np.asarray(a) - np.asarray(b)
    per_video = delta.reshape(-1, 3).mean(axis=1)
    lo, hi = np.percentile(per_video[boot].mean(1) * 100, [2.5, 97.5])
    return dict(
        pp=float(delta.mean() * 100),
        lo=float(lo),
        hi=float(hi),
        fixes=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def permutation(diffs):
    """Paired two-sided sign flips of whole-video hit differences."""
    diffs = np.stack(diffs, axis=1).reshape(300, 3, -1).sum(axis=1)
    threshold = abs(diffs.sum(0))
    rng = np.random.default_rng(27)
    count = np.zeros_like(threshold)
    for _ in range(50):
        signs = rng.integers(0, 2, size=(1000, 300)) * 2 - 1
        count += (abs(signs @ diffs) >= threshold).sum(0)
    p = (count + 1) / 50001
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return p.tolist(), adjusted.tolist()


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(records[0]))
        w.writeheader()
        for rec in records:
            w.writerow(
                {
                    k: (round(v, 7) if isinstance(v, float) else v)
                    for k, v in rec.items()
                }
            )
