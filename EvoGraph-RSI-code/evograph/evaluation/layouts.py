"""Single-view and paired controls in the layout table."""

from evograph.evaluation.metrics import write
from evograph.evolution.objectives import hit
from evograph.evolution.visual import VIEWS_V2


def controls(x, out):
    from evograph.evaluation.benchmark import static_run

    singles = [1, 2, 18, 11, 13, 19, 20, 21, 22]
    pairs = [
        [1, 18],
        [1, 2],
        [18, 11],
        [1, 11],
        [19, 21],
        [20, 21],
        [1, 22],
        [19, 22],
        [18, 22],
    ]
    rows = []
    for ids, mode in (
        [([i], "linear") for i in singles]
        + [(pair, "linear") for pair in pairs]
        + [([19, 22], "geom")]
    ):
        r = static_run(x, ids, mode)
        good = hit(r["prob"])
        rows.append(
            dict(
                views=",".join(VIEWS_V2[i] for i in ids),
                pooling=mode,
                correct=int(good.sum()),
                acc=round(100 * float(good.mean()), 2),
                avg_tokens=round(float(r["tokens"].mean()), 1),
                avg_latency_ms=round(float(r["latency_ms"].mean()), 1),
            )
        )
    write(out / "layouts.csv", rows)
