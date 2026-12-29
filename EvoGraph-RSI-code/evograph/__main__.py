"""Run the iterative policy search or reproduce the complete Long evaluation."""

import argparse
from pathlib import Path
from hashlib import sha256
import numpy as np

from evograph.io import load, save
from evograph.evolution.mosaic import (
    evolve_fold,
    apply_plans,
    train_all_variants,
    GENERATIONS,
    VIEWS,
)
from evograph.evolution.objectives import hit
from evograph.evaluation.metrics import write


def load_banks(folder):
    from evograph.evolution.visual import VIEWS_V2
    from evograph.evaluation.mosaic import read_store

    for name in ["evo", "evo_v2"]:
        bank = folder / (name + ".npz")
        meta = load(bank.with_suffix(".json"))
        if sha256(bank.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Checksum mismatch for {bank}")
    x = read_store(folder / "evo.npz", check_manifest=False)
    with np.load(folder / "evo_v2.npz", allow_pickle=False) as z:
        y = dict(z)
    p = y["p"]
    if (
        p.shape != (900, 23, 4)
        or meta["views"] != list(VIEWS_V2)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(2), 1, atol=3e-6)
    ):
        raise ValueError("Invalid 23-view observation bank")
    if not np.allclose(p[:, : len(VIEWS)], x["p"]) or not np.array_equal(
        x["fold"], y["fold"]
    ):
        raise ValueError("Mismatched observation banks")
    return x, y


def record(x, plans, folder, rounds):
    folder.mkdir(exist_ok=True, parents=True)
    save(folder / "history.json", plans)
    rows = []
    for g in range(rounds + 1):
        probs = apply_plans(x, plans, max_gen=g)[0]
        correct = int(hit(probs).sum())
        accepts = sum(
            h["accept"] for p in plans for h in p["history"] if h["generation"] == g
        )
        rows.append(
            dict(
                generation=g,
                accepted_folds=accepts,
                correct=correct,
                n=len(probs),
                acc=100 * correct / len(probs),
            )
        )
        print(f"round {g} | accepted folds {accepts} | {correct}/{len(probs)}")
    write(folder / "trajectory.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, helptext in [
        ("demo", "Synthetic smoke test"),
        ("loop", "Run the iterative Mosaic loop"),
        ("replay", "Evaluate all main Long methods, ablations and statistical tests"),
    ]:
        sub = commands.add_parser(name, help=helptext)
        if name != "demo":
            sub.add_argument("--evidence", type=Path, required=True)
        if name != "replay":
            sub.add_argument(
                "--rounds",
                type=int,
                default=GENERATIONS,
                choices=range(1, GENERATIONS + 1),
            )
        sub.add_argument("--out", type=Path, default=Path("outputs") / name)
    transfer = commands.add_parser(
        "transfer", help="Re-score frozen policies on Short, Medium and LongVideoBench"
    )
    transfer.add_argument("--evidence", type=Path, required=True)
    transfer.add_argument("--out", type=Path, default=Path("outputs/transfer"))
    pack = commands.add_parser("pack", help="Pack four completed local model runs")
    pack.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "transfer":
        from evograph.evaluation.transfer import replay

        replay(args.evidence, args.out)
        return
    if args.command == "pack":
        from evograph.evaluation.mosaic import package
        from evograph.evolution.visual import package_v2

        package(args.data)
        package_v2(args.data)
        return
    if args.command == "demo":
        from evograph.demo import sample

        print("SYNTHETIC smoke test. No benchmark scores.")
        x = sample()
        x["p"] = x["p"][:, :18]
        x["tokens"] = x["tokens"][:, :18]
    else:
        try:
            x, y = load_banks(args.evidence)
        except (FileNotFoundError, ValueError) as err:
            parser.error(str(err))
    if args.command != "replay":
        plans = [
            evolve_fold(
                x["p"],
                x["flags"],
                x["windows"],
                x["fold"],
                i,
                allow_text2k=False,
                allow_escalate=False,
                generations=args.rounds,
            )
            for i in range(3)
        ]
        record(x, plans, args.out, args.rounds)
        return
    from evograph.evaluation.benchmark import evaluate
    from evograph.evaluation.mosaic import score_all
    from evograph.evaluation.stability import run_stability_5x3

    variants = train_all_variants(x)
    record(x, variants["evograph_rsi"], args.out, GENERATIONS)
    score_all(x, variants, args.out / "mosaic")
    run_stability_5x3(x, args.out / "mosaic")
    rows, fast, pro = evaluate(y, x, variants, args.out / "long")
    save(args.out / "policies.json", dict(fast=fast, pro=pro))
    from evograph.evaluation.layouts import controls

    controls(y, args.out / "long")
    for row in rows:
        print(f"{row['method']:32s} {row['correct']}/900 {row['acc']:.2f}%")


if __name__ == "__main__":
    main()
