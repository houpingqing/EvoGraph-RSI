"""Collect 2 dense-transcript specialist views (text2k_sem_fwd, text2k_sem_rev) across 300 videos.

Reallocates the entire <=2,086 token review budget to pure chronological BGE-M3 + 4-option
balanced transcript windows (zero image tokens -> ~2x deeper linguistic context at lower token cost).
Atomic per-video checkpoints in evo_runs_text2k/.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from evograph.memory.graph import Graph, folds
from evograph.memory.evidence import Evidence, stamp
from evograph.reader.tokens import tokenize
from evograph.reader.client import answer, sampler
from evograph.io import load, save
from evograph.reader.views import semantic_strength, REVIEW_TOKENS

TEXT_VIEWS = ("text2k_sem_fwd", "text2k_sem_rev")
RUN_TEXT = Path("evo_runs_text2k")
MAX_TEXT_TOKENS = 2040


def observe_text2k(e, sim, reverse=False):
    excerpts = []
    if e.win and sim.shape[1] > 0:
        strength, wt = semantic_strength(e, sim)
        sem_diff = np.stack(
            [
                (r - r.min()) / max(1e-6, float(np.ptp(r)))
                for r in sim[1:] - sim[1:].mean(0)
            ]
        )
        taken = []
        # 1 question anchor + 2 per option (4-option balanced) + top global semantic windows
        targets = [-1, 0, 1, 2, 3, 0, 1, 2, 3] + [-1] * 25
        for opt in targets[: min(30, len(wt))]:
            sc = (
                strength.copy()
                if opt == -1
                else (0.65 * strength + 0.35 * sem_diff[opt])
            )
            if taken:
                d = np.min(abs(wt[:, None] - wt[taken]), 1)
                sc[d < 10] = -10
            k = int(sc.argmax())
            if sc[k] < -1:
                break
            taken.append(k)
        excerpts = [(e.win[k][0], e.win[k][1]) for k in taken]

    q = e.q
    order = list(range(3, -1, -1)) if reverse else list(range(4))
    options = "\n".join(
        f"{'ABCD'[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    head = (
        "Choose the most accurate answer using the timestamped video transcript excerpts below. "
        "Excerpts are ordered chronologically.\n\nQuestion: " + q["question"] + "\n"
    )
    tail = "\n" + options + "\nAnswer with only A, B, C or D."

    kept = []
    chars = 0
    for t, s in excerpts:
        if chars + len(s) + 12 > 7600:
            break
        kept.append((t, s))
        chars += len(s) + 12
    while kept:
        lines = [f"{stamp(tt)} | {ss}" for tt, ss in sorted(kept)]
        txt = head + "\n".join(lines) + tail
        if tokenize(txt) <= MAX_TEXT_TOKENS:
            break
        kept.pop()
    lines = [f"{stamp(tt)} | {ss}" for tt, ss in sorted(kept)]
    txt = head + "\n".join(lines) + tail
    r = answer(sampler([dict(type="text", text=txt)]))
    prob = r["prob"][::-1] if reverse else r["prob"]
    assert r["tokens"] <= REVIEW_TOKENS, (q["question_id"], r["tokens"])
    return dict(
        prob=prob,
        tokens=r["tokens"],
        ids=[],
        times=[],
        windows=[round(float(tt), 2) for tt, _ in sorted(kept)],
    )


def digest():
    root = Path(__file__).resolve().parents[1]
    files = sorted(root.rglob("*.py")) + sorted((root / "config").glob("*.json"))
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def run_question(e, sim):
    assert not {"answer", "task_type"}.intersection(e.q)
    return dict(
        qid=e.q["question_id"],
        views=[observe_text2k(e, sim, False), observe_text2k(e, sim, True)],
    )


def main():
    RUN_TEXT.mkdir(exist_ok=True)
    stamp_path = RUN_TEXT / "manifest.json"
    info = dict(source=digest(), model="Qwen3.5-9B Q4_K_M", views=list(TEXT_VIEWS))
    if stamp_path.exists():
        assert info == load(stamp_path), (
            "Source changed; use a fresh evo_runs_text2k directory."
        )
    save(stamp_path, info)

    videos = sum(folds(), [])
    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        queue = []

        def finish():
            i, v, jobs = queue.pop(0)
            save(RUN_TEXT / (v + ".json"), [f.result() for f in jobs])
            print(i, len(videos), v, round(time.monotonic() - start, 2), flush=True)

        for i, v in enumerate(videos, 1):
            if (RUN_TEXT / (v + ".json")).exists():
                continue
            g = Graph(Path("private") / v)
            sim = np.load(Path("semantic_cache") / (v + ".npy"))
            queue.append(
                (
                    i,
                    v,
                    [
                        pool.submit(run_question, Evidence(g, j), sim[j])
                        for j in range(3)
                    ],
                )
            )
            if len(queue) >= 6:
                finish()
        while queue:
            finish()


if __name__ == "__main__":
    main()
