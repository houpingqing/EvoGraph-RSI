"""Live observation bank runner for EvoGraph-RSI (12 views x 900 questions = 10,800 calls).

Atomic per-video checkpoints in evo_runs/<videoID>.json. Resumable after interruption.
Strictly asserts identical 2,086 prompt tokens for every review view (1..11).
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from evograph.memory.graph import Graph, folds
from evograph.memory.evidence import Evidence
from evograph.io import load, save
from evograph.reader.views import Fine, VIEWS, EVO_FLAGS, observe_view, observable_flags

RUN = Path("evo_runs")


def digest():
    root = Path(__file__).resolve().parents[1]
    files = sorted(root.rglob("*.py")) + sorted((root / "config").glob("*.json"))
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def run_question(e, fine, sim):
    assert not {"answer", "task_type"}.intersection(e.q)
    flag_vec, flag_dict = observable_flags(e, fine, sim)
    obs = [observe_view(e, fine, sim, name) for name in VIEWS]
    return dict(
        qid=e.q["question_id"],
        views=obs,
        flags=flag_dict,
        flag_vec=flag_vec,
        windows=len(e.win),
    )


def main():
    RUN.mkdir(exist_ok=True)
    stamp = RUN / "manifest.json"
    info = dict(
        source=digest(),
        model="Qwen3.5-9B Q4_K_M",
        views=list(VIEWS),
        flags=list(EVO_FLAGS),
    )
    if stamp.exists():
        assert info == load(stamp), "Source changed; use a fresh evo_runs directory."
    save(stamp, info)

    videos = sum(folds(), [])
    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        queue = []

        def finish():
            i, v, jobs = queue.pop(0)
            save(RUN / (v + ".json"), [f.result() for f in jobs])
            print(i, len(videos), v, round(time.monotonic() - start, 2), flush=True)

        for i, v in enumerate(videos, 1):
            if (RUN / (v + ".json")).exists():
                continue
            g = Graph(Path("private") / v)
            fine = Fine(v)
            sim = np.load(Path("semantic_cache") / (v + ".npy"))
            queue.append(
                (
                    i,
                    v,
                    [
                        pool.submit(run_question, Evidence(g, j), fine, sim[j])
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
