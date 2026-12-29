"""Collect 4 native-HD (1152x648) multi-scale views across all 300 Video-MME Long videos.

Every view uses the EXACT same 2,086 prompt tokens as evo_runs/ (zero extra token cost,
eliminating downscale-then-upscale blur under --image-min-tokens 1024):
  12  opt4_hd_fwd     4-option balanced fine 9-frame (1152x648 HD) + 4-opt semantic text, fwd
  13  opt4_hd_rev     4-option balanced fine 9-frame (1152x648 HD) + 4-opt semantic text, rev
  14  fixed_hd_fwd    Coarse novelty 9-frame (1152x648 HD) + near-frame lexical text, fwd
  15  burst16_hd_rev  Local 2s dense 16-frame (1152x648 HD) + BGE-M3 semantic text, rev
"""

import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

from evograph.memory.graph import Graph, folds
from evograph.memory.evidence import Evidence, stamp
from evograph.reader.tokens import tokenize
from evograph.reader.client import answer, sampler
from evograph.io import load, save
from evograph.reader.views import (
    Fine,
    TEXT_BUDGET,
    REVIEW_TOKENS,
    WORD,
    burst_frames,
    coarse_fixed_frames,
    opt4_balanced_frames_and_text,
    sem_text,
)

HD_VIEWS = ("opt4_hd_fwd", "opt4_hd_rev", "fixed_hd_fwd", "burst16_hd_rev")
RUN_HD = Path("evo_runs_hd")


def hd_sheet(paths, k):
    cols = {4: 2, 9: 3, 16: 4}[k]
    W, H = 1152, 648
    w, h = W // cols, H // cols
    img = Image.new("RGB", (W, H), "#222222")
    for n, p in enumerate(paths):
        with Image.open(p) as im:
            img.paste(
                ImageOps.contain(im, (w - 2, h - 2)),
                (n % cols * w + 1, n // cols * h + 1),
            )
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def hd_payload(e, paths, times, excerpts, reverse, k):
    q = e.q
    order = list(range(3, -1, -1)) if reverse else list(range(4))
    options = "\n".join(
        f"{'ABCD'[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    dates = ", ".join(stamp(t) for t in times)
    head = (
        "Choose the most accurate answer using the video evidence. "
        + WORD[k]
        + " frames in chronological row-major order at "
        + dates
        + ". Subtitle timestamps can differ from frame timestamps.\n\nQuestion: "
        + q["question"]
        + "\n"
    )
    tail = (
        "\n"
        + options
        + "\nIgnore padding after the label PAD. Answer with only A, B, C or D.\nPAD:\n"
    )
    lines = [f"{stamp(t)} | {s}" for t, s in excerpts]
    while True:
        text = head + "\n".join(lines) + tail
        if tokenize(text + "\nEnd padding.") <= TEXT_BUDGET - 16:
            break
        if not lines:
            raise ValueError("Question exceeds common token budget")
        lines.pop()
    stem, end = text + " padding", "\nEnd padding."
    for filler in (" x", " ~", " 1"):
        num = max(1, TEXT_BUDGET - tokenize(stem + end))
        txt = stem + filler * num + end
        num += TEXT_BUDGET - tokenize(txt)
        txt = stem + filler * num + end
        if tokenize(txt) == TEXT_BUDGET:
            text = txt
            break
    else:
        raise ValueError(("Text-token alignment failed", q["question_id"]))
    return sampler(
        [
            dict(type="image_url", image_url=dict(url=hd_sheet(paths, k))),
            dict(type="text", text=text),
        ]
    ), len(lines)


def observe_hd(e, fine, sim, name):
    if name in ("opt4_hd_fwd", "opt4_hd_rev"):
        paths, times, ids, excerpts = opt4_balanced_frames_and_text(e, fine, sim)
        rev, k = name.endswith("_rev"), 9
    elif name == "fixed_hd_fwd":
        paths, times, ids = coarse_fixed_frames(e)
        excerpts = [tuple(x) for x in e.plans["novel"]["excerpts"]]
        rev, k = False, 9
    elif name == "burst16_hd_rev":
        paths, times, ids = burst_frames(fine, e.j, 16)
        excerpts = sem_text(e, sim, times)
        rev, k = True, 16
    else:
        raise KeyError(name)
    p, n = hd_payload(e, paths, times, excerpts, rev, k)
    r = answer(p)
    prob = r["prob"][::-1] if rev else r["prob"]
    assert r["tokens"] == REVIEW_TOKENS, (name, r["tokens"])
    return dict(
        prob=prob,
        tokens=r["tokens"],
        ids=ids,
        times=[round(x, 2) for x in times],
        windows=[round(float(x[0]), 2) for x in excerpts[:n]],
    )


def digest():
    root = Path(__file__).resolve().parents[1]
    files = sorted(root.rglob("*.py")) + sorted((root / "config").glob("*.json"))
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def run_question(e, fine, sim):
    assert not {"answer", "task_type"}.intersection(e.q)
    return dict(
        qid=e.q["question_id"], views=[observe_hd(e, fine, sim, n) for n in HD_VIEWS]
    )


def main():
    RUN_HD.mkdir(exist_ok=True)
    stamp_path = RUN_HD / "manifest.json"
    info = dict(source=digest(), model="Qwen3.5-9B Q4_K_M", views=list(HD_VIEWS))
    if stamp_path.exists():
        assert info == load(stamp_path), (
            "Source changed; use a fresh evo_runs_hd directory."
        )
    save(stamp_path, info)

    videos = sum(folds(), [])
    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        queue = []

        def finish():
            i, v, jobs = queue.pop(0)
            save(RUN_HD / (v + ".json"), [f.result() for f in jobs])
            print(i, len(videos), v, round(time.monotonic() - start, 2), flush=True)

        for i, v in enumerate(videos, 1):
            if (RUN_HD / (v + ".json")).exists():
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
