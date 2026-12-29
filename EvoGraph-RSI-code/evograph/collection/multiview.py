"""Collect 5 high-leverage EvoGraph-RSI 2.0 live views across all 300 Video-MME Long videos.

Views (atomic per-video checkpoints in evo_runs_v2/, recording exact prob, prompt_tokens, latency_ms):
  18  opt4_fine9_fwd     2,086 tok exact budget — completes 2x2 (fixed/opt4 x fwd/rev) decoupling matrix
  19  dual2x2_fixed_fwd  2 native 1152x648 2x2 HD grids (576x324/frame), ~3,036 tok, coarse novelty fwd
  20  dual2x2_opt4_fwd   2 native 1152x648 2x2 HD grids (576x324/frame), ~3,036 tok, opt4 fine fwd
  21  dual2x2_opt4_rev   2 native 1152x648 2x2 HD grids (576x324/frame), ~3,036 tok, opt4 fine rev
  22  mi8_opt4_rev       8 native separate frames (M-RoPE), ~9,200 tok, opt4 fine rev

Nothing here consults ground-truth answers or benchmark task types.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("READER_URL", "http://127.0.0.1:18109/v1/chat/completions")
os.environ.setdefault("READER_NAME", "qwen35-9b-q4km")

from evograph.memory.graph import Graph, folds
from evograph.memory.evidence import Evidence, stamp
from evograph.reader.client import answer, sampler
from evograph.io import load, save
from evograph.reader.views import (
    Fine,
    REVIEW_TOKENS,
    coarse_fixed_frames,
    opt4_balanced_frames_and_text,
    payload as mosaic_payload,
)

V2_VIEWS = (
    "opt4_fine9_fwd",
    "dual2x2_fixed_fwd",
    "dual2x2_opt4_fwd",
    "dual2x2_opt4_rev",
    "mi8_opt4_rev",
)
RUN_V2 = Path("evo_runs_v2")


def encode_pil(im, quality=91):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def grid2x2_hd(paths):
    sheet = Image.new("RGB", (1152, 648), "#222222")
    for n, p in enumerate(paths[:4]):
        with Image.open(p) as im:
            sheet.paste(ImageOps.contain(im, (574, 322)), (n % 2 * 576, n // 2 * 324))
    return encode_pil(sheet, 91)


def select8(paths, times):
    if len(paths) > 8:
        keep = [0, 1, 2, 3, 4, 5, 6, 8]
        return [paths[i] for i in keep], [times[i] for i in keep]
    return list(paths), list(times)


def observe_opt4_fwd(e, o_paths, o_times, o_ids, o_exc):
    t0 = time.monotonic()
    p, n = mosaic_payload(e, o_paths, o_times, o_exc, False, 9)
    r = answer(p)
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    assert r["tokens"] == REVIEW_TOKENS, (e.q["question_id"], r["tokens"])
    return dict(
        prob=r["prob"],
        tokens=int(r["tokens"]),
        latency_ms=ms,
        ids=list(o_ids),
        times=[round(float(x), 2) for x in o_times],
        windows=[round(float(x[0]), 2) for x in o_exc[:n]],
    )


def observe_dual2x2(e, paths, times, ids, excerpts, reverse=False):
    t0 = time.monotonic()
    p8, t8 = select8(paths, times)
    q = e.q
    order = list(range(3, -1, -1)) if reverse else list(range(4))
    options = "\n".join(
        f"{'ABCD'[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    dates1 = ", ".join(f"{i + 1}: {stamp(t8[i])}" for i in range(4))
    dates2 = ", ".join(f"{i + 1}: {stamp(t8[i])}" for i in range(4, len(t8)))
    kept = sorted(excerpts[:11])
    lines = [f"{stamp(t)} | {s}" for t, s in kept]
    text = (
        f"Image 1 is a 2x2 grid of frames 1-4 ({dates1}); Image 2 is a 2x2 grid of frames 5-8 ({dates2}), "
        "left-to-right, top-to-bottom.\n"
        + "\n".join(lines)
        + f"\n\nQuestion: {q['question']}\n{options}\nAnswer with only one letter A, B, C or D."
    )
    content = [
        dict(type="image_url", image_url=dict(url=grid2x2_hd(p8[:4]))),
        dict(type="image_url", image_url=dict(url=grid2x2_hd(p8[4:8]))),
        dict(type="text", text=text),
    ]
    r = answer(sampler(content))
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    prob = r["prob"][::-1] if reverse else r["prob"]
    return dict(
        prob=prob,
        tokens=int(r["tokens"]),
        latency_ms=ms,
        ids=list(ids),
        times=[round(float(x), 2) for x in t8],
        windows=[round(float(x[0]), 2) for x in kept],
    )


def observe_mi8(e, paths, times, ids, excerpts, reverse=False):
    t0 = time.monotonic()
    p8, t8 = select8(paths, times)
    q = e.q
    order = list(range(3, -1, -1)) if reverse else list(range(4))
    options = "\n".join(
        f"{'ABCD'[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    dates = ", ".join(f"Frame {i + 1}: {stamp(t)}" for i, t in enumerate(t8))
    kept = sorted(excerpts[:11])
    lines = [f"{stamp(t)} | {s}" for t, s in kept]
    text = (
        f"You are given {len(p8)} chronological video frames ({dates}) and relevant timestamped subtitles.\n"
        + "\n".join(lines)
        + f"\n\nQuestion: {q['question']}\n{options}\nAnswer with only one letter A, B, C or D."
    )
    content = []
    for p in p8:
        with Image.open(p) as im:
            content.append(
                dict(type="image_url", image_url=dict(url=encode_pil(im, 90)))
            )
    content.append(dict(type="text", text=text))
    r = answer(sampler(content))
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    prob = r["prob"][::-1] if reverse else r["prob"]
    return dict(
        prob=prob,
        tokens=int(r["tokens"]),
        latency_ms=ms,
        ids=list(ids),
        times=[round(float(x), 2) for x in t8],
        windows=[round(float(x[0]), 2) for x in kept],
    )


def digest():
    root = Path(__file__).resolve().parents[1]
    files = sorted(root.rglob("*.py")) + sorted((root / "config").glob("*.json"))
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def run_question(e, fine, sim):
    assert not {"answer", "task_type"}.intersection(e.q)
    o_paths, o_times, o_ids, o_exc = opt4_balanced_frames_and_text(e, fine, sim)
    f_paths, f_times, f_ids = coarse_fixed_frames(e)
    f_exc = [tuple(x) for x in e.plans["novel"]["excerpts"]]
    return dict(
        qid=e.q["question_id"],
        views=[
            observe_opt4_fwd(e, o_paths, o_times, o_ids, o_exc),
            observe_dual2x2(e, f_paths, f_times, f_ids, f_exc, False),
            observe_dual2x2(e, o_paths, o_times, o_ids, o_exc, False),
            observe_dual2x2(e, o_paths, o_times, o_ids, o_exc, True),
            observe_mi8(e, o_paths, o_times, o_ids, o_exc, True),
        ],
    )


def main():
    RUN_V2.mkdir(exist_ok=True)
    stamp_path = RUN_V2 / "manifest.json"
    info = dict(source=digest(), model="Qwen3.5-9B Q4_K_M", views=list(V2_VIEWS))
    if stamp_path.exists():
        assert info == load(stamp_path), (
            "Source changed; remove or use fresh evo_runs_v2."
        )
    save(stamp_path, info)

    videos = sum(folds(), [])
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        queue = []

        def finish():
            i, v, jobs = queue.pop(0)
            save(RUN_V2 / (v + ".json"), [f.result() for f in jobs])
            if i % 10 == 0 or i <= 5 or i == len(videos):
                print(
                    f"{i}/{len(videos)} {v} elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )

        for i, v in enumerate(videos, 1):
            if (RUN_V2 / (v + ".json")).exists():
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
            if len(queue) >= 4:
                finish()
        while queue:
            finish()
    print(f"ALL DONE in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
