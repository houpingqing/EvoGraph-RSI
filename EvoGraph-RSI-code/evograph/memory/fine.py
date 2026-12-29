"""Fine layer of the hierarchical video memory (question-blind) plus local bursts.

Stage 1  keyframe pass: one streaming pass over the key frames of each video. For each of
         FINE uniformly spaced target times we keep the nearest decoded key frame.
Stage 2  CLIP ViT-L/14@336 features for every fine node (same padding as prepare.py, so the
         stored question/option text features of the coarse index remain comparable).
Stage 3  local burst: for every question the agent locates the most relevant moment on the
         fine layer (label-free, views.burst_center) and decodes BURST frames at 2 s spacing
         around it.  This is the "dense re-watch" tool.

Nothing here reads reference answers or task types.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image

FINE = 256
BURST = 16
SPACING = 2.0
SIZE = (384, 216)
ROOT = Path("private_fine")


def keyframe_layer(path):
    """Single streaming pass over key frames. Returns duration, times and PIL images."""
    with av.open(str(path)) as src:
        st = src.streams.video[0]
        st.codec_context.skip_frame = "NONKEY"
        st.thread_type = "AUTO"
        seconds = float(
            st.duration * st.time_base if st.duration else src.duration / av.time_base
        )
        start = int(st.start_time or 0)
        targets = (np.arange(FINE) + 0.5) * seconds / FINE
        best_t = np.full(FINE, np.inf)
        best_d = np.full(FINE, np.inf)
        pics = [None] * FINE
        for f in src.decode(st):
            t = float((f.pts - start) * st.time_base)
            d = np.abs(targets - t)
            better = np.where(d < best_d)[0]
            if len(better):
                img = f.reformat(
                    width=SIZE[0], height=SIZE[1], format="rgb24"
                ).to_image()
                for i in better:
                    best_d[i], best_t[i], pics[i] = d[i], t, img
            if t > targets[-1] + 30:
                break
    assert all(p is not None for p in pics)
    return seconds, best_t.round(3).tolist(), pics


def dense_window(path, center, seconds):
    """Accurate decoding (seek to previous key frame, decode forward) around one moment."""
    half = SPACING * (BURST - 1) / 2
    lo = min(max(0.0, center - half), max(0.0, seconds - 2 * half - 1))
    targets = lo + SPACING * np.arange(BURST)
    out_t, out_p = [], []
    with av.open(str(path)) as src:
        st = src.streams.video[0]
        st.thread_type = "AUTO"
        start = int(st.start_time or 0)
        src.seek(
            start + int(max(0.0, targets[0] - 0.5) / st.time_base),
            stream=st,
            backward=True,
        )
        k = 0
        last = None
        for f in src.decode(st):
            t = float((f.pts - start) * st.time_base)
            last = (t, f)
            while k < BURST and t >= targets[k]:
                out_t.append(round(t, 3))
                out_p.append(
                    f.reformat(width=SIZE[0], height=SIZE[1], format="rgb24").to_image()
                )
                k += 1
            if k >= BURST:
                break
        while k < BURST and last is not None:  # end of stream: repeat the final frame
            out_t.append(round(last[0], 3))
            out_p.append(
                last[1]
                .reformat(width=SIZE[0], height=SIZE[1], format="rgb24")
                .to_image()
            )
            k += 1
    return out_t, out_p


def clip_encoder(name):
    import torch
    from transformers import CLIPModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        CLIPModel.from_pretrained(
            name, dtype=torch.float16 if device == "cuda" else torch.float32
        )
        .eval()
        .to(device)
    )
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    sd = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    @torch.inference_mode()
    def encode(pics):
        out = []
        for s in range(0, len(pics), 16):
            chunk = pics[s : s + 16]
            arr = np.full((len(chunk), 336, 336, 3), 127, np.uint8)
            arr[:, 73:263] = np.stack(
                [np.asarray(p.resize((336, 190), Image.BICUBIC)) for p in chunk]
            )
            x = torch.from_numpy((arr.astype(np.float32) / 255 - mean) / sd).permute(
                0, 3, 1, 2
            )
            f = model.get_image_features(pixel_values=x.to(device, model.dtype))
            if not torch.is_tensor(f):
                f = f.pooler_output
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    return encode


def videos():
    from evograph.memory.graph import folds

    return sum(folds(), [])


def stage_layer(args):
    vids = [v for v in videos() if not (ROOT / v / "layer.json").exists()]
    encode = clip_encoder(args.clip)
    start = time.monotonic()

    def load(v):
        return v, keyframe_layer(Path(args.videos) / (v + ".mp4"))

    with ThreadPoolExecutor(args.workers) as pool:
        for n, (v, (seconds, times, pics)) in enumerate(pool.map(load, vids), 1):
            folder = ROOT / v
            folder.mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(pics):
                p.save(folder / f"f{i}.jpg", quality=88)
            np.save(folder / "visual.npy", encode(pics).astype(np.float16))
            tmp = folder / "layer.tmp"
            tmp.write_text(json.dumps(dict(seconds=seconds, times=times)))
            tmp.replace(folder / "layer.json")
            print(
                "layer", n, len(vids), v, round(time.monotonic() - start, 1), flush=True
            )


def stage_burst(args):
    from evograph.memory.graph import Graph
    from evograph.reader.views import Fine, burst_center

    vids = [v for v in videos() if not (ROOT / v / "burst.json").exists()]
    start = time.monotonic()

    def work(v):
        g = Graph(Path("private") / v)
        fine = Fine(v)
        sim = np.load(Path("semantic_cache") / (v + ".npy"))
        record = {}
        for j in range(len(g.questions)):
            c = burst_center(g, fine, j, sim[j])
            times, pics = dense_window(
                Path(args.videos) / (v + ".mp4"), c, fine.seconds
            )
            for k, p in enumerate(pics):
                p.save(ROOT / v / f"b{j}_{k}.jpg", quality=88)
            record[str(j)] = dict(center=round(float(c), 3), times=times)
        tmp = ROOT / v / "burst.tmp"
        tmp.write_text(json.dumps(record))
        tmp.replace(ROOT / v / "burst.json")
        return v

    with ThreadPoolExecutor(args.workers) as pool:
        for n, v in enumerate(pool.map(work, vids), 1):
            print(
                "burst", n, len(vids), v, round(time.monotonic() - start, 1), flush=True
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", default=os.getenv("MME_VIDEOS"))
    p.add_argument(
        "--clip", default=os.getenv("CLIP_DIR", "openai/clip-vit-large-patch14-336")
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--stage", choices=["layer", "burst", "all"], default="all")
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.stage in ("layer", "all"):
        stage_layer(args)
    if args.stage in ("burst", "all"):
        stage_burst(args)


if __name__ == "__main__":
    main()
