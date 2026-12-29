"""Build question-blind hierarchical video memory + CLIP + BGE-M3 semantic caches for external zero-shot benchmarks:
  1. Video-MME Short (300 videos, 900 Qs) + Medium (300 videos, 900 Qs) -> ext_mme_sm/
  2. LongVideoBench 3600s Long Tier (188 videos, 564 Qs)                -> ext_lvb3600/

Nothing here leaks answers or trains any parameters; every index is built purely from raw mp4 + subtitles + questions.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
from pathlib import Path
import re
import time
import zipfile

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from evograph.memory.graph import Graph
from evograph.memory.evidence import windows

COARSE_N = 48
COARSE_SIZE = (336, 190)
FINE_SIZE = (384, 216)


def parse_srt_cues(text):
    out = []
    for chunk in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s+-->[^\n]+\n(.*)", chunk, re.S)
        if m:
            h, mi, s, ms, phrase = m.groups()
            t = 3600 * int(h) + 60 * int(mi) + int(s) + float("0." + ms)
            clean = " ".join(html.unescape(re.sub("<[^>]+>", "", phrase)).split())
            if clean:
                out.append((t, clean))
    return out


def parse_lvb_ts(s):
    # Format: "HH:MM:SS.mmm" or float
    if isinstance(s, (int, float)):
        return float(s)
    m = re.match(r"(\d+):(\d+):(\d+(?:\.\d+)?)", str(s).strip())
    if m:
        return 3600 * int(m.group(1)) + 60 * int(m.group(2)) + float(m.group(3))
    return 0.0


def parse_lvb_sub(path, offset=0.0):
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for item in raw:
        t = parse_lvb_ts(item.get("start", 0.0)) + float(offset or 0.0)
        line = " ".join(str(item.get("line", "")).split())
        if line:
            out.append((max(0.0, t), line))
    return out


def decode_coarse_and_fine(video_path, fine_target_n):
    """Single-pass / fast-seek decode producing coarse (48 @ 336x190) and fine (M @ 384x216) frames."""
    with av.open(str(video_path)) as src:
        st = src.streams.video[0]
        st.thread_type = "AUTO"
        seconds = float(
            st.duration * st.time_base if st.duration else src.duration / av.time_base
        )
        start = int(st.start_time or 0)
        if seconds <= 0:
            seconds = 60.0

        # Choose fine count based on duration
        if seconds < 180:
            m_fine = min(96, fine_target_n)
            use_nonkey = False
        elif seconds < 600:
            m_fine = min(192, fine_target_n)
            use_nonkey = True
        else:
            m_fine = fine_target_n
            use_nonkey = True

        # Pass 1: fine layer
        if use_nonkey:
            st.codec_context.skip_frame = "NONKEY"
            targets = (np.arange(m_fine) + 0.5) * seconds / m_fine
            best_t = np.full(m_fine, np.inf)
            best_d = np.full(m_fine, np.inf)
            fine_pics = [None] * m_fine
            for f in src.decode(st):
                if f.pts is None:
                    continue
                t = float((f.pts - start) * st.time_base)
                d = np.abs(targets - t)
                better = np.where(d < best_d)[0]
                if len(better):
                    img = f.reformat(
                        width=FINE_SIZE[0], height=FINE_SIZE[1], format="rgb24"
                    ).to_image()
                    for idx in better:
                        best_d[idx], best_t[idx], fine_pics[idx] = d[idx], t, img
                if t > targets[-1] + 30:
                    break
            # Fill any missing slots from nearest populated slot
            valid = [i for i, p in enumerate(fine_pics) if p is not None]
            if not valid:
                use_nonkey = False
            else:
                for i in range(m_fine):
                    if fine_pics[i] is None:
                        near = min(valid, key=lambda j: abs(j - i))
                        fine_pics[i] = fine_pics[near]
                        best_t[i] = best_t[near]
                fine_times = best_t.round(3).tolist()

        if not use_nonkey:
            st.codec_context.skip_frame = "DEFAULT"
            targets = (np.arange(m_fine) + 0.5) * seconds / m_fine
            fine_times, fine_pics = [], []
            for target in targets:
                src.seek(
                    start + int(max(0.0, target) / st.time_base),
                    stream=st,
                    backward=True,
                )
                got = None
                for f in src.decode(st):
                    got = f
                    break
                if got is not None:
                    t = float(
                        ((got.pts if got.pts is not None else start) - start)
                        * st.time_base
                    )
                    fine_times.append(round(max(0.0, t), 3))
                    fine_pics.append(
                        got.reformat(
                            width=FINE_SIZE[0], height=FINE_SIZE[1], format="rgb24"
                        ).to_image()
                    )
            while len(fine_pics) < m_fine and fine_pics:
                fine_times.append(fine_times[-1])
                fine_pics.append(fine_pics[-1])

        # Derive coarse 48 directly by nearest-time resampling from fine_pics (or seek if needed)
        c_targets = (np.arange(COARSE_N) + 0.5) * seconds / COARSE_N
        ft_arr = np.array(fine_times, dtype=float)
        coarse_times, coarse_pics = [], []
        for ct in c_targets:
            idx = int(np.argmin(np.abs(ft_arr - ct)))
            coarse_times.append(fine_times[idx])
            coarse_pics.append(fine_pics[idx].resize(COARSE_SIZE, Image.BICUBIC))

    return seconds, coarse_times, coarse_pics, fine_times, fine_pics


class Encoders:
    def __init__(self, clip_path, bge_path):
        import torch
        from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.clip = (
            CLIPModel.from_pretrained(clip_path, dtype=dtype).eval().to(self.device)
        )
        self.clip_tok = CLIPTokenizer.from_pretrained(clip_path)
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self.sd = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        self.bge = (
            AutoModel.from_pretrained(bge_path, dtype=dtype).eval().to(self.device)
        )
        self.bge_tok = AutoTokenizer.from_pretrained(bge_path)

    def _norm(self, x):
        if not self.torch.is_tensor(x):
            x = x.pooler_output
        return self.torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    def clip_images(self, pics):
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(pics), 16):
                chunk = pics[s : s + 16]
                arr = np.full((len(chunk), 336, 336, 3), 127, np.uint8)
                arr[:, 73:263] = np.stack(
                    [np.asarray(p.resize((336, 190), Image.BICUBIC)) for p in chunk]
                )
                x = self.torch.from_numpy(
                    (arr.astype(np.float32) / 255.0 - self.mean) / self.sd
                ).permute(0, 3, 1, 2)
                f = self.clip.get_image_features(
                    pixel_values=x.to(self.device, self.clip.dtype)
                )
                out.append(self._norm(f))
        return np.concatenate(out).astype(np.float32)

    def clip_texts(self, prompts):
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(prompts), 32):
                tok = self.clip_tok(
                    prompts[s : s + 32],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                ).to(self.device)
                out.append(self._norm(self.clip.get_text_features(**tok)))
        return np.concatenate(out).astype(np.float32)

    def bge_embed(self, texts):
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(texts), 48):
                batch = self.bge_tok(
                    texts[s : s + 48],
                    padding=True,
                    max_length=192,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                x = self.bge(**batch).last_hidden_state[:, 0].float()
                out.append(self.torch.nn.functional.normalize(x, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def build_mme_sm(enc, root, workers=4):
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        r
        for r in pq.read_table(
            (
                Path(os.getenv("MME_DATA", "data/VideoMME"))
                / "test-00000-of-00001.parquet"
            )
        ).to_pylist()
        if r["duration"] in ("short", "medium")
    ]
    by_vid = {}
    for r in rows:
        by_vid.setdefault(r["videoID"], []).append(r)
    vids = sorted(by_vid.keys())
    with zipfile.ZipFile(
        (Path(os.getenv("MME_DATA", "data/VideoMME")) / "subtitle.zip")
    ) as zf:
        subs = {
            Path(f).stem: parse_srt_cues(
                zf.read(f).decode("utf-8-sig", errors="replace")
            )
            for f in zf.namelist()
            if f.endswith(".srt")
        }
    vdir = Path((Path(os.getenv("MME_VIDEOS", "data/videos")) / ""))
    todo = [v for v in vids if not (root / v / "done.ok").exists()]
    print(f"[MME Short+Med] total={len(vids)} todo={len(todo)}", flush=True)
    t0 = time.monotonic()

    def load(v):
        return decode_coarse_and_fine(vdir / f"{v}.mp4", 192)

    with ThreadPoolExecutor(workers) as pool:
        pending = {}
        for k, v in enumerate(todo):
            for i in range(k, min(k + workers, len(todo))):
                if i not in pending:
                    pending[i] = pool.submit(load, todo[i])
            secs, c_times, c_pics, f_times, f_pics = pending.pop(k).result()
            qs = []
            for r in by_vid[v]:
                q = dict(r)
                q.pop("answer", None)
                q.pop("task_type", None)
                qs.append(q)
            folder = root / v
            folder.mkdir(exist_ok=True)
            for i, p in enumerate(c_pics):
                p.save(folder / f"{i}.jpg", quality=90)
            for i, p in enumerate(f_pics):
                p.save(folder / f"f{i}.jpg", quality=88)
            c_vis = enc.clip_images(c_pics)
            f_vis = enc.clip_images(f_pics)
            prompts = [
                s
                for q in qs
                for s in [q["question"]]
                + [q["question"] + " " + o[3:] for o in q["options"]]
            ]
            lang = enc.clip_texts(prompts).reshape(len(qs), 5, -1)
            np.savez(folder / "clip.npz", visual=c_vis, language=lang)
            np.save(folder / "visual.npy", f_vis)
            index = dict(
                seconds=secs, times=c_times, cues=subs.get(v, []), questions=qs
            )
            (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
            (folder / "layer.json").write_text(
                json.dumps(dict(seconds=secs, times=f_times)), encoding="utf-8"
            )
            # Build BGE-M3 semantic similarity cache
            g = Graph(folder)
            wlist = [s for _, s, _ in windows(g)]
            q_texts = [
                q["question"] + extra
                for q in qs
                for extra in [""] + [" " + s[3:] for s in q["options"]]
            ]
            if wlist:
                qx = enc.bge_embed(q_texts).reshape(len(qs), 5, -1)
                wx = enc.bge_embed(wlist)
                sim = np.einsum("qcd,wd->qcw", qx, wx).astype(np.float32)
            else:
                sim = np.zeros((len(qs), 5, 0), dtype=np.float32)
            np.save(folder / "sem.npy", sim)
            (folder / "done.ok").write_text("ok")
            if (k + 1) % 25 == 0 or (k + 1) == len(todo):
                print(
                    f"[MME SM] {k + 1}/{len(todo)} {v} dur={secs:.0f}s elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )


def build_lvb3600(enc, root, workers=4):
    root.mkdir(parents=True, exist_ok=True)
    lvb = json.loads(
        Path(
            (Path(os.getenv("LVB_DATA", "data/LongVideoBench")) / "lvb_val.json")
        ).read_text(encoding="utf-8")
    )
    items = [x for x in lvb if x["duration_group"] == 3600]
    by_vid = {}
    for x in items:
        by_vid.setdefault(x["video_id"], []).append(x)
    vids = sorted(by_vid.keys())
    vdir = Path((Path(os.getenv("LVB_DATA", "data/LongVideoBench")) / "videos"))
    sdir = Path((Path(os.getenv("LVB_DATA", "data/LongVideoBench")) / "subtitles"))
    todo = [v for v in vids if not (root / v / "done.ok").exists()]
    print(
        f"[LVB 3600s] total={len(vids)} vids ({len(items)} Qs) todo={len(todo)}",
        flush=True,
    )
    t0 = time.monotonic()

    def load(v):
        vp = by_vid[v][0]["video_path"]
        return decode_coarse_and_fine(vdir / vp, 256)

    with ThreadPoolExecutor(workers) as pool:
        pending = {}
        for k, v in enumerate(todo):
            for i in range(k, min(k + workers, len(todo))):
                if i not in pending:
                    pending[i] = pool.submit(load, todo[i])
            secs, c_times, c_pics, f_times, f_pics = pending.pop(k).result()
            raw_qs = by_vid[v]
            sub_p = sdir / str(raw_qs[0].get("subtitle_path", ""))
            offset = raw_qs[0].get("starting_timestamp_for_subtitles", 0.0)
            cues = parse_lvb_sub(sub_p, offset)
            # Standardize questions to VideoMME-compatible dict (options padded/kept as A..E)
            qs = []
            for r in raw_qs:
                cands = r["candidates"]
                opts = [f"{'ABCDE'[ci]}. {txt}" for ci, txt in enumerate(cands)]
                qs.append(
                    dict(
                        question_id=r["id"],
                        videoID=v,
                        question=r["question"],
                        options=opts,
                        num_options=len(opts),
                    )
                )
            folder = root / v
            folder.mkdir(exist_ok=True)
            for i, p in enumerate(c_pics):
                p.save(folder / f"{i}.jpg", quality=90)
            for i, p in enumerate(f_pics):
                p.save(folder / f"f{i}.jpg", quality=88)
            c_vis = enc.clip_images(c_pics)
            f_vis = enc.clip_images(f_pics)
            # Pad each question to 6 slots (1 question + up to 5 options) in CLIP language & BGE sem
            lang = np.zeros((len(qs), 6, c_vis.shape[1]), dtype=np.float32)
            for qi, q in enumerate(qs):
                prompts = [q["question"]] + [
                    q["question"] + " " + o[3:] for o in q["options"]
                ]
                embs = enc.clip_texts(prompts)
                lang[qi, : len(prompts)] = embs
            np.savez(folder / "clip.npz", visual=c_vis, language=lang)
            np.save(folder / "visual.npy", f_vis)
            index = dict(seconds=secs, times=c_times, cues=cues, questions=qs)
            (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
            (folder / "layer.json").write_text(
                json.dumps(dict(seconds=secs, times=f_times)), encoding="utf-8"
            )
            # Build BGE-M3 semantic similarity cache
            g = Graph(folder)
            wlist = [s for _, s, _ in windows(g)]
            if wlist:
                wx = enc.bge_embed(wlist)
                sim = np.zeros((len(qs), 6, len(wlist)), dtype=np.float32)
                for qi, q in enumerate(qs):
                    q_texts = [q["question"]] + [
                        q["question"] + " " + o[3:] for o in q["options"]
                    ]
                    qx = enc.bge_embed(q_texts)
                    sim[qi, : len(q_texts)] = qx @ wx.T
            else:
                sim = np.zeros((len(qs), 6, 0), dtype=np.float32)
            np.save(folder / "sem.npy", sim)
            (folder / "done.ok").write_text("ok")
            if (k + 1) % 20 == 0 or (k + 1) == len(todo):
                print(
                    f"[LVB 3600s] {k + 1}/{len(todo)} {v} dur={secs:.0f}s qs={len(qs)} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["mme_sm", "lvb", "both"], default="both")
    p.add_argument(
        "--clip", default=os.getenv("CLIP_DIR", "openai/clip-vit-large-patch14-336")
    )
    p.add_argument("--bge", default=os.getenv("BGE_DIR", "BAAI/bge-m3"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    enc = Encoders(args.clip, args.bge)
    if args.target in ("mme_sm", "both"):
        build_mme_sm(enc, Path("ext_mme_sm"), args.workers)
    if args.target in ("lvb", "both"):
        build_lvb3600(enc, Path("ext_lvb3600"), args.workers)


if __name__ == "__main__":
    main()
