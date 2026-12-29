"""Video-MME long -> question-blind visual nodes, timestamped text and query embeddings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
from pathlib import Path
import re
import zipfile

import av
import numpy as np
import pyarrow.parquet as pq

CACHE = Path("private")
N = 48


def cues(text):
    for chunk in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s+-->[^\n]+\n(.*)", chunk, re.S)
        if m:
            h, mi, s, ms, phrase = m.groups()
            yield (
                3600 * int(h) + 60 * int(mi) + int(s) + float("0." + ms),
                " ".join(html.unescape(re.sub("<[^>]+>", "", phrase)).split()),
            )


def frames(path):
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        seconds = float(
            stream.duration * stream.time_base
            if stream.duration
            else src.duration / av.time_base
        )
        start = int(stream.start_time or 0)
        times, pictures = [], []
        for target in (np.arange(N) + 0.5) * seconds / N:
            src.seek(
                start + int(target / stream.time_base), stream=stream, backward=True
            )
            frame = next(src.decode(stream))
            times.append(round(float((frame.pts - start) * stream.time_base), 3))
            pictures.append(
                frame.reformat(width=336, height=190, format="rgb24").to_image()
            )
    return seconds, times, pictures


def split(rows):
    rng = np.random.default_rng(20261219)
    vids = sorted(set(q["videoID"] for q in rows))
    rng.shuffle(vids)
    return {"develop": vids[:60], "gate": vids[60:100], "audit": vids[100:]}


def encode(args):
    import torch
    from transformers import CLIPModel, CLIPTokenizer

    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(
        args.clip, dtype=torch.float16 if device == "cuda" else torch.float32
    )
    model.eval().to(device)
    tokenizer = CLIPTokenizer.from_pretrained(args.clip)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    sd = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def norm(x):
        if not torch.is_tensor(x):
            x = x.pooler_output
        return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def get(pics, questions):
        # Keep the whole frame, pad vertically rather than cropping side content.
        images = np.full((N, 336, 336, 3), 127, np.uint8)
        images[:, 73:263] = np.stack([np.asarray(im) for im in pics])
        x = torch.from_numpy((images.astype(np.float32) / 255 - mean) / sd).permute(
            0, 3, 1, 2
        )
        visual = np.concatenate(
            [
                norm(model.get_image_features(pixel_values=b.to(device, model.dtype)))
                for b in x.split(12)
            ]
        )
        prompts = [
            s
            for q in questions
            for s in [q["question"]]
            + [q["question"] + " " + o[3:] for o in q["options"]]
        ]
        tokens = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(device)
        return visual, norm(model.get_text_features(**tokens)).reshape(
            len(questions), 5, -1
        )

    return get


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=os.getenv("MME_DATA"),
        required=not os.getenv("MME_DATA"),
    )
    parser.add_argument(
        "--videos",
        type=Path,
        default=os.getenv("MME_VIDEOS"),
        required=not os.getenv("MME_VIDEOS"),
    )
    parser.add_argument(
        "--clip", default=os.getenv("CLIP_DIR", "openai/clip-vit-large-patch14-336")
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    rows = [
        r
        for r in pq.read_table(args.data / "test-00000-of-00001.parquet").to_pylist()
        if r["duration"] == "long"
    ]
    splits = split(rows)
    vids = sum(splits.values(), [])
    assert len(vids) == 300 and len(rows) == 900
    assert all(sum(r["videoID"] == v for r in rows) == 3 for v in vids)
    with zipfile.ZipFile(args.data / "subtitle.zip") as z:
        subtitles = {
            Path(f).stem: list(cues(z.read(f).decode("utf-8-sig", errors="replace")))
            for f in z.namelist()
            if f.endswith(".srt")
        }
    (CACHE / "split.json").write_text(json.dumps(splits))
    for row in rows:
        del row["answer"], row["task_type"]
    get = encode(args)
    todo = [v for v in vids if not (CACHE / v / "index.json").exists()]

    def load(v):
        return frames(args.videos / (v + ".mp4"))

    with ThreadPoolExecutor(args.workers) as pool:
        pending = {}
        for k, v in enumerate(todo):
            for i in range(k, min(k + args.workers, len(todo))):
                if i not in pending:
                    pending[i] = pool.submit(load, todo[i])
            try:
                secs, times, pics = pending.pop(k).result()
            except Exception as exc:
                print("DECODE ERROR", v, repr(exc), flush=True)
                continue
            qs = [r for r in rows if r["videoID"] == v]
            visual, language = get(pics, qs)
            folder = CACHE / v
            folder.mkdir(exist_ok=True)
            for i, pic in enumerate(pics):
                pic.save(folder / f"{i}.jpg", quality=90)
            np.savez(folder / "clip.npz", visual=visual, language=language)
            index = dict(
                seconds=secs, times=times, cues=subtitles.get(v, []), questions=qs
            )
            (folder / "index.tmp").write_text(json.dumps(index))
            (folder / "index.tmp").replace(folder / "index.json")
            print(
                k + 1,
                len(todo),
                v,
                round(secs),
                len(index["cues"]),
                visual.shape,
                flush=True,
            )


if __name__ == "__main__":
    main()
