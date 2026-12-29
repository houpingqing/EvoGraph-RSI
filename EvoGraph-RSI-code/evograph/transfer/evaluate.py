"""Zero-shot external generalization evaluator for EvoGraph-RSI 2.0.

Evaluates the exact FROZEN Video-MME Long-evolved harnesses (ZERO retraining, ZERO label leakage) on:
  1. LongVideoBench 3600s Long Tier (188 videos, 564 Qs, 4- and 5-way options)
  2. Video-MME Short (300 videos, 900 Qs) + Medium (300 videos, 900 Qs) -> Full 2,700-Q Video-MME!

Frozen comparators evaluated live on Qwen3.5-9B:
  - first_1read         : 1-Read coarse link graph
  - fixed_3read         : Coarse Fixed 3-Read [first, fixed_fwd, fixed_rev]
  - cross_3read         : Coarse Cross 3-Read [first, fixed_fwd, sem_rev]
  - evograph_v1_2read   : fixed_fwd + opt4_fine9_rev (EvoGraph-RSI v1)
  - evograph_v2_fast    : dual2x2_fixed_fwd + dual2x2_opt4_rev (EvoGraph-RSI 2.0-Fast, linear)
  - evograph_v2_pro     : dual2x2_fixed_fwd + mi8_opt4_rev (EvoGraph-RSI 2.0-Pro, geometric pooling)
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("READER_URL", "http://127.0.0.1:18109/v1/chat/completions")
os.environ.setdefault("READER_NAME", "qwen35-9b-q4km")

from evograph.memory.graph import Graph
from evograph.memory.evidence import Evidence, centered, stamp
from evograph.reader.client import call
from evograph.evaluation.metrics import write
from evograph.io import load, save
from evograph.reader.views import norm, z

LETTER_TO_TID = {"A": "32", "B": "33", "C": "34", "D": "35", "E": "36"}


def encode_pil(im, quality=91):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def mosaic_3x3(paths):
    img = Image.new("RGB", (768, 432), "#222222")
    for n, p in enumerate(paths[:9]):
        with Image.open(p) as im:
            img.paste(ImageOps.contain(im, (255, 143)), (n % 3 * 256, n // 3 * 144))
    return encode_pil(img, 91)


def grid2x2_hd(paths):
    sheet = Image.new("RGB", (1152, 648), "#222222")
    for n, p in enumerate(paths[:4]):
        with Image.open(p) as im:
            sheet.paste(ImageOps.contain(im, (574, 322)), (n % 2 * 576, n // 2 * 324))
    return encode_pil(sheet, 91)


def answer_k(content, k):
    letters = "ABCDE"[:k]
    t0 = time.monotonic()
    payload = dict(
        messages=[dict(role="user", content=content)],
        max_tokens=1,
        grammar=f"root ::= [{letters}]",
        logit_bias={LETTER_TO_TID[c]: 80 for c in letters},
        logprobs=True,
        top_logprobs=k,
        post_sampling_probs=True,
        samplers=["top_k"],
        top_k=k,
    )
    resp = call(payload)
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    item = resp["choices"][0]
    scores = {
        x["token"]: float(x["prob"])
        for x in item["logprobs"]["content"][0]["top_probs"]
    }
    den = sum(scores.get(c, 0.0) for c in letters)
    prob = [round(scores.get(c, 0.0) / max(1e-12, den), 6) for c in letters]
    return dict(prob=prob, tokens=int(resp["usage"]["prompt_tokens"]), latency_ms=ms)


class ExtEvidence(Evidence):
    def option_features(self, opts, query):
        import re

        sim = self.m.match[self.j, : len(opts) + 1]
        aligned = (sim[1:] - sim[1:].mean(axis=0)) * 100
        top = np.sort(aligned, axis=1)[:, -5:].mean(axis=1)
        matched = aligned[:, np.argsort(sim[0])[-10:]].mean(axis=1)
        lex, co = [], []
        for option in opts:
            terms = option - query
            lex.append(self.mass(terms) / max(1.0, len(terms) ** 0.7))
            score = [
                self.mass(terms & t) * (1 + 0.2 * self.mass(query & t))
                for _, _, t in self.win
            ]
            co.append(max(score, default=0.0) / max(1.0, len(terms) ** 0.7))
        if re.search(
            r"\b(not|except|false|incorrect|never)\b", self.q["question"].lower()
        ):
            top, matched, lex, co = [-np.asarray(v) for v in (top, matched, lex, co)]
        return (
            np.array([centered(v) for v in (top, matched, lex, co)]).T.round(6).tolist()
        )


class ExtFine:
    def __init__(self, folder):
        self.folder = Path(folder)
        info = json.loads((self.folder / "layer.json").read_text(encoding="utf-8"))
        self.seconds = float(info["seconds"])
        self.times = np.array(info["times"], dtype=float)
        self.visual = np.load(self.folder / "visual.npy").astype(np.float32)
        self.cos = self.visual @ self.visual.T
        with np.load(self.folder / "clip.npz") as f:
            self.lang = f["language"].astype(np.float32)


def optk_fine_frames_and_text(e, fine, sim, k_opts):
    vis = fine.lang[e.j, : k_opts + 1] @ fine.visual.T
    s_vis = 0.60 * z(vis[0]) + 0.25 * z(vis[1:].mean(0)) + 0.15 * z(vis[1:].max(0))
    rel = norm(s_vis)
    sim_k = sim[: k_opts + 1]
    if e.win and sim_k.shape[1] > 0:
        times_w = np.array([w[0] for w in e.win], dtype=float)
        lanes = np.argmin(abs(times_w[:, None] - e.m.times), 1)
        lex = norm([e.mass(t) for _, _, t in e.win])
        sem = (
            0.45 * norm(sim_k[0])
            + 0.35 * norm(sim_k[1:].mean(0))
            + 0.20 * norm(sim_k[1:].max(0))
        )
        strength = 0.61 * sem + 0.24 * lex + 0.15 * e.relevance[lanes]
        d = np.abs(fine.times[:, None] - times_w[None, :])
        near = np.where(d < 30, strength[None, :] * np.exp(-d / 30), 0).max(1)
        if near.max() > 0:
            rel = 0.55 * rel + 0.45 * norm(near)
    else:
        strength, times_w = np.zeros(0), np.zeros(0)

    vis_diff = np.stack([norm(v) for v in vis[1:] - vis[1:].mean(0)])
    gap = fine.seconds / 36.0
    opt_node = np.zeros((k_opts, len(fine.times)), dtype=float)
    if e.win and sim_k.shape[1] > 0:
        sem_diff = np.stack([norm(r) for r in sim_k[1:] - sim_k[1:].mean(0)])
        d = np.abs(fine.times[:, None] - times_w[None, :])
        kern = np.where(d < 30, np.exp(-d / 30), 0)
        for o in range(k_opts):
            opt_node[o] = (kern * sem_diff[o][None, :]).max(1)

    picked = []
    targets = ([-1] + list(range(k_opts)) + list(range(k_opts)))[:9]
    for opt in targets:
        s = (
            0.65 * rel
            if opt == -1
            else (0.50 * rel + 0.30 * vis_diff[opt] + 0.25 * opt_node[opt])
        )
        if picked:
            s = s - 0.25 * fine.cos[:, picked].max(1)
            close = (
                np.min(abs(fine.times[:, None] - fine.times[picked][None, :]), 1) < gap
            )
            s[close] -= 4.0
            s[picked] = -20.0
        picked.append(int(np.argmax(s)))
    ids = sorted(picked)
    paths = [fine.folder / f"f{i}.jpg" for i in ids]
    times = [float(fine.times[i]) for i in ids]

    excerpts = []
    if e.win and sim_k.shape[1] > 0:
        sem_diff = np.stack([norm(r) for r in sim_k[1:] - sim_k[1:].mean(0)])
        taken = []
        w_targets = ([-1] + list(range(k_opts)) + list(range(k_opts)) + [-1, -1])[:11]
        for opt in w_targets[: min(11, len(times_w))]:
            sc = (
                strength.copy()
                if opt == -1
                else (0.65 * strength + 0.35 * sem_diff[opt])
            )
            if taken:
                d = np.min(abs(times_w[:, None] - times_w[taken]), 1)
                sc += 0.1 * np.minimum(1, d * 8 / max(1.0, e.m.seconds))
                sc[d < 16] = -10
            k = int(sc.argmax())
            if sc[k] < -1:
                break
            taken.append(k)
        excerpts = [(e.win[k][0], e.win[k][1]) for k in taken]
    return paths, times, excerpts


def sem_coarse_frames_and_text(e, folder, sim, k_opts):
    sim_k = sim[: k_opts + 1]
    m = e.m
    node = e.relevance.copy()
    taken = []
    if e.win and sim_k.shape[1] > 0:
        times_w = np.array([w[0] for w in e.win], dtype=float)
        lanes = np.argmin(abs(times_w[:, None] - m.times), 1)
        lex = norm([e.mass(t) for _, _, t in e.win])
        sem = (
            0.45 * norm(sim_k[0])
            + 0.35 * norm(sim_k[1:].mean(0))
            + 0.20 * norm(sim_k[1:].max(0))
        )
        strength = 0.61 * sem + 0.24 * lex + 0.15 * e.relevance[lanes]
        local = np.zeros(m.n)
        np.maximum.at(local, lanes, strength)
        node = 0.55 * node + 0.45 * local
        for _ in range(min(11, len(times_w))):
            sc = strength.copy()
            if taken:
                d = np.min(abs(times_w[:, None] - times_w[taken]), 1)
                sc += 0.1 * np.minimum(1, d * 8 / max(1.0, m.seconds))
                sc[d < 16] = -10
            j = int(sc.argmax())
            if sc[j] < -1:
                break
            taken.append(j)
    picked = []
    for k in range(9):
        sc = node + 0.15 * e.time
        if picked:
            sc -= 0.21 * m.cos[:, picked].max(1) + 0.18 * np.isin(
                m.event, m.event[picked]
            )
        if k >= 2:
            sc[list(e.ref)] = -10
        sc[picked] = -20
        picked.append(int(sc.argmax()))
    ids = sorted(picked)
    return (
        [folder / f"{i}.jpg" for i in ids],
        [float(m.times[i]) for i in ids],
        [(e.win[i][0], e.win[i][1]) for i in taken],
    )


def view_mosaic(q, paths, times, excerpts, reverse=False):
    k = len(q["options"])
    order = list(range(k - 1, -1, -1)) if reverse else list(range(k))
    letters = "ABCDE"[:k]
    options = "\n".join(
        f"{letters[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    dates = ", ".join(stamp(t) for t in times)
    lines = [f"{stamp(t)} | {s}" for t, s in sorted(excerpts[:11])]
    text = (
        f"Choose the most accurate answer using the video evidence. Nine frames in chronological row-major order at {dates}. "
        f"Subtitle timestamps can differ from frame timestamps.\n\nQuestion: {q['question']}\n"
        + "\n".join(lines)
        + "\n"
        + options
        + f"\nAnswer with only one letter {', '.join(letters)}."
    )
    r = answer_k(
        [
            dict(type="image_url", image_url=dict(url=mosaic_3x3(paths))),
            dict(type="text", text=text),
        ],
        k,
    )
    if reverse:
        r["prob"] = r["prob"][::-1]
    return r


def view_dual2x2(q, paths, times, excerpts, reverse=False):
    k = len(q["options"])
    keep = [0, 1, 2, 3, 4, 5, 6, 8] if len(paths) > 8 else list(range(len(paths)))
    p8, t8 = [paths[i] for i in keep], [times[i] for i in keep]
    order = list(range(k - 1, -1, -1)) if reverse else list(range(k))
    letters = "ABCDE"[:k]
    options = "\n".join(
        f"{letters[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    d1 = ", ".join(f"{i + 1}: {stamp(t8[i])}" for i in range(min(4, len(t8))))
    d2 = ", ".join(f"{i + 1}: {stamp(t8[i])}" for i in range(4, len(t8)))
    lines = [f"{stamp(t)} | {s}" for t, s in sorted(excerpts[:11])]
    text = (
        f"Image 1 is a 2x2 grid of frames 1-4 ({d1}); Image 2 is a 2x2 grid of frames 5-8 ({d2}), left-to-right, top-to-bottom.\n"
        + "\n".join(lines)
        + f"\n\nQuestion: {q['question']}\n{options}\nAnswer with only one letter {', '.join(letters)}."
    )
    r = answer_k(
        [
            dict(type="image_url", image_url=dict(url=grid2x2_hd(p8[:4]))),
            dict(type="image_url", image_url=dict(url=grid2x2_hd(p8[4:8]))),
            dict(type="text", text=text),
        ],
        k,
    )
    if reverse:
        r["prob"] = r["prob"][::-1]
    return r


def view_mi8(q, paths, times, excerpts, reverse=False):
    k = len(q["options"])
    keep = [0, 1, 2, 3, 4, 5, 6, 8] if len(paths) > 8 else list(range(len(paths)))
    p8, t8 = [paths[i] for i in keep], [times[i] for i in keep]
    order = list(range(k - 1, -1, -1)) if reverse else list(range(k))
    letters = "ABCDE"[:k]
    options = "\n".join(
        f"{letters[i]}. {q['options'][c][3:]}" for i, c in enumerate(order)
    )
    dates = ", ".join(f"Frame {i + 1}: {stamp(t)}" for i, t in enumerate(t8))
    lines = [f"{stamp(t)} | {s}" for t, s in sorted(excerpts[:11])]
    text = (
        f"You are given {len(p8)} chronological video frames ({dates}) and relevant timestamped subtitles.\n"
        + "\n".join(lines)
        + f"\n\nQuestion: {q['question']}\n{options}\nAnswer with only one letter {', '.join(letters)}."
    )
    content = []
    for pth in p8:
        with Image.open(pth) as im:
            content.append(
                dict(type="image_url", image_url=dict(url=encode_pil(im, 90)))
            )
    content.append(dict(type="text", text=text))
    r = answer_k(content, k)
    if reverse:
        r["prob"] = r["prob"][::-1]
    return r


def run_benchmark(cache_root, out_dir, gold_map, meta_map, include_mi8=True, workers=4):
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted(
        [
            p.name
            for p in cache_root.iterdir()
            if p.is_dir() and (p / "done.ok").exists()
        ]
    )
    print(
        f"Evaluating {len(vids)} videos in {cache_root} -> {out_dir} (include_mi8={include_mi8})",
        flush=True,
    )
    t0 = time.monotonic()

    def process_video(v):
        op = out_dir / f"{v}.json"
        if op.exists():
            return load(op)
        folder = cache_root / v
        g = Graph(folder)
        fine = ExtFine(folder)
        sim = np.load(folder / "sem.npy")
        rows = []
        for j, q in enumerate(g.questions):
            k_opts = len(q["options"])
            e = ExtEvidence(g, j)
            first_paths = [folder / f"{i}.jpg" for i in e.base["ids"]]
            first_times = [float(g.times[i]) for i in e.base["ids"]]
            r_first = view_mosaic(q, first_paths, first_times, [], False)

            f_ids = list(e.plans["novel"]["ids"])
            f_paths = [folder / f"{i}.jpg" for i in f_ids]
            f_times = [float(g.times[i]) for i in f_ids]
            f_exc = [tuple(x) for x in e.plans["novel"]["excerpts"]]
            r_ff = view_mosaic(q, f_paths, f_times, f_exc, False)
            r_fr = view_mosaic(q, f_paths, f_times, f_exc, True)

            s_paths, s_times, s_exc = sem_coarse_frames_and_text(
                e, folder, sim[j], k_opts
            )
            r_sr = view_mosaic(q, s_paths, s_times, s_exc, True)

            o_paths, o_times, o_exc = optk_fine_frames_and_text(e, fine, sim[j], k_opts)
            r_or = view_mosaic(q, o_paths, o_times, o_exc, True)

            r_d_ff = view_dual2x2(q, f_paths, f_times, f_exc, False)
            r_d_or = view_dual2x2(q, o_paths, o_times, o_exc, True)
            r_mi_or = (
                view_mi8(q, o_paths, o_times, o_exc, True) if include_mi8 else None
            )

            rows.append(
                dict(
                    qid=q["question_id"],
                    video_id=v,
                    k_opts=k_opts,
                    gold=int(gold_map[q["question_id"]]),
                    meta=meta_map.get(q["question_id"], {}),
                    first=r_first,
                    fixed_fwd=r_ff,
                    fixed_rev=r_fr,
                    sem_rev=r_sr,
                    opt4_rev=r_or,
                    d2_ff=r_d_ff,
                    d2_or=r_d_or,
                    mi8_or=r_mi_or,
                )
            )
        save(op, rows)
        return rows

    all_rows = []
    with ThreadPoolExecutor(workers) as pool:
        for i, rows in enumerate(pool.map(process_video, vids), 1):
            all_rows.extend(rows)
            if i % 15 == 0 or i == len(vids):
                print(
                    f"  {i}/{len(vids)} videos ({len(all_rows)} Qs) elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    return all_rows


def paired_video_stats(h_cand, h_base, vids):
    """Whole-video cluster bootstrap 95% CI and two-sided sign-flip permutation p-value."""
    uniq = sorted(set(vids))
    v_idx = {v: i for i, v in enumerate(uniq)}
    diff = np.asarray(h_cand, float) - np.asarray(h_base, float)
    v_sum = np.zeros(len(uniq))
    v_cnt = np.zeros(len(uniq))
    for d, v in zip(diff, vids):
        i = v_idx[v]
        v_sum[i] += d
        v_cnt[i] += 1
    rng = np.random.default_rng(19)
    n_v = len(uniq)
    boot = rng.integers(0, n_v, size=(10000, n_v))
    b_delta = (v_sum[boot].sum(1) / v_cnt[boot].sum(1)) * 100.0
    lo, hi = np.percentile(b_delta, [2.5, 97.5])
    # Monte Carlo sign-flip permutation on video-level net hit sums
    obs = abs(v_sum.sum())
    rng2 = np.random.default_rng(27)
    cnt = 0
    for _ in range(50):
        signs = rng2.integers(0, 2, size=(1000, n_v)) * 2 - 1
        cnt += int((np.abs(signs @ v_sum) >= obs).sum())
    p_val = (cnt + 1) / 50001.0
    return dict(
        pp=round(float(diff.mean() * 100.0), 2),
        lo=round(float(lo), 2),
        hi=round(float(hi), 2),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        p_value=round(float(p_val), 5),
    )


def score_external(rows, tag, out_csv, paired_csv):
    def eval_method(fn):
        hits, calls, toks, lats, vids = [], [], [], [], []
        for r in rows:
            p, c, t, l = fn(r)
            hits.append(int(np.argmax(p) == r["gold"]))
            calls.append(c)
            toks.append(t)
            lats.append(l)
            vids.append(r["video_id"])
        return np.array(hits), np.array(calls), np.array(toks), np.array(lats), vids

    def m_first(r):
        x = r["first"]
        return np.array(x["prob"]), 1, x["tokens"], x["latency_ms"]

    def m_fixed(r):
        a, b, c = r["first"], r["fixed_fwd"], r["fixed_rev"]
        return (
            (np.array(a["prob"]) + np.array(b["prob"]) + np.array(c["prob"])) / 3.0,
            3,
            a["tokens"] + b["tokens"] + c["tokens"],
            a["latency_ms"] + b["latency_ms"] + c["latency_ms"],
        )

    def m_cross(r):
        a, b, c = r["first"], r["fixed_fwd"], r["sem_rev"]
        return (
            (np.array(a["prob"]) + np.array(b["prob"]) + np.array(c["prob"])) / 3.0,
            3,
            a["tokens"] + b["tokens"] + c["tokens"],
            a["latency_ms"] + b["latency_ms"] + c["latency_ms"],
        )

    def m_v1(r):
        a, b = r["fixed_fwd"], r["opt4_rev"]
        return (
            0.5 * (np.array(a["prob"]) + np.array(b["prob"])),
            2,
            a["tokens"] + b["tokens"],
            a["latency_ms"] + b["latency_ms"],
        )

    def m_v2_fast(r):
        a, b = r["d2_ff"], r["d2_or"]
        return (
            0.5 * (np.array(a["prob"]) + np.array(b["prob"])),
            2,
            a["tokens"] + b["tokens"],
            a["latency_ms"] + b["latency_ms"],
        )

    def m_v2_pro(r):
        a, b = r["d2_ff"], r["mi8_or"]
        s = 0.5 * (
            np.log(np.clip(a["prob"], 0, 1) + 1e-3)
            + np.log(np.clip(b["prob"], 0, 1) + 1e-3)
        )
        e = np.exp(s - s.max())
        return (
            e / e.sum(),
            2,
            a["tokens"] + b["tokens"],
            a["latency_ms"] + b["latency_ms"],
        )

    methods = [
        ("first_1read", m_first),
        ("fixed_3read", m_fixed),
        ("cross_3read", m_cross),
        ("evograph_v1_2read", m_v1),
        ("evograph_v2_fast", m_v2_fast),
    ]
    if all(r.get("mi8_or") is not None for r in rows):
        methods.append(("evograph_v2_pro", m_v2_pro))

    out_rows = []
    hits_map = {}
    vids_ref = None
    print(f"\n=== External Zero-Shot Results: {tag} (N={len(rows)}) ===")
    for name, fn in methods:
        h, c, t, l, vids = eval_method(fn)
        hits_map[name] = h
        vids_ref = vids
        rec = dict(
            benchmark=tag,
            method=name,
            n=len(rows),
            correct=int(h.sum()),
            acc=round(float(100 * h.mean()), 2),
            avg_calls=round(float(c.mean()), 3),
            avg_tokens=round(float(t.mean()), 1),
            avg_latency_ms=round(float(l.mean()), 1),
        )
        durs = [r["meta"].get("duration", "") for r in rows]
        if "short" in durs and "medium" in durs:
            ms = np.array([d == "short" for d in durs])
            mm = np.array([d == "medium" for d in durs])
            rec["short_acc"] = round(float(100 * h[ms].mean()), 2)
            rec["medium_acc"] = round(float(100 * h[mm].mean()), 2)
        out_rows.append(rec)
        extra = (
            f" | Short={rec.get('short_acc')}% Med={rec.get('medium_acc')}%"
            if "short_acc" in rec
            else ""
        )
        print(
            f"  {name:20s}: {rec['acc']:5.2f}% ({rec['correct']}/{rec['n']}) calls={rec['avg_calls']:.2f} tok={rec['avg_tokens']:6.0f} lat={rec['avg_latency_ms']:5.0f}ms{extra}"
        )
    write(out_csv, out_rows)

    p_rows = []
    for cand in [
        m
        for m in ("evograph_v1_2read", "evograph_v2_fast", "evograph_v2_pro")
        if m in hits_map
    ]:
        for base in ("fixed_3read", "cross_3read"):
            st = paired_video_stats(hits_map[cand], hits_map[base], vids_ref)
            p_rows.append(dict(benchmark=tag, candidate=cand, baseline=base, **st))
            print(
                f"  PAIRED {cand:18s} vs {base:12s}: {st['pp']:+5.2f} pp [{st['lo']:+5.2f}, {st['hi']:+5.2f}] ({st['wins']}W/{st['losses']}L) p={st['p_value']:.5f}"
            )
    write(paired_csv, p_rows)


def main():
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["mme_sm", "lvb", "both"], default="lvb")
    p.add_argument("--no-mi8", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    Path("results_evo_v2").mkdir(exist_ok=True)
    if args.target in ("lvb", "both"):
        raw = [
            x
            for x in json.loads(
                Path(
                    (
                        Path(os.getenv("LVB_DATA", "data/LongVideoBench"))
                        / "lvb_val.json"
                    )
                ).read_text(encoding="utf-8")
            )
            if x["duration_group"] == 3600
        ]
        gold = {x["id"]: int(x["correct_choice"]) for x in raw}
        meta = {
            x["id"]: dict(category=x["question_category"], topic=x["topic_category"])
            for x in raw
        }
        rows = run_benchmark(
            Path("ext_lvb3600"),
            Path("ext_runs_lvb3600"),
            gold,
            meta,
            not args.no_mi8,
            args.workers,
        )
        score_external(
            rows,
            "LongVideoBench-3600s",
            Path("results_evo_v2/ext_lvb3600.csv"),
            Path("results_evo_v2/ext_lvb3600_paired.csv"),
        )

    if args.target in ("mme_sm", "both"):
        raw = [
            r
            for r in pq.read_table(
                (
                    Path(os.getenv("MME_DATA", "data/VideoMME"))
                    / "test-00000-of-00001.parquet"
                )
            ).to_pylist()
            if r["duration"] in ("short", "medium")
        ]
        gold = {r["question_id"]: "ABCD".index(r["answer"]) for r in raw}
        meta = {
            r["question_id"]: dict(
                duration=r["duration"], domain=r["domain"], task=r["task_type"]
            )
            for r in raw
        }
        rows = run_benchmark(
            Path("ext_mme_sm"),
            Path("ext_runs_mme_sm"),
            gold,
            meta,
            not args.no_mi8,
            args.workers,
        )
        score_external(
            rows,
            "Video-MME Short+Medium",
            Path("results_evo_v2/ext_mme_sm.csv"),
            Path("results_evo_v2/ext_mme_sm_paired.csv"),
        )


if __name__ == "__main__":
    main()
