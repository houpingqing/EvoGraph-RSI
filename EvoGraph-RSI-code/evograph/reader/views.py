"""Evidence views over hierarchical video memory (coarse 48, fine 256, 2s local burst).

Twelve views (eleven token-matched reviews) per question:
  0  first             Coarse 48-node link graph, 3x3, short nearby snippets, fwd (shared read 1)
  1  fixed_fwd         Coarse 48-node novelty graph (F), 3x3, near lexical text, fwd
  2  fixed_rev         Coarse 48-node novelty graph (F), 3x3, near lexical text, rev
  3  sem_rev           Coarse 48-node semantic graph (S), 3x3, BGE-M3 semantic text, rev
  4  fine4_sem_fwd     Fine 256-node layer, 2x2 high-res (4 frames), BGE-M3 semantic text, fwd
  5  fine4_sem_rev     Fine 256-node layer, 2x2 high-res (4 frames), BGE-M3 semantic text, rev
  6  fine9_sem_fwd     Fine 256-node layer, 3x3 (9 frames), BGE-M3 semantic text, fwd
  7  fine9_sem_rev     Fine 256-node layer, 3x3 (9 frames), BGE-M3 semantic text, rev
  8  burst16_near_fwd  Local 2s dense burst around peak moment, 4x4 (16 frames), local text, fwd
  9  burst16_sem_rev   Local 2s dense burst around peak moment, 4x4 (16 frames), BGE-M3 text, rev
 10  story16_sem_fwd   Full-video uniform fine storyboard, 4x4 (16 frames), BGE-M3 text, fwd
 11  opt4_fine9_rev    4-option balanced fine layer (2 frames/opt + 1 anchor), 3x3, 4-opt text, rev

Every review (1..11) presents a single 768x432 mosaic image and a text payload padded to
exactly TEXT_BUDGET tokens, so the server reports exactly 2,086 input tokens per review.
No reference answers or benchmark task labels are ever consulted.
"""

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from evograph.memory.evidence import Evidence, stamp
from evograph.reader.tokens import tokenize
from evograph.reader.client import sampler, answer

VIEWS = (
    "first",
    "fixed_fwd",
    "fixed_rev",
    "sem_rev",
    "fine4_sem_fwd",
    "fine4_sem_rev",
    "fine9_sem_fwd",
    "fine9_sem_rev",
    "burst16_near_fwd",
    "burst16_sem_rev",
    "story16_sem_fwd",
    "opt4_fine9_rev",
)
TEXT_BUDGET = 1040
REVIEW_TOKENS = 2086
WORD = {4: "Four", 9: "Nine", 16: "Sixteen"}
FINE_ROOT = Path("private_fine")

# Observable question/video flags (strictly label-free, computed before read 2).
EVO_FLAGS = (
    "temporal",
    "global_view",
    "detail",
    "speech",
    "counting",
    "text_rich",
    "lexical_peak",
    "visual_peak",
    "static",
    "long_query",
    "fine_peak_strong",
    "burst_dense_cues",
    "option_spread_high",
)


def norm(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    return (x - x.min()) / max(1e-6, float(np.ptp(x)))


def z(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    return (x - x.mean()) / (float(x.std()) + 1e-6)


class Fine:
    """Fine layer: 256 key-frame nodes with CLIP features and per-question bursts."""

    def __init__(self, v):
        self.folder = FINE_ROOT / v
        info = json.loads((self.folder / "layer.json").read_text())
        self.seconds = float(info["seconds"])
        self.times = np.array(info["times"], dtype=float)
        self.visual = np.load(self.folder / "visual.npy").astype(np.float32)
        self.cos = self.visual @ self.visual.T
        with np.load(Path("private") / v / "clip.npz") as f:
            self.lang = f["language"].astype(np.float32)  # 3 x 5 x d
        path = self.folder / "burst.json"
        self.burst = json.loads(path.read_text()) if path.exists() else {}


def semantic_strength(e, sim):
    """Window score b_w of the semantic search (identical to review.search)."""
    m = e.m
    if not e.win:
        return np.zeros(0), np.zeros(0)
    times = np.array([w[0] for w in e.win], dtype=float)
    lanes = np.argmin(abs(times[:, None] - m.times), 1)
    lex = norm([e.mass(t) for _, _, t in e.win])
    sem = (
        0.45 * norm(sim[0]) + 0.35 * norm(sim[1:].mean(0)) + 0.2 * norm(sim[1:].max(0))
    )
    return 0.61 * sem + 0.24 * lex + 0.15 * e.relevance[lanes], times


def fine_relevance(m, fine, j, sim, e=None):
    """Label-free relevance of every fine node to the question and its four hypotheses."""
    vis = fine.lang[j] @ fine.visual.T  # 5 x 256
    s_vis = 0.60 * z(vis[0]) + 0.25 * z(vis[1:].mean(0)) + 0.15 * z(vis[1:].max(0))
    rel = norm(s_vis)
    if e is not None and e.win:
        strength, times = semantic_strength(e, sim)
        d = np.abs(fine.times[:, None] - times[None, :])
        near = np.where(d < 30, strength[None, :] * np.exp(-d / 30), 0).max(1)
        if near.max() > 0:
            rel = 0.55 * rel + 0.45 * norm(near)
    return rel


def burst_center(m, fine, j, sim):
    e = Evidence(m, j)
    rel = fine_relevance(m, fine, j, sim, e)
    return float(fine.times[int(np.argmax(rel))])


def observable_flags(e, fine, sim):
    """Compute all 13 label-free Boolean flags known before read 2."""
    base = e.m.context(e.j)
    q = e.q["question"].lower()
    counting = bool(re.search(r"\b(how many|count|number of|total|times|often)\b", q))

    vis_fine = fine.lang[e.j] @ fine.visual.T  # 5 x 256
    fine_peak = float(z(vis_fine[0]).max())
    coarse_peak = float(z(e.m.match[e.j, 0]).max())
    fine_peak_strong = bool(fine_peak - coarse_peak > 0.35)

    center = (
        float(fine.burst[str(e.j)]["center"])
        if str(e.j) in fine.burst
        else burst_center(e.m, fine, e.j, sim)
    )
    burst_cues = sum(1 for w in e.win if abs(w[0] - center) <= 20.0)
    burst_dense_cues = bool(burst_cues >= 4)

    # Option spread: how strongly CLIP + BGE differentiate among the 4 options
    opt_vis = vis_fine[1:].max(axis=1)
    opt_spread = float(np.std(opt_vis))
    if sim.shape[1] > 0:
        opt_spread += 0.5 * float(np.std(sim[1:].max(axis=1)))
    option_spread_high = bool(opt_spread > 0.045)

    flags = dict(
        temporal=bool(base["temporal"]),
        global_view=bool(base["global_view"]),
        detail=bool(base["detail"]),
        speech=bool(base["speech"]),
        counting=counting,
        text_rich=bool(base["text_rich"]),
        lexical_peak=bool(base["lexical_peak"]),
        visual_peak=bool(base["visual_peak"]),
        static=bool(base["static"]),
        long_query=bool(base["long_query"]),
        fine_peak_strong=fine_peak_strong,
        burst_dense_cues=burst_dense_cues,
        option_spread_high=option_spread_high,
    )
    return [flags[k] for k in EVO_FLAGS], flags


# ---------------------------------------------------------------- frame tools


def coarse_fixed_frames(e):
    ids = list(e.plans["novel"]["ids"])
    folder = Path("private") / e.q["videoID"]
    return [folder / f"{i}.jpg" for i in ids], [float(e.m.times[i]) for i in ids], ids


def coarse_sem_frames_and_text(e, sim):
    """Exact reproduction of review.search (S) on the 48-node coarse graph."""
    m = e.m
    node = e.relevance.copy()
    taken = []
    if e.win:
        strength, times = semantic_strength(e, sim)
        lanes = np.argmin(abs(times[:, None] - m.times), 1)
        local = np.zeros(m.n)
        np.maximum.at(local, lanes, strength)
        node = 0.55 * node + 0.45 * local
        for _ in range(min(11, len(times))):
            score = strength.copy()
            if taken:
                d = np.min(abs(times[:, None] - times[taken]), 1)
                score += 0.1 * np.minimum(1, d * 8 / m.seconds)
                score[d < 16] = -10
            j = int(score.argmax())
            if score[j] < -1:
                break
            taken.append(j)
    picked = []
    for k in range(9):
        score = node + 0.15 * e.time
        if picked:
            score -= 0.21 * m.cos[:, picked].max(1) + 0.18 * np.isin(
                m.event, m.event[picked]
            )
        if k >= 2:
            score[list(e.ref)] = -10
        score[picked] = -20
        picked.append(int(score.argmax()))
    ids = sorted(picked)
    folder = Path("private") / e.q["videoID"]
    excerpts = [(e.win[i][0], e.win[i][1]) for i in taken]
    return (
        [folder / f"{i}.jpg" for i in ids],
        [float(m.times[i]) for i in ids],
        ids,
        excerpts,
    )


def fine_frames(e, fine, sim, k):
    rel = fine_relevance(e.m, fine, e.j, sim, e)
    seen = e.m.times[list(e.ref)]
    novelty = np.minimum(
        1.0, np.min(abs(fine.times[:, None] - seen[None, :]), 1) / (fine.seconds / 15)
    )
    gap = fine.seconds / (3 * k)
    picked = []
    for _ in range(k):
        s = rel + 0.20 * novelty
        if picked:
            s = s - 0.25 * fine.cos[:, picked].max(1)
            close = (
                np.min(abs(fine.times[:, None] - fine.times[picked][None, :]), 1) < gap
            )
            s[close] -= 5
            s[picked] = -20
        picked.append(int(np.argmax(s)))
    ids = sorted(picked)
    return (
        [fine.folder / f"f{i}.jpg" for i in ids],
        [float(fine.times[i]) for i in ids],
        ids,
    )


def story_frames(fine, k):
    n = len(fine.times)
    ids = [int((i + 0.5) * n / k) for i in range(k)]
    return (
        [fine.folder / f"f{i}.jpg" for i in ids],
        [float(fine.times[i]) for i in ids],
        ids,
    )


def burst_frames(fine, j, k):
    rec = fine.burst[str(j)]
    idx = sorted(set(int(round(x)) for x in np.linspace(0, len(rec["times"]) - 1, k)))
    return (
        [fine.folder / f"b{j}_{i}.jpg" for i in idx],
        [float(rec["times"][i]) for i in idx],
        [1000 + i for i in idx],
    )


def opt4_balanced_frames_and_text(e, fine, sim):
    """4-option balanced verification: 1 question anchor + 2 distinct frames per option (9 total),
    plus 4-option balanced semantic transcript windows so even rank-3/4 options get verified."""
    rel = fine_relevance(e.m, fine, e.j, sim, e)
    vis = fine.lang[e.j] @ fine.visual.T  # 5 x 256
    vis_diff = np.stack([norm(v) for v in vis[1:] - vis[1:].mean(0)])  # 4 x 256
    gap = fine.seconds / 36.0

    # Option-specific semantic signal projected onto fine nodes
    opt_node = np.zeros((4, len(fine.times)), dtype=float)
    if e.win and sim.shape[1] > 0:
        wt = np.array([w[0] for w in e.win], dtype=float)
        sem_diff = np.stack([norm(r) for r in sim[1:] - sim[1:].mean(0)])
        d = np.abs(fine.times[:, None] - wt[None, :])
        kern = np.where(d < 30, np.exp(-d / 30), 0)
        for o in range(4):
            opt_node[o] = (kern * sem_diff[o][None, :]).max(1)

    picked = []
    # Slot 0: global question anchor; Slots 1..8: 2 dedicated slots for each of the 4 options
    targets = [-1, 0, 1, 2, 3, 0, 1, 2, 3]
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
    if e.win and sim.shape[1] > 0:
        strength, wt = semantic_strength(e, sim)
        sem_diff = np.stack([norm(r) for r in sim[1:] - sim[1:].mean(0)])
        taken = []
        # Cycle through question + all 4 options symmetrically (11 windows max)
        w_targets = [-1, 0, 1, 2, 3, 0, 1, 2, 3, -1, -1]
        for opt in w_targets[: min(11, len(wt))]:
            score = (
                strength.copy()
                if opt == -1
                else (0.65 * strength + 0.35 * sem_diff[opt])
            )
            if taken:
                d = np.min(abs(wt[:, None] - wt[taken]), 1)
                score += 0.1 * np.minimum(1, d * 8 / e.m.seconds)
                score[d < 16] = -10
            k = int(score.argmax())
            if score[k] < -1:
                break
            taken.append(k)
        excerpts = [(e.win[k][0], e.win[k][1]) for k in taken]
    return paths, times, ids, excerpts


# ---------------------------------------------------------------- text tools


def near_text(e, times):
    """Continuous local transcript around shown frames + uncovered lexical cues."""
    if not e.win:
        return []
    relevance = np.array([e.mass(t) for _, _, t in e.win])
    relevance /= max(relevance.max(), 1.0)
    wt = np.array([t for t, _, _ in e.win], dtype=float)
    near = np.exp(-np.min(abs(wt[:, None] - np.asarray(times)[None, :]), 1) / 30.0)
    unseen = np.array([e.mass(t - e.first_terms) for _, _, t in e.win])
    unseen /= max(unseen.max(), 1.0)
    taken, covered = [], set()
    for _ in range(min(11, len(e.win))):
        residual = np.array([e.mass(t - covered) for _, _, t in e.win])
        residual /= max(residual.max(), 1.0)
        score = 0.65 * near + 0.55 * relevance + 0.25 * residual + 0.25 * unseen
        if taken:
            dist = np.min(abs(wt[:, None] - wt[taken]), 1)
            score[dist < 14] = -10
        k = int(np.argmax(score))
        if score[k] < 0:
            break
        taken.append(k)
        covered |= e.win[k][2]
    lines, budget = [], 3500
    for i in taken:
        t, s, _ = e.win[i]
        cost = len(s) + sum(ord(ch) > 127 for ch in s) * 2
        if cost > budget:
            continue
        lines.append((t, s))
        budget -= cost
    return sorted(lines)


def sem_text(e, sim, times):
    """BGE-M3 semantic windows in priority order (most relevant first)."""
    if not e.win:
        return []
    strength, wt = semantic_strength(e, sim)
    near = np.exp(-np.min(abs(wt[:, None] - np.asarray(times)[None, :]), 1) / 45.0)
    base = strength + 0.15 * near
    taken = []
    for _ in range(min(11, len(wt))):
        score = base.copy()
        if taken:
            d = np.min(abs(wt[:, None] - wt[taken]), 1)
            score += 0.1 * np.minimum(1, d * 8 / e.m.seconds)
            score[d < 16] = -10
        k = int(score.argmax())
        if score[k] < -1:
            break
        taken.append(k)
    return [(e.win[k][0], e.win[k][1]) for k in taken]


# ---------------------------------------------------------------- prompt


def sheet(paths, k):
    cols = {4: 2, 9: 3, 16: 4}[k]
    w, h = 768 // cols, 432 // cols
    img = Image.new("RGB", (768, 432), "#222222")
    for n, p in enumerate(paths):
        with Image.open(p) as im:
            img.paste(
                ImageOps.contain(im, (w - 1, h - 1)), (n % cols * w, n // cols * h)
            )
    data = io.BytesIO()
    img.save(data, "JPEG", quality=91)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()


def payload(e, paths, times, excerpts, reverse, k):
    """Exact token-matched prompt (2,086 prompt tokens for every review view)."""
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
            dict(type="image_url", image_url=dict(url=sheet(paths, k))),
            dict(type="text", text=text),
        ]
    ), len(lines)


def plan_view(e, fine, sim, name):
    """Return (paths, times, ids, excerpts, reverse, k) for any review view (1..11)."""
    if name in ("fixed_fwd", "fixed_rev"):
        paths, times, ids = coarse_fixed_frames(e)
        excerpts = [tuple(x) for x in e.plans["novel"]["excerpts"]]
        return paths, times, ids, excerpts, name.endswith("_rev"), 9
    if name == "sem_rev":
        paths, times, ids, excerpts = coarse_sem_frames_and_text(e, sim)
        return paths, times, ids, excerpts, True, 9
    if name in ("fine4_sem_fwd", "fine4_sem_rev"):
        paths, times, ids = fine_frames(e, fine, sim, 4)
        return paths, times, ids, sem_text(e, sim, times), name.endswith("_rev"), 4
    if name in ("fine9_sem_fwd", "fine9_sem_rev"):
        paths, times, ids = fine_frames(e, fine, sim, 9)
        return paths, times, ids, sem_text(e, sim, times), name.endswith("_rev"), 9
    if name == "burst16_near_fwd":
        paths, times, ids = burst_frames(fine, e.j, 16)
        return paths, times, ids, near_text(e, times), False, 16
    if name == "burst16_sem_rev":
        paths, times, ids = burst_frames(fine, e.j, 16)
        return paths, times, ids, sem_text(e, sim, times), True, 16
    if name == "story16_sem_fwd":
        paths, times, ids = story_frames(fine, 16)
        return paths, times, ids, sem_text(e, sim, times), False, 16
    if name == "opt4_fine9_rev":
        paths, times, ids, excerpts = opt4_balanced_frames_and_text(e, fine, sim)
        return paths, times, ids, excerpts, True, 9
    raise KeyError(name)


def observe_view(e, fine, sim, name):
    if name == "first":
        r = answer(e.m.render(e.j, e.base["ids"], "joint"))
        times = [round(float(e.m.times[i]), 2) for i in e.base["ids"]]
        return dict(
            prob=r["prob"],
            tokens=r["tokens"],
            ids=list(e.base["ids"]),
            times=times,
            windows=[],
        )
    paths, times, ids, excerpts, reverse, k = plan_view(e, fine, sim, name)
    p, n = payload(e, paths, times, excerpts, reverse, k)
    r = answer(p)
    prob = r["prob"][::-1] if reverse else r["prob"]
    assert r["tokens"] == REVIEW_TOKENS, (name, r["tokens"])
    return dict(
        prob=prob,
        tokens=r["tokens"],
        ids=ids,
        times=[round(x, 2) for x in times],
        windows=[round(float(x[0]), 2) for x in excerpts[:n]],
    )
