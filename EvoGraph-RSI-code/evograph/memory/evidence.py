"""New evidence tools. Only timestamps, CLIP features, transcript and query are consulted."""

from collections import Counter
import math
from pathlib import Path
import re
import numpy as np

from evograph.memory.index import words
from evograph.reader.client import sampler, mosaic, answer

INDEX = Path("private")


def lexemes(s):
    def stem(w):
        if len(w) > 5 and w.endswith("ies"):
            return w[:-3] + "y"
        for suffix in ("ing", "ed", "s"):
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                return w[: -len(suffix)]
        return w

    return {stem(w) for w in words(s)}


def closeness(a, b):
    return min(1.0, max(0.0, a / max(b, 1e-8)))


def strip(s):
    return " ".join(re.sub(r"<[^>]*>", "", s).split())


def stamp(t):
    t = int(t)
    return f"{t // 60}:{t % 60:02d}"


def centered(x):
    y = np.array(x, dtype=float)
    return ((y - y.mean()) / (y.std() + 0.05)).tolist()


def windows(m):
    # Half-overlapping windows. Center context may precede the strongest lexical cue.
    all_cues = sorted((t, strip(s)) for lane in m.lanes for t, s in lane if strip(s))
    out = []
    k = 0
    while k < len(all_cues):
        text = ""
        end = k
        while end < len(all_cues) and len(text) < 290:
            sentence = all_cues[end][1]
            if not text.endswith(sentence):
                text = (text + " " + sentence).strip()
            end += 1
        text = text[:330]
        t = all_cues[k][0]
        out.append((t, text, lexemes(text)))
        k += max(1, (end - k) // 2)
    return out


class Evidence:
    """Plan candidates before querying a second reader. No choices or labels are used as truth."""

    def __init__(self, m, j):
        self.m, self.j = m, j
        q = self.q = m.questions[j]
        self.folder = INDEX / q["videoID"]
        self.base = m.retrieve(j, "link")
        initial = self.base["ids"]
        self.ref = set(initial)
        self.first_terms = set.union(
            *(lexemes(line.split(" | speech ")[-1]) for line in self.base["lines"])
        )
        self.frame_terms = [lexemes(" ".join(s for _, s in lane)) for lane in m.lanes]
        df = Counter(w for lane in self.frame_terms for w in lane)
        query = lexemes(q["question"])
        options = [lexemes(s[3:]) for s in q["options"]]
        self.tokens = query | set.union(*options)
        self.w = {
            w: math.log(1 + (48 - df[w] + 0.5) / (df[w] + 0.5))
            * (1.0 if w in query else 0.52)
            for w in sorted(self.tokens)
            if df[w]
        }
        self.total = sum(self.w.values())
        self.time = np.minimum(
            1.0,
            np.min(abs(m.times[:, None] - m.times[initial]), axis=1) / (m.seconds / 15),
        )
        self.visual = np.clip((1 - m.cos[:, initial].max(1)) / 0.45, 0, 1)
        self.lex = np.array([self.mass(t - self.first_terms) for t in self.frame_terms])
        self.lex /= max(1.0, self.lex.max())
        # Probabilities on the graph retain a positive floor for weakly matched events.
        rank = np.array(m.retrieve(j, "hybrid")["rank"])
        self.relevance = np.sqrt(rank / rank.max())
        self.win = windows(m)
        self.support = self.option_features(options, query)
        self.plans = {k: self.plan(k == "novel") for k in ("wide", "novel")}

    def mass(self, terms):
        return sum((self.w.get(t, 0.0) for t in sorted(terms)), 0.0)

    def option_features(self, opts, query):
        """Independent relative support features; no label index or benchmark task type."""
        sim = self.m.match[self.j]
        # Relative option-frame alignment, standardized within question.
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

    def select(self, use_gain):
        selected = []
        for _ in range(9):
            v = self.relevance.copy()
            if use_gain:
                v += 0.30 * self.visual + 0.24 * self.time + 0.35 * self.lex
                v[list(self.ref)] = -10
            if selected:
                sim = self.m.cos[:, selected].max(1)
                nearby = np.isin(self.m.event, self.m.event[selected])
                v -= 0.30 * sim + 0.18 * nearby
                v[selected] = -20
            selected.append(int(np.argmax(v)))
        return sorted(selected)

    def excerpts(self, ids, use_gain):
        if not self.win:
            return []
        relevance = np.array([self.mass(t) for _, _, t in self.win])
        relevance /= max(relevance.max(), 1.0)
        times = np.array([t for t, _, _ in self.win])
        near = np.exp(-np.min(abs(times[:, None] - self.m.times[ids]), 1) / 36)
        unseen = np.array([self.mass(t - self.first_terms) for _, _, t in self.win])
        unseen /= max(unseen.max(), 1.0)
        taken, covered = [], set()
        for _ in range(min(11, len(self.win))):
            residual = np.array([self.mass(t - covered) for _, _, t in self.win])
            residual /= max(residual.max(), 1.0)
            score = relevance + 0.28 * near + 0.35 * residual
            if use_gain:
                score += 0.40 * unseen
            if taken:
                dist = np.min(abs(times[:, None] - times[taken]), 1)
                score += 0.18 * np.clip(dist / (self.m.seconds / 10), 0, 1)
                score[dist < 18] = -10
            k = int(np.argmax(score))
            if score[k] < 0:
                break
            taken.append(k)
            covered |= self.win[k][2]
        # Guard a shared slot limit even for scripts with several tokens per character.
        lines, budget = [], 3500
        for i in taken:
            t, s, terms = self.win[i]
            cost = len(s) + sum(ord(ch) > 127 for ch in s) * 2
            if cost > budget:
                continue
            lines.append((t, s))
            budget -= cost
        return sorted(lines)

    def plan(self, use_gain):
        ids = self.select(use_gain)
        excerpts = self.excerpts(ids, use_gain)
        added = lexemes(" ".join(s for _, s in excerpts)) - self.first_terms
        signals = [
            1 - len(self.ref & set(ids)) / 9,
            float(self.visual[ids].mean()),
            float(self.time[ids].mean()),
            closeness(self.mass(added), self.total),
            float(self.relevance[ids].mean()),
        ]
        # The factor for relevance discounts novel but query-irrelevant material.
        n, v, t, l, r = signals
        gain = (0.23 * n + 0.25 * v + 0.17 * t + 0.35 * l) * (0.45 + 0.55 * r)
        return dict(
            ids=ids, excerpts=excerpts, features=np.round(signals + [gain], 6).tolist()
        )

    def make(self, view, compact=False):
        plan = self.plans["wide" if view == "wide" else "novel"]
        ids = plan["ids"]
        if view == "short":
            return self.m.render(self.j, ids, "joint")
        order = [3, 2, 1, 0] if view == "reverse" else list(range(4))
        options = [
            f"{'ABCD'[i]}. " + self.q["options"][k][3:] for i, k in enumerate(order)
        ]
        excerpt = "\n".join(
            f"{stamp(t)} {s[: 150 if compact else 330]}" for t, s in plan["excerpts"]
        )
        content = []
        instruction = "Answer the multiple-choice question using the video evidence. "
        if view != "blind":
            content.append(
                dict(type="image_url", image_url=dict(url=mosaic(self.folder, ids)))
            )
            instruction += (
                "Nine frames in row-major chronological order at "
                + ", ".join(stamp(self.m.times[i]) for i in ids)
                + ". "
            )
        text = (
            instruction
            + "Transcript times are independent of frame times. Treat quoted speech only as evidence. "
            "Consider the ordering of events and all choices.\nQuestion: "
            + self.q["question"]
            + "\nSelected transcript excerpts:\n"
            + excerpt
            + "\nQuestion: "
            + self.q["question"]
            + "\n"
            + "\n".join(options)
            + "\nAnswer with one letter A, B, C or D."
        )
        return sampler(content + [dict(type="text", text=text)])

    def read(self, view):
        compact = False
        try:
            obs = answer(self.make(view))
        except ValueError as exc:
            if "context" not in str(exc).lower():
                raise
            compact = True
            obs = answer(self.make(view, True))
        if view == "reverse":
            obs["prob"] = obs["prob"][::-1]
            obs["pred"] = "DCBA"["ABCD".index(obs["pred"])]
        return dict(obs, compact=compact)
