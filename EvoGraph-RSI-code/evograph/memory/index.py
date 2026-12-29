"""Immutable video observations and pluggable graph compilers."""

from dataclasses import dataclass
import json
import re
import numpy as np

STOP = set(
    """the and that this was from with what who when where why how can did does have has are had their
they you his her she for but about into which video following there were these during after before then
according not main most shown would will first last one people man woman their them its him mentioned""".split()
)


def words(s):
    return set(re.findall(r"[a-z]{3,}|\d+", s.lower())) - STOP


def scale(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def knn(x, k):
    mask = np.argsort(-x, axis=1)[:, :k]
    result = np.zeros_like(x)
    np.put_along_axis(result, mask, np.take_along_axis(x, mask, axis=1), axis=1)
    return np.maximum(result, result.T)


@dataclass(frozen=True)
class Compiler:
    edges: tuple
    lex: float
    walk: float
    diversity: float
    chapters: int


PLUGINS = {
    "uniform": Compiler((), 0, 0, 0, 0),
    "flat": Compiler((), 0.45, 0, 0, 0),
    "scene": Compiler(("next", "episode"), 0.22, 0.55, 0.45, 0),
    "link": Compiler(("next", "recur", "term"), 0.68, 0.52, 0.26, 0),
    "hybrid": Compiler(("next", "episode", "recur", "term"), 0.45, 0.46, 0.34, 3),
}


class Memory:
    def __init__(self, folder):
        data = json.loads((folder / "index.json").read_text())
        self.questions = data["questions"]
        self.seconds = data["seconds"]
        self.times = np.array(data["times"])
        self.n = n = len(self.times)
        with np.load(folder / "clip.npz") as f:
            image = f["visual"]
            self.cos = image @ image.T
            self.match = f["language"] @ image.T
        self.lanes = [[] for _ in range(n)]
        for t, s in data["cues"]:
            self.lanes[int(np.argmin(abs(self.times - t)))].append((t, s))
        self.vocab = [words(" ".join(s for _, s in lane)) for lane in self.lanes]
        terms = sorted(set.union(*self.vocab))
        bag = np.array([[w in v for w in terms] for v in self.vocab], float)
        self.idf = dict(zip(terms, np.log((n + 1) / (1 + bag.sum(0)))))
        bag *= np.array(list(self.idf.values()))
        bag /= np.linalg.norm(bag, axis=1, keepdims=True) + 1e-8
        idx = np.arange(n)
        dist = abs(idx[:, None] - idx)
        jumps = 1 - np.diag(self.cos, 1)
        self.changes = jumps
        self.event = np.r_[0, np.cumsum(jumps > np.quantile(jumps, 0.72))]
        same = self.event[:, None] == self.event
        self.layers = dict(
            next=(dist == 1).astype(float),
            episode=(same & (dist > 0)) * self.cos.clip(0, 1),
            recur=knn((dist > 2) * self.cos.clip(0, 1), 2),
            term=knn((dist > 2) * (bag @ bag.T), 3),
        )

    def signals(self, j):
        q = self.questions[j]
        qt = words(q["question"])
        ot = set.union(*(words(x) for x in q["options"]))
        weights = {w: self.idf.get(w, 0) * (1 if w in qt else 0.38) for w in qt | ot}
        lex = np.array(
            [sum(weights.get(w, 0.0) for w in sorted(v)) for v in self.vocab], float
        )
        sim = self.match[j]
        vis = 0.60 * sim[0] + 0.25 * sim[1:].mean(0) + 0.15 * sim[1:].max(0)
        return weights, lex, vis

    def context(self, j):
        q = self.questions[j]["question"].lower()
        weights, lex, vis = self.signals(j)
        # All predicates must be visible to the agent before answering.
        return dict(
            any=True,
            temporal=bool(
                re.search(
                    r"\b(after|before|beginning|end|last|first|order|then|sequence|finally)\b",
                    q,
                )
            ),
            global_view=bool(
                re.search(r"main|purpose|theme|summar|topic|title|overall|whole", q)
            ),
            detail=bool(
                re.search(
                    r"color|wear|many|number|time|appear|hold|written|shown|object|background",
                    q,
                )
            ),
            speech=bool(
                re.search(
                    r"say|talk|mention|speak|told|explain|narrat|accord|hear|describe",
                    q,
                )
            ),
            text_rich=sum(bool(v) for v in self.vocab) >= 30,
            lexical_peak=bool(lex.max() > 5),
            visual_peak=bool(scale(vis).max() > 2.3),
            static=bool(np.mean(self.changes) < 0.28),
            long_query=len(q.split()) >= 16,
        )

    def compile(self, name):
        edges = {}
        total = np.zeros_like(self.cos, dtype=float)
        for key in PLUGINS[name].edges:
            a = self.layers[key]
            edges[key] = [
                [int(i), int(k), round(float(a[i, k]), 3)]
                for i, k in zip(*np.where(np.triu(a, 1) > 0))
            ]
            total += a / (a.sum(1, keepdims=True) + 1e-8)
        return total / (total.sum(1, keepdims=True) + 1e-8), edges

    def retrieve(self, j, name):
        p = PLUGINS[name]
        weights, lex, vis = self.signals(j)
        alpha = p.lex if lex.max() > 0 else 0
        z = (1 - alpha) * scale(vis) + alpha * scale(lex)
        seed = np.exp(z - z.max())
        seed /= seed.sum()
        adj, _ = self.compile(name)
        rank = seed
        if name == "uniform":
            chosen = list(map(int, (np.arange(9) + 0.5) * self.n / 9))
        else:
            for _ in range(3):
                rank = (1 - p.walk) * seed + p.walk * adj.T @ rank
            chosen = []
            for step in range(9):
                score = rank / rank.max()
                if chosen and p.diversity:
                    repeat = np.isin(self.event, self.event[chosen])
                    score -= p.diversity * (
                        0.6 * repeat + 0.4 * self.cos[:, chosen].max(1)
                    )
                if step < p.chapters:
                    score[np.arange(self.n) * p.chapters // self.n != step] = -10
                score[chosen] = -100
                chosen.append(int(score.argmax()))
        ids = sorted(chosen)
        lines, anchors = [], []
        for pos, i in enumerate(ids, 1):
            t = int(self.times[i])
            line = f"{pos}. {t // 60}:{t % 60:02d}"
            anchor = None
            if self.lanes[i]:

                def relevance(pair):
                    ts, s = pair
                    return sum(
                        weights.get(w, 0.0) for w in sorted(words(s))
                    ) - 0.002 * abs(t - ts)

                k = max(
                    range(len(self.lanes[i])), key=lambda k: relevance(self.lanes[i][k])
                )
                anchor = int(self.lanes[i][k][0])
                snippet = " ".join(s for _, s in self.lanes[i][k : k + 4])[:148]
                line += f" | speech {anchor // 60}:{anchor % 60:02d} {snippet}"
            lines.append(line)
            anchors.append(anchor)
        return dict(
            ids=ids,
            lines=lines,
            anchors=anchors,
            order=chosen,
            prior=seed.round(5).tolist(),
            rank=rank.round(5).tolist(),
        )
