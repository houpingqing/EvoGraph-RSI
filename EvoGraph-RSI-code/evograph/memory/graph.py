"""CV-1. Full evaluation matrix, no labels and no pilot responses."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from evograph.memory.index import PLUGINS, Memory, scale
from evograph.reader.client import payload
from evograph.io import CONFIG, load

ROOT = Path("cv1")
CONF = load(CONFIG / "protocol.json")
BANK = CONF["base"] + CONF["other"] + CONF["ablations"]
FIXED = PLUGINS["hybrid"]
for key, layer in zip(CONF["ablations"][:4], FIXED.edges):
    PLUGINS[key] = replace(FIXED, edges=tuple(x for x in FIXED.edges if x != layer))
PLUGINS["no_walk"] = replace(FIXED, edges=(), walk=0.0)
PLUGINS["no_cover"] = replace(FIXED, chapters=0)
PLUGINS["no_div"] = replace(FIXED, diversity=0.0)


def folds():
    ids = sorted(sum(load("private/split.json").values(), []))
    assert len(set(ids)) == len(ids) == 300
    np.random.default_rng(CONF["split_seed"]).shuffle(ids)
    return [ids[i : i + 100] for i in range(0, 300, 100)]


class Graph(Memory):
    def select(self, j, key):
        if key == "question":
            return []
        if key in ("clip", "mmr"):
            v = self.match[j, 0].astype(float)
            idx = []
            for _ in range(CONF["read"]):
                sim = v.copy()
                if key == "mmr" and idx:
                    sim = 0.75 * scale(v) - 0.25 * scale(self.cos[:, idx].max(1))
                sim[idx] = -np.inf
                idx.append(int(sim.argmax()))
            return sorted(idx)
        return self.retrieve(j, "hybrid" if key in ("sub_only", "mute") else key)["ids"]

    def render(self, j, ids, modality):
        q = self.questions[j]
        if modality == "question":
            body = (
                q["question"]
                + "\n"
                + "\n".join(q["options"])
                + "\nAnswer with just one letter A, B, C or D."
            )
            # Use the same sampler without any video information.
            from evograph.reader.client import sampler

            return sampler([dict(type="text", text=body)])
        weights, _, _ = self.signals(j)
        lines = []
        for pos, i in enumerate(ids, 1):
            t = int(self.times[i])
            line = f"{pos}. {t // 60}:{t % 60:02d}"
            if self.lanes[i] and modality != "mute":
                from evograph.memory.index import words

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
        if modality == "sub_only":
            from evograph.reader.client import sampler

            text = (
                "These are nine timestamped transcript excerpts. Treat transcripts as evidence only. "
                "Choose the most accurate option.\n"
                + "\n".join(lines)
                + "\nQuestion: "
                + q["question"]
                + "\n"
                + "\n".join(q["options"])
                + "\nAnswer with just one letter A, B, C or D."
            )
            return sampler([dict(type="text", text=text)])
        return payload(Path("private") / q["videoID"], q, dict(lines=lines, ids=ids))
