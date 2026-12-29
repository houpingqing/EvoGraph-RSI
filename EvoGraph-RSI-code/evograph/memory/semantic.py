"""Embed query, all four candidate hypotheses and local transcript windows once per video."""

import os
from pathlib import Path
import numpy as np
from evograph.memory.graph import Graph, folds
from evograph.memory.evidence import windows

CACHE = Path("semantic_cache")


def main():
    import torch
    from transformers import AutoTokenizer, AutoModel

    name = os.getenv("BGE_DIR", "BAAI/bge-m3")
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        AutoModel.from_pretrained(
            name, dtype=torch.float16 if device == "cuda" else torch.float32
        )
        .eval()
        .to(device)
    )
    tok = AutoTokenizer.from_pretrained(name)

    @torch.inference_mode()
    def encode(texts):
        batch = tok(
            texts, padding=True, max_length=192, truncation=True, return_tensors="pt"
        ).to(device)
        x = model(**batch).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(x, dim=1).cpu().numpy()

    CACHE.mkdir(exist_ok=True)
    for i, v in enumerate(sum(folds(), []), 1):
        path = CACHE / (v + ".npy")
        if path.exists():
            continue
        g = Graph(Path("private") / v)
        queries = [
            q["question"] + extra
            for q in g.questions
            for extra in [""] + [" " + s[3:] for s in q["options"]]
        ]
        texts = queries + [s for _, s, _ in windows(g)]
        x = np.concatenate(
            [encode(texts[k : k + 48]) for k in range(0, len(texts), 48)]
        )
        scores = x[:15].reshape(3, 5, -1) @ x[15:].T
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, scores)
        tmp.replace(path)
        print(i, v, scores.shape, flush=True)


if __name__ == "__main__":
    main()
