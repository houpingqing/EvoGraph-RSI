"""Reproduce the two transfer evaluations without video files or network calls."""

import gzip
import json
from hashlib import sha256
from evograph.io import load
from evograph.transfer.evaluate import score_external


def replay(folder, out):
    checks = load(folder / "checksums.json")
    out.mkdir(exist_ok=True, parents=True)
    for name, n, tag in [
        ("mme_sm", 1800, "Video-MME Short+Medium"),
        ("lvb3600", 564, "LongVideoBench-3600s"),
    ]:
        p = folder / (name + ".json.gz")
        raw = p.read_bytes()
        if sha256(raw).hexdigest() != checks[p.name]:
            raise ValueError(f"Checksum mismatch for {p}")
        rows = json.loads(gzip.decompress(raw))
        if len(rows) != n or len(set(r["video_id"] for r in rows)) != n // 3:
            raise ValueError(f"Incomplete transfer bank {p}")
        score_external(
            rows, tag, out / f"ext_{name}.csv", out / f"ext_{name}_paired.csv"
        )
