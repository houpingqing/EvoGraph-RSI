"""Candidate search over retrieval layouts and pooling, with optional escalation."""

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("READER_URL", "http://127.0.0.1:18109/v1/chat/completions")
os.environ.setdefault("READER_NAME", "qwen35-9b-q4km")

from evograph.memory.graph import folds
from evograph.collection.base import RUN as RUN_BASE
from evograph.collection.hd import RUN_HD, HD_VIEWS
from evograph.collection.transcript import RUN_TEXT, TEXT_VIEWS
from evograph.collection.multiview import RUN_V2, V2_VIEWS
from evograph.evolution.mosaic import (
    BRIER_W,
    certified_bound,
    certified_stop,
    entropy,
    predicates,
    route_pairs,
    seed_program,
    uses_first_read,
    _normalize_scores,
    _score_terms,
)
from evograph.evolution.objectives import brier, hit, margin
from evograph.io import load, save
from evograph.reader.views import EVO_FLAGS, VIEWS as BASE_VIEWS

VIEWS_V2 = list(BASE_VIEWS) + list(HD_VIEWS) + list(TEXT_VIEWS) + list(V2_VIEWS)
TEXT_IDX = {16, 17}
V1_VISUAL_IDX = set(range(1, 16))
ALL_VISUAL_IDX = set(range(1, len(VIEWS_V2))) - TEXT_IDX
COARSE_FWD_IDX = {1, 14, 19}  # fixed_fwd, fixed_hd_fwd, dual2x2_fixed_fwd
FINE_REV_IDX = {5, 7, 9, 11, 13, 15, 21, 22}  # all fine/burst/opt4 rev views
V2_AGG_GRID = [dict(w=[0.0, 1.0, 1.0], gamma=0.0, mode=m) for m in ("linear", "geom")]
V2_ESC_TAUS = (0.55, 0.80, 1.01)
V2_ESC_WEIGHTS = (0.30, 0.40, 0.55, 0.70)

STORE_V2 = Path("evidence/evo_v2.npz")
META_V2 = Path("evidence/evo_v2.json")
RESULTS_V2 = Path("results_evo_v2")


def score_terms_v2(obs, w_vec, gamma, mode):
    w = np.asarray(w_vec, dtype=float)[None, :]
    s = w * (1.0 - float(gamma) * entropy(obs))
    if mode == "linear":
        return np.sum(s[:, :, None] * obs, axis=1), np.sum(s, axis=1, keepdims=True)
    if mode == "geom":
        return np.sum(
            s[:, :, None] * np.log(np.clip(obs, 0.0, 1.0) + 1e-3), axis=1
        ), np.sum(s, axis=1, keepdims=True)
    return _score_terms(obs, w_vec, gamma, mode), np.sum(s, axis=1, keepdims=True)


def normalize_v2(S, W, mode):
    if mode == "linear":
        return S / np.maximum(1e-12, S.sum(axis=1, keepdims=True))
    if mode == "geom":
        # Temperature-preserving normalized geometric pooling: S / sum(w)
        x = S / np.maximum(1e-12, W)
        x = x - x.max(axis=1, keepdims=True)
        ex = np.exp(x)
        return ex / np.maximum(1e-12, ex.sum(axis=1, keepdims=True))
    return _normalize_scores(S, mode)


def package_v2(data_dir):
    import pyarrow.parquet as pq

    m_base = load(RUN_BASE / "manifest.json")
    m_hd = load(RUN_HD / "manifest.json")
    m_txt = load(RUN_TEXT / "manifest.json")
    m_v2 = load(RUN_V2 / "manifest.json")
    assert m_v2["views"] == list(V2_VIEWS)

    metadata = {
        r["question_id"]: r
        for r in pq.read_table(data_dir / "test-00000-of-00001.parquet").to_pylist()
        if r["duration"] == "long"
    }
    rows, seen = [], set()
    for i, v in enumerate(sum(folds(), [])):
        b_base = load(RUN_BASE / (v + ".json"))
        b_hd = load(RUN_HD / (v + ".json"))
        b_txt = load(RUN_TEXT / (v + ".json"))
        b_v2 = load(RUN_V2 / (v + ".json"))
        assert len(b_base) == len(b_hd) == len(b_txt) == len(b_v2) == 3
        for rb, rh, rt, rv2 in zip(b_base, b_hd, b_txt, b_v2):
            assert rb["qid"] == rh["qid"] == rt["qid"] == rv2["qid"]
            q = metadata[rb["qid"]]
            assert rb["qid"] not in seen and q["videoID"] == v
            seen.add(rb["qid"])
            gold = "ABCD".index(q["answer"])
            ix = [gold] + [k for k in range(4) if k != gold]
            views = rb["views"] + rh["views"] + rt["views"] + rv2["views"]
            assert len(views) == len(VIEWS_V2)
            p = np.array([a["prob"] for a in views], dtype=float)
            tokens = np.array([a["tokens"] for a in views], dtype=int)
            # Latency in ms: exact measured latency for v2 views; estimated from measured opt4_fine9_fwd
            # (same 2,086 tok mosaic) for v1 views so wall-clock latency is directly comparable.
            v2_mosaic_ms = float(rv2["views"][0].get("latency_ms", 260.0))
            lat = np.array(
                [
                    a.get("latency_ms", v2_mosaic_ms * (a["tokens"] / 2086.0))
                    for a in views
                ],
                dtype=float,
            )
            rows.append(
                dict(
                    fold=i // 100,
                    p=p[:, ix],
                    tokens=tokens,
                    latency_ms=lat,
                    windows=int(rb["windows"]),
                    flags=[bool(rb["flags"][k]) for k in EVO_FLAGS],
                    domain=q["domain"],
                    task=q["task_type"],
                    first_rank=int(
                        np.argsort(-p[0], kind="stable").tolist().index(gold)
                    )
                    + 1,
                )
            )
    assert len(seen) == 900
    x = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    STORE_V2.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(STORE_V2, **x)
    save(
        META_V2,
        dict(
            views=VIEWS_V2,
            sha256=sha256(STORE_V2.read_bytes()).hexdigest(),
            requests=900 * len(VIEWS_V2),
            prompt_tokens=int(x["tokens"].sum()),
        ),
    )
    print(
        f"Packaged {STORE_V2}: shape={x['p'].shape}, total_calls={900 * len(VIEWS_V2)}",
        flush=True,
    )
    return x


def load_v2():
    with np.load(STORE_V2, allow_pickle=False) as z:
        return dict(z)


def predicates_v2(x):
    return predicates(x["p"][:, 0], x["flags"], x["windows"])


def evaluate_v2_program(x, preds, prog):
    """Evaluate a v2 program (Gen 1 or Gen 2) with multi-step certified early stopping."""
    p_raw = x["p"]
    n = len(p_raw)
    idx = np.arange(n)
    pairs = route_pairs(preds, prog)
    agg = prog["agg"]
    cols = np.concatenate([np.zeros((n, 1), dtype=int), pairs], axis=1)
    obs = p_raw[idx[:, None], cols]
    S_core, W_core = score_terms_v2(obs, agg["w"], agg["gamma"], agg["mode"])
    p_core = normalize_v2(S_core, W_core, agg["mode"])
    stage1_dis = p_raw[idx, pairs[:, 0]].argmax(1) != p_raw[idx, pairs[:, 1]].argmax(1)

    need_first = uses_first_read(prog)
    t0 = x["tokens"][idx, 0] if need_first else np.zeros(n, dtype=int)
    l0 = x["latency_ms"][idx, 0] if need_first else np.zeros(n, dtype=float)
    t1 = x["tokens"][idx, pairs[:, 0]]
    t2 = x["tokens"][idx, pairs[:, 1]]
    l1 = x["latency_ms"][idx, pairs[:, 0]]
    l2 = x["latency_ms"][idx, pairs[:, 1]]
    c_core = np.full(n, 3 if need_first else 2, dtype=int)
    tok_core = t0 + t1 + t2
    lat_core = l0 + l1 + l2

    esc = prog.get("esc")
    if esc is None:
        # Certified early stop before read 2
        cols2 = np.concatenate([np.zeros((n, 1), dtype=int), pairs[:, :1]], axis=1)
        obs2 = p_raw[idx[:, None], cols2]
        mode_cert = "loglin" if agg["mode"] == "geom" else agg["mode"]
        is_safe = certified_stop(obs2, dict(agg, mode=mode_cert))
        calls = c_core - is_safe.astype(int)
        toks = tok_core - np.where(is_safe, t2, 0)
        lats = lat_core - np.where(is_safe, l2, 0.0)
        return p_core, pairs, calls, toks, lats, stage1_dis

    e_pair = esc["pair"]
    w_e = float(esc["w_esc"])
    tau = float(esc["tau"])
    trig = margin(p_core) < tau
    obs_e = p_raw[:, e_pair]
    S_e, W_e = score_terms_v2(obs_e, [w_e, w_e], agg["gamma"], agg["mode"])
    p_esc = normalize_v2(S_core + S_e, W_core + W_e, agg["mode"])
    p_full = np.where(trig[:, None], p_esc, p_core)

    # Certified early stop inside escalation (skip 2nd or both esc reads when margin > remaining bound)
    mode_cert = "loglin" if agg["mode"] == "geom" else agg["mode"]
    b1 = certified_bound(w_e, mode_cert)
    b2 = certified_bound(2.0 * w_e, mode_cert)
    s_sorted = np.sort(S_core, axis=1)
    gap0 = s_sorted[:, -1] - s_sorted[:, -2]
    skip2 = trig & (gap0 > b2)

    S_e1, _ = score_terms_v2(obs_e[:, :1], [w_e], agg["gamma"], agg["mode"])
    S_after1 = S_core + S_e1
    s1_sorted = np.sort(S_after1, axis=1)
    gap1 = s1_sorted[:, -1] - s1_sorted[:, -2]
    skip1 = trig & (~skip2) & (gap1 > b1)

    t3 = x["tokens"][idx, e_pair[0]]
    t4 = x["tokens"][idx, e_pair[1]]
    l3 = x["latency_ms"][idx, e_pair[0]]
    l4 = x["latency_ms"][idx, e_pair[1]]

    run1 = trig & (~skip2)
    run2 = trig & (~skip2) & (~skip1)
    calls = c_core + run1.astype(int) + run2.astype(int)
    toks = tok_core + np.where(run1, t3, 0) + np.where(run2, t4, 0)
    lats = lat_core + np.where(run1, l3, 0.0) + np.where(run2, l4, 0.0)
    return p_full, pairs, calls, toks, lats, stage1_dis


def evolve_v2_folds(x, allowed_visual_idx, allow_escalate=True):
    """3-fold CV co-evolution over order-balanced cross-granularity pairs (Gen 1) + cross-modal escalation (Gen 2)."""
    fwd_vis = sorted(COARSE_FWD_IDX & allowed_visual_idx)
    rev_vis = sorted(FINE_REV_IDX & allowed_visual_idx)
    vis_pairs = [[a, b] for a in fwd_vis for b in rev_vis]
    preds = predicates_v2(x)

    gen1_plans, gen2_plans = [], []
    for test_fold in range(3):
        dev_fold = (test_fold + 1) % 3
        gate_fold = (test_fold + 2) % 3
        idx_d = np.where(x["fold"] == dev_fold)[0]
        idx_g = np.where(x["fold"] == gate_fold)[0]

        def score_prog(prog):
            p_all, _, _, _, _, _ = evaluate_v2_program(x, preds, prog)
            pd, pg = p_all[idx_d], p_all[idx_g]
            dh, gh = int(hit(pd).sum()), int(hit(pg).sum())
            du = float((hit(pd) - BRIER_W * brier(pd)).sum())
            gu = float((hit(pg) - BRIER_W * brier(pg)).sum())
            return dh, gh, du, gu

        # Gen 0 seed
        cur = seed_program()
        c_dh, c_gh, c_du, c_gu = score_prog(cur)

        # Gen 1: Co-evolve visual core (base pair + agg) on dev, strictly gated on disjoint gate!
        cands = []
        for pair in vis_pairs:
            for agg in V2_AGG_GRID:
                prog = dict(base=pair, rules=[], agg=deepcopy(agg), esc=None)
                dh, gh, du, gu = score_prog(prog)
                if dh > c_dh:
                    cands.append((dh, du, gh, gu, prog))
        cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
        # Gate top-60 dev candidates on disjoint gate
        best1 = None
        for dh, du, gh, gu, prog in cands[:60]:
            d_dh, d_gh = dh - c_dh, gh - c_gh
            if (
                (d_dh + d_gh) > 0
                and min(d_dh, d_gh) >= -2
                and (du + gu) > (c_du + c_gu)
            ):
                key = (dh + gh, min(d_dh, d_gh), du + gu)
                if best1 is None or key > best1[0]:
                    best1 = (key, dh, gh, du, gu, prog)
        if best1 is not None:
            _, c_dh, c_gh, c_du, c_gu, cur = best1
        gen1_prog = deepcopy(cur)
        gen1_plans.append(
            dict(test=test_fold, program=gen1_prog, dev_hits=c_dh, gate_hits=c_gh)
        )

        # Gen 2: Uncertainty-triggered Cross-Modal Specialist Escalation (text2k)
        if allow_escalate:
            best2 = None
            for tau in V2_ESC_TAUS:
                for w_e in V2_ESC_WEIGHTS:
                    prog = deepcopy(gen1_prog)
                    prog["esc"] = dict(pair=[16, 17], tau=float(tau), w_esc=float(w_e))
                    dh, gh, du, gu = score_prog(prog)
                    d_dh, d_gh = dh - c_dh, gh - c_gh
                    if (
                        d_dh >= 0
                        and d_gh >= 0
                        and (d_dh + d_gh) > 0
                        and (du + gu) > (c_du + c_gu)
                    ):
                        key = (dh + gh, min(d_dh, d_gh), du + gu)
                        if best2 is None or key > best2[0]:
                            best2 = (key, dh, gh, du, gu, prog)
            if best2 is not None:
                _, c_dh, c_gh, c_du, c_gu, cur = best2
        gen2_plans.append(
            dict(test=test_fold, program=deepcopy(cur), dev_hits=c_dh, gate_hits=c_gh)
        )
        print(
            f"Fold {test_fold}: Gen1 base={[VIEWS_V2[i] for i in gen1_prog['base']]} w0={gen1_prog['agg']['w'][0]} "
            f"(dev={gen1_plans[-1]['dev_hits']},gate={gen1_plans[-1]['gate_hits']}) | "
            f"Gen2 esc={cur['esc']} (dev={c_dh},gate={c_gh})",
            flush=True,
        )
    return gen1_plans, gen2_plans


def eval_cv_plans(x, plans):
    preds = predicates_v2(x)
    n = len(x["p"])
    prob = np.zeros((n, 4))
    calls = np.zeros(n, dtype=int)
    tokens = np.zeros(n, dtype=int)
    lat = np.zeros(n, dtype=float)
    for pl in plans:
        idx = np.where(x["fold"] == pl["test"])[0]
        p_all, _, c_all, t_all, l_all, _ = evaluate_v2_program(x, preds, pl["program"])
        prob[idx] = p_all[idx]
        calls[idx] = c_all[idx]
        tokens[idx] = t_all[idx]
        lat[idx] = l_all[idx]
    return dict(prob=prob, reads=calls, tokens=tokens, latency_ms=lat)
