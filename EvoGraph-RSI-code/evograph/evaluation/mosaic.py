"""Package 18 live EvoGraph-RSI observations (12 base + 4 HD + 2 text2k), run 3-fold CV, and score."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from evograph.memory.graph import folds
from evograph.collection.base import RUN
from evograph.collection.hd import RUN_HD, HD_VIEWS, digest as digest_hd
from evograph.collection.transcript import RUN_TEXT, TEXT_VIEWS, digest as digest_text
from evograph.evolution.mosaic import (
    GENERATIONS,
    PROTOCOL,
    VIEWS,
    aggregate,
    apply_plans,
    certified_stop,
)
from evograph.evolution.objectives import hit
from evograph.evaluation.metrics import paired, permutation, summary, write
from evograph.io import load, save
from evograph.reader.views import EVO_FLAGS, REVIEW_TOKENS, VIEWS as BASE_VIEWS

STORE = Path("evidence/evo.npz")
META = Path("evidence/evo.json")
FREEZE = Path("evidence/evo_rules.json")
RESULTS = Path("results_evo")
INDEX = np.arange(900)
FULL = np.full(900, 3, dtype=int)


def package(data_dir):
    import pyarrow.parquet as pq

    m_base = load(RUN / "manifest.json")
    m_hd = load(RUN_HD / "manifest.json")
    m_txt = load(RUN_TEXT / "manifest.json")
    assert m_base["views"] == list(BASE_VIEWS)
    assert m_hd["source"] == digest_hd() and m_hd["views"] == list(HD_VIEWS)
    assert m_txt["source"] == digest_text() and m_txt["views"] == list(TEXT_VIEWS)
    assert list(VIEWS) == list(BASE_VIEWS) + list(HD_VIEWS) + list(TEXT_VIEWS)

    metadata = {
        r["question_id"]: r
        for r in pq.read_table(data_dir / "test-00000-of-00001.parquet").to_pylist()
        if r["duration"] == "long"
    }
    rows, seen = [], set()
    for i, v in enumerate(sum(folds(), [])):
        b_base = load(RUN / (v + ".json"))
        b_hd = load(RUN_HD / (v + ".json"))
        b_txt = load(RUN_TEXT / (v + ".json"))
        assert len(b_base) == len(b_hd) == len(b_txt) == 3
        for rb, rh, rt in zip(b_base, b_hd, b_txt):
            assert rb["qid"] == rh["qid"] == rt["qid"]
            q = metadata[rb["qid"]]
            assert rb["qid"] not in seen and q["videoID"] == v
            seen.add(rb["qid"])
            gold = "ABCD".index(q["answer"])
            ix = [gold] + [k for k in range(4) if k != gold]
            views = rb["views"] + rh["views"] + rt["views"]
            assert len(views) == len(VIEWS)
            p = np.array([a["prob"] for a in views], dtype=float)
            tokens = np.array([a["tokens"] for a in views], dtype=int)
            assert (tokens[1:16] == REVIEW_TOKENS).all()
            assert (tokens[16:] <= REVIEW_TOKENS).all() and (tokens[16:] > 0).all()
            rows.append(
                dict(
                    fold=i // 100,
                    p=p[:, ix],
                    tokens=tokens,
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
    assert len(seen) == len(metadata) == 900
    x = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    STORE.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(STORE, **x)
    save(
        META,
        dict(
            manifest_base=m_base,
            manifest_hd=m_hd,
            manifest_text=m_txt,
            sha256=sha256(STORE.read_bytes()).hexdigest(),
            requests=len(rows) * len(VIEWS),
            prompt_tokens=int(x["tokens"].sum()),
        ),
    )


def read_store(store_path=STORE, meta_path=META, check_manifest=True):
    if check_manifest and meta_path.exists():
        meta = load(meta_path)
        assert meta["sha256"] == sha256(store_path.read_bytes()).hexdigest()
    with np.load(store_path, allow_pickle=False) as z:
        x = dict(z)
    p = x["p"]
    assert p.shape == (900, len(VIEWS), 4) and np.allclose(p.sum(2), 1.0, atol=3e-6)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert np.all(x["fold"] == INDEX // 300)
    assert (x["tokens"][:, 1:16] == REVIEW_TOKENS).all()
    assert (x["tokens"][:, 16:] <= REVIEW_TOKENS).all()
    return x


def eval_static(x, pair):
    """Evaluate a fixed pair (v2, v3) with standard equal-weight 3-read linear average."""
    agg = dict(w=[1.0, 1.0, 1.0], gamma=0.0, mode="linear")
    obs = x["p"][:, [0, pair[0], pair[1]]]
    prob = aggregate(obs, agg)
    safe = certified_stop(obs[:, :2], agg)
    p2 = obs[:, :2].mean(axis=1)
    prob_safe = np.where(safe[:, None], p2, prob)
    assert np.all(hit(prob) == hit(prob_safe))
    tok_full = (
        x["tokens"][INDEX, 0]
        + x["tokens"][INDEX, pair[0]]
        + x["tokens"][INDEX, pair[1]]
    )
    tok_safe = tok_full - np.where(safe, x["tokens"][INDEX, pair[1]], 0)
    return prob, FULL, tok_full, safe, prob_safe, FULL - safe.astype(int), tok_safe


def score_all(x, plans, dest):
    dest.mkdir(exist_ok=True, parents=True)
    runs = {}

    def rec(name, prob, calls, toks):
        runs[name] = dict(prob=prob, reads=calls, tokens=toks)

    rec("first", x["p"][:, 0], np.ones(900, dtype=int), x["tokens"][INDEX, 0])
    for bname, pair in [("fixed", [1, 2]), ("cross", [1, 3])]:
        pf, cf, tf, sf, ps, cs, ts = eval_static(x, pair)
        rec(bname, pf, cf, tf)
        rec(bname + "_safe", ps, cs, ts)

    view_diag = []
    for vi, vname in enumerate(VIEWS):
        h_single = hit(x["p"][:, vi])
        view_diag.append(
            dict(
                view=vname,
                index=vi,
                correct=int(h_single.sum()),
                acc=float(100 * h_single.mean()),
                avg_tokens=float(x["tokens"][:, vi].mean()),
            )
        )
    write(dest / "views.csv", view_diag)

    evolved_pairs = None
    for name, fold_plans in plans.items():
        pf, pairs, cf, tf, sc, ps, cs, ts = apply_plans(x, fold_plans)
        assert np.all(hit(pf) == hit(ps)), f"Certified stop mismatch on {name}"
        rec(name, pf, cf, tf)
        if name in ("evograph_rsi", "evo_escalate", "best_single_static"):
            rec(name + "_safe", ps, cs, ts)
        if name == "evograph_rsi":
            evolved_pairs = pairs

    # Reference cross-modal 4-read specialist (visual core [1,11] + 0.65*text2k [16,17]) with multi-step certified stop
    cm_plan = [
        dict(
            test=i,
            history=[],
            program=dict(
                base=[1, 11],
                rules=[],
                agg=dict(w=[0.0, 1.0, 1.0], gamma=0.0, mode="linear"),
                esc=dict(pair=[16, 17], tau=0.80, w_esc=0.65),
            ),
        )
        for i in range(3)
    ]
    pf_cm, _, cf_cm, tf_cm, _, ps_cm, cs_cm, ts_cm = apply_plans(x, cm_plan)
    assert np.all(hit(pf_cm) == hit(ps_cm))
    rec("cross_modal_4read", pf_cm, cf_cm, tf_cm)
    rec("cross_modal_4read_safe", ps_cm, cs_cm, ts_cm)

    traj = []
    for g in range(GENERATIONS + 1):
        pg, _, cg, tg, scg, _, csg, tsg = apply_plans(
            x, plans["evograph_rsi"], max_gen=g
        )
        if g == 1:
            rec("evo_1round", pg, cg, tg)
        st = summary(dict(prob=pg, reads=cg, tokens=tg), x)
        traj.append(
            dict(
                generation=g,
                correct=st["correct"],
                acc=st["acc"],
                macro_task=st["macro_task"],
                brier=st["brier"],
                ece=st["ece"],
                avg_calls=st["avg_calls"],
                safe_avg_calls=float(csg.mean()),
                total_tokens=int(tg.sum()),
                safe_tokens=int(tsg.sum()),
                safe_saved=int(scg.sum()),
            )
        )
    write(dest / "rounds.csv", traj)

    good = {k: hit(r["prob"]) for k, r in runs.items()}
    stats = {
        k: dict(method=k, **summary(r, x), total_tokens=int(r["tokens"].sum()))
        for k, r in runs.items()
    }
    write(dest / "metrics.csv", list(stats.values()))

    prim = PROTOCOL["primary"]
    pair_list = [
        ("evograph_rsi", k)
        for k in prim
        + [
            "first",
            "evo_no_fine",
            "evo_no_agg",
            "evo_no_route",
            "evo_no_gate",
            "evo_random",
            "evo_escalate",
        ]
    ]
    pair_list.extend(
        [
            ("cross_modal_4read", "fixed"),
            ("cross_modal_4read", "cross"),
            ("evo_escalate", "fixed"),
            ("evo_escalate", "cross"),
        ]
    )
    pvals, holm = permutation([good[a] - good[b] for a, b in pair_list[: len(prim)]])
    rng = np.random.default_rng(819)
    boot = np.concatenate(
        [i * 100 + rng.integers(100, size=(10000, 100)) for i in range(3)], axis=1
    )
    effects = [
        dict(
            left=a,
            right=b,
            **paired(good[a], good[b], boot),
            p=pvals[i] if i < len(prim) else "",
            holm=holm[i] if i < len(prim) else "",
        )
        for i, (a, b) in enumerate(pair_list)
    ]
    write(dest / "paired.csv", effects)

    groups = []
    subsets = dict(
        domain=x["domain"],
        task=x["task"],
        first_rank=x["first_rank"],
        fold=x["fold"] + 1,
        cues=x["windows"] > 0,
    )
    for field, values in subsets.items():
        for level in np.unique(values):
            mask = values == level
            groups.append(
                dict(
                    field=field,
                    value=level,
                    n=int(mask.sum()),
                    **{k: float(100 * v[mask].mean()) for k, v in good.items()},
                )
            )
    write(dest / "groups.csv", groups)

    items = []
    for i in INDEX:
        row = dict(
            video=int(i // 3 + 1),
            item=int(i % 3 + 1),
            fold=int(x["fold"][i] + 1),
            task=str(x["task"][i]),
            domain=str(x["domain"][i]),
            first_rank=int(x["first_rank"][i]),
            read2=VIEWS[int(evolved_pairs[i, 0])],
            read3=VIEWS[int(evolved_pairs[i, 1])],
        )
        for k in [
            "first",
            "fixed",
            "cross",
            "best_single_static",
            "evograph_rsi",
            "evo_escalate",
            "evo_escalate_safe",
            "cross_modal_4read_safe",
        ]:
            row[k] = int(good[k][i])
            row[k + "_calls"] = int(runs[k]["reads"][i])
        items.append(row)
    write(dest / "items.csv", items)

    save(
        dest / "audit.json",
        dict(
            n=900,
            videos=300,
            views=list(VIEWS),
            certificate_mismatches=int(
                (good["evograph_rsi"] != good["evograph_rsi_safe"]).sum()
            )
            + int((good["evo_escalate"] != good["evo_escalate_safe"]).sum())
            + int((good["cross_modal_4read"] != good["cross_modal_4read_safe"]).sum()),
            calls_saved_vs_fixed=int(
                runs["fixed"]["reads"].sum() - runs["evograph_rsi_safe"]["reads"].sum()
            ),
            tokens_saved_vs_fixed=int(
                runs["fixed"]["tokens"].sum()
                - runs["evograph_rsi_safe"]["tokens"].sum()
            ),
            esc_safe_saved_calls=int(
                runs["evo_escalate"]["reads"].sum()
                - runs["evo_escalate_safe"]["reads"].sum()
            ),
            esc_safe_saved_tokens=int(
                runs["evo_escalate"]["tokens"].sum()
                - runs["evo_escalate_safe"]["tokens"].sum()
            ),
            cm_safe_saved_calls=int(
                runs["cross_modal_4read"]["reads"].sum()
                - runs["cross_modal_4read_safe"]["reads"].sum()
            ),
            cm_safe_saved_tokens=int(
                runs["cross_modal_4read"]["tokens"].sum()
                - runs["cross_modal_4read_safe"]["tokens"].sum()
            ),
            accepted_per_fold=[
                sum(h["accept"] for h in pl["history"]) for pl in plans["evograph_rsi"]
            ],
            final_programs=[pl["program"] for pl in plans["evograph_rsi"]],
            escalate_programs=[pl["program"] for pl in plans["evo_escalate"]],
        ),
    )
    return stats, effects
