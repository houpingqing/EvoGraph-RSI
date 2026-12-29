"""EvoGraph-RSI: Co-Evolutionary Multi-Operator RSI over Cross-Modal Hierarchical Video Memory.

A harness program H = (base, agg, esc, rules) co-evolves four coupled components starting
from Generation 0 (Coarse Fixed 3-Read: base=[1,2], w=[1,1,1], esc=None, rules=[]):
  1. base  : order-debiased core review pair [v1_fwd, v2_rev]
  2. agg   : calibrated order-balanced confidence-weighted pooling {w:[w0,w1,w2], gamma, mode}
  3. esc   : optional uncertainty-triggered cross-modal escalation {pair:[v3_fwd,v4_rev], tau, w_esc}
  4. rules : ordered causal pre-read-2 conditional routing rules [(pred, pol, [v1, v2]), ...]

Key RSI innovations:
  - MUT_CO_EVOLVE: joint (base, agg) co-mutation escapes epistasis between view upgrades and
    noisy-first pruning (w0 -> 0 for exact 1:1 fwd/rev order balance).
  - MUT_ESCALATE: evolves an orthogonal second order-debiased specialist pair (e.g. dense
    2k-token transcript specialist) triggered when core margin < tau.
  - Risk-Aware Multi-Operator Validation Gate: low-DOF global edits (co_evolve, escalate, agg)
    require strong combined dev+gate gain with bounded worst-block drawdown, while high-DOF
    local routing rules require strict zero-regression on both disjoint dev and gate blocks.
  - Multi-Step Generalized Certified Early Stopping: skips 1 or 2 remaining reads whenever the
    current weighted margin strictly exceeds the remaining weight upper bound (0 answer flips).

The held-out test fold is strictly discarded before computing any predicates or utilities.
"""

from copy import deepcopy
import numpy as np

from evograph.evolution.objectives import margin, brier, hit
from evograph.io import CONFIG, load
from evograph.reader.views import EVO_FLAGS

PROTOCOL = load(CONFIG / "evo_protocol.json")
VIEWS = PROTOCOL["views"]
COARSE_VIEWS = set(PROTOCOL["coarse_views"])
HD_VIEWS = set(PROTOCOL["hd_views"])
TEXT_VIEWS = set(PROTOCOL["text_views"])
INITIAL_PAIR = list(PROTOCOL["initial_pair"])
GENERATIONS = int(PROTOCOL["generations"])
MIN_SUPPORT = int(PROTOCOL["min_support"])
BRIER_W = float(PROTOCOL["brier_weight"])
COMP_PEN = float(PROTOCOL["complexity_penalty"])
LOG_EPS = 1e-3

FWD_VIEWS = [i for i, n in enumerate(VIEWS) if i > 0 and n.endswith("_fwd")]
REV_VIEWS = [i for i, n in enumerate(VIEWS) if i > 0 and n.endswith("_rev")]
ALL_PAIRS = [[a, b] for a in FWD_VIEWS for b in REV_VIEWS]
NO_TEXT_PAIRS = [
    [a, b] for a, b in ALL_PAIRS if a not in TEXT_VIEWS and b not in TEXT_VIEWS
]
COARSE_PAIRS = [[a, b] for a, b in ALL_PAIRS if a in COARSE_VIEWS and b in COARSE_VIEWS]

FIRST_PREDS = {
    "uncertain",
    "very_uncertain",
    "confident",
    "high_entropy",
    "temporal_uncertain",
    "detail_uncertain",
    "fine_uncertain",
}

# Compact co-evolution aggregation grid (used by MUT_CO_EVOLVE for fast epistasis escape)
CO_AGG_GRID = [
    dict(w=[w0, 1.0, 1.0], gamma=g, mode=m)
    for w0 in (0.0, 0.5, 1.0)
    for g in (0.0, 0.25)
    for m in ("linear", "loglin")
]

# Full bounded aggregation grid (used by MUT_AGG)
AGG_GRID = [
    dict(w=[w0, w1, w2], gamma=g, mode=m)
    for w0 in (0.0, 0.25, 0.50, 1.0)
    for w1 in (0.85, 1.0, 1.15)
    for w2 in (0.85, 1.0, 1.15)
    for g in (0.0, 0.25, 0.50)
    for m in ("linear", "loglin")
]

ESC_TAUS = (0.55, 0.80, 1.01)
ESC_WEIGHTS = (0.50, 0.65, 0.75, 0.90)


def seed_program():
    """Generation 0: standard Coarse Fixed 3-Read with equal-weight linear average."""
    return dict(
        base=list(INITIAL_PAIR),
        rules=[],
        agg=dict(w=[1.0, 1.0, 1.0], gamma=0.0, mode="linear"),
        esc=None,
    )


def uses_first_read(program):
    if float(program["agg"]["w"][0]) > 0.0:
        return True
    return any(r[0] in FIRST_PREDS for r in program["rules"])


def entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1.0)
    return -np.sum(p * np.log(p), axis=-1) / np.log(4.0)


def predicates(first, flags, windows):
    out = {name: flags[:, k].astype(bool) for k, name in enumerate(EVO_FLAGS)}
    m = margin(first)
    ent = entropy(first)
    out.update(
        uncertain=m < 0.25,
        very_uncertain=m < 0.12,
        confident=m > 0.70,
        high_entropy=ent > 0.65,
        few_cues=windows < 50,
        many_cues=windows >= 180,
    )
    out.update(
        temporal_uncertain=out["temporal"] & out["uncertain"],
        detail_uncertain=out["detail"] & out["uncertain"],
        speech_text_rich=out["speech"] & out["text_rich"],
        fine_uncertain=out["fine_peak_strong"] & out["uncertain"],
        global_many_cues=out["global_view"] & out["many_cues"],
        visual_detail=out["visual_peak"] & out["detail"],
    )
    return out


def route_pairs(preds, program):
    n = len(next(iter(preds.values())))
    pairs = np.tile(np.asarray(program["base"], dtype=int), (n, 1))
    for pred_name, polarity, pair in program["rules"]:
        mask = preds[pred_name] == bool(polarity)
        pairs[mask] = pair
    return pairs


def _score_terms(obs, w_vec, gamma, mode):
    """Unnormalized additive score vector S (N, 4) for obs (N, K, 4) and weights w_vec (K,)."""
    w = np.asarray(w_vec, dtype=float)[None, :]
    s = w * (1.0 - float(gamma) * entropy(obs))
    if mode == "linear":
        return np.sum(s[:, :, None] * obs, axis=1)
    if mode == "loglin":
        return np.sum(s[:, :, None] * np.log(np.clip(obs, 0.0, 1.0) + LOG_EPS), axis=1)
    raise ValueError(mode)


def _normalize_scores(S, mode):
    if mode == "linear":
        return S / np.maximum(1e-12, S.sum(axis=1, keepdims=True))
    if mode == "loglin":
        x = S - S.max(axis=1, keepdims=True)
        ex = np.exp(x)
        return ex / np.maximum(1e-12, ex.sum(axis=1, keepdims=True))
    raise ValueError(mode)


def aggregate(obs, agg):
    """Combine K observations (N, K, 4) under calibrated confidence-weighted pooling."""
    S = _score_terms(obs, agg["w"], agg["gamma"], agg["mode"])
    return _normalize_scores(S, agg["mode"])


def certified_bound(w_rem, mode):
    if mode == "linear":
        return float(w_rem)
    if mode == "loglin":
        return float(w_rem) * float(np.log((1.0 + LOG_EPS) / LOG_EPS))
    raise ValueError(mode)


def certified_stop(obs_pre, agg, w_rem=None):
    """Exact certificate: returns True where margin(S_pre) > bound(w_rem), guaranteeing 0 flips."""
    w_all = agg["w"]
    k = obs_pre.shape[1]
    if w_rem is None:
        w_rem = sum(w_all[k:])
    S = _score_terms(obs_pre, w_all[:k], agg["gamma"], agg["mode"])
    return margin(S) > certified_bound(w_rem, agg["mode"])


def evaluate_program(raw, preds, program):
    """Evaluate full program (core + optional cross-modal escalation). Returns (prob, pairs, trig, h, u)."""
    n = len(raw)
    pairs = route_pairs(preds, program)
    idx = np.arange(n)[:, None]
    cols = np.concatenate([np.zeros((n, 1), dtype=int), pairs], axis=1)
    obs_core = raw[idx, cols]
    agg = program["agg"]
    S_core = _score_terms(obs_core, agg["w"], agg["gamma"], agg["mode"])
    p_core = _normalize_scores(S_core, agg["mode"])

    esc = program.get("esc")
    if esc is None:
        trig = np.zeros(n, dtype=bool)
        p = p_core
    else:
        trig = margin(p_core) < float(esc["tau"])
        e_pair = esc["pair"]
        w_e = float(esc["w_esc"])
        obs_esc = raw[:, e_pair]  # (N, 2, 4)
        S_esc = _score_terms(obs_esc, [w_e, w_e], agg["gamma"], agg["mode"])
        p_esc = _normalize_scores(S_core + S_esc, agg["mode"])
        p = np.where(trig[:, None], p_esc, p_core)

    h = hit(p)
    u = h - BRIER_W * brier(p)
    return p, pairs, trig, h, u


def program_complexity(prog):
    return len(prog["rules"]) + (0.5 if prog.get("esc") is not None else 0.0)


def summary_score(h, u, mask, prog):
    return int(h[mask].sum()), float(
        u[mask].sum() - COMP_PEN * program_complexity(prog)
    )


def mutation_key(kind, detail):
    if kind == "co_evolve":
        pair, agg = detail
        return (
            "co_evolve",
            tuple(pair),
            tuple(agg["w"]),
            float(agg["gamma"]),
            agg["mode"],
        )
    if kind == "base":
        return ("base", tuple(detail))
    if kind == "agg":
        return ("agg", tuple(detail["w"]), float(detail["gamma"]), detail["mode"])
    if kind == "escalate":
        if detail is None:
            return ("escalate", None)
        return (
            "escalate",
            tuple(detail["pair"]),
            float(detail["tau"]),
            float(detail["w_esc"]),
        )
    if kind == "add_rule":
        return ("add_rule", detail[0], bool(detail[1]), tuple(detail[2]))
    if kind == "prune_rule":
        return ("prune_rule", int(detail))
    raise ValueError(kind)


def evolve_fold(
    raw,
    flags,
    windows,
    fold,
    test_fold,
    *,
    allow_fine=True,
    allow_text2k=True,
    allow_escalate=True,
    allow_route=True,
    allow_agg=True,
    veto=True,
    random_search=False,
    generations=GENERATIONS,
    max_rules=3,
    seed=2026,
):
    """Run co-evolutionary multi-operator RSI on disjoint dev and gate folds."""
    dev_full = fold == (test_fold + 1) % 3
    gate_full = fold == (test_fold + 2) % 3
    assert not np.any(dev_full & gate_full) and not np.any(
        (dev_full | gate_full) & (fold == test_fold)
    )

    # Strictly discard held-out test fold before computing predicates or utilities
    keep = dev_full | gate_full
    raw_k = raw[keep]
    preds = predicates(raw_k[:, 0], flags[keep], windows[keep])
    dev = dev_full[keep]
    gate = gate_full[keep]

    # Stage 1 core is strictly multimodal (video frames + subtitles);
    # Stage 2 cross-modal escalation invokes the dense-transcript specialist [text2k_fwd, text2k_rev].
    if not allow_fine:
        pair_pool = COARSE_PAIRS
    else:
        pair_pool = NO_TEXT_PAIRS

    eligible_preds = [
        (name, pol, preds[name] == pol)
        for name in preds
        for pol in (True, False)
        if int(((preds[name] == pol) & dev).sum()) >= MIN_SUPPORT
        and int(((preds[name] == pol) & gate).sum()) >= MIN_SUPPORT
    ]

    rng = np.random.default_rng(seed + 97 * test_fold)
    current = seed_program()
    _, cur_pairs, _, cur_h, cur_u = evaluate_program(raw_k, preds, current)
    cur_dh, cur_du = summary_score(cur_h, cur_u, dev, current)
    cur_gh, cur_gu = summary_score(cur_h, cur_u, gate, current)

    tabu = set()
    history = []

    for gen in range(1, generations + 1):
        by_family = {
            "co_evolve": [],
            "base": [],
            "agg": [],
            "escalate": [],
            "add_rule": [],
            "prune_rule": [],
        }

        def safe_calls_mean(cand_prog):
            n_k = len(raw_k)
            idx_k = np.arange(n_k)[:, None]
            pairs_c = route_pairs(preds, cand_prog)
            cols_c = np.concatenate([np.zeros((n_k, 1), dtype=int), pairs_c], axis=1)
            obs_c = raw_k[idx_k, cols_c]
            agg = cand_prog["agg"]
            c_core = 3 if uses_first_read(cand_prog) else 2
            esc = cand_prog.get("esc")
            if esc is None:
                cols2 = np.concatenate(
                    [np.zeros((n_k, 1), dtype=int), pairs_c[:, :1]], axis=1
                )
                is_s = certified_stop(raw_k[idx_k, cols2], agg)
                return float((c_core - is_s.astype(int)).mean())
            S_core = _score_terms(obs_c, agg["w"], agg["gamma"], agg["mode"])
            p_core = _normalize_scores(S_core, agg["mode"])
            trig = margin(p_core) < float(esc["tau"])
            w_e = float(esc["w_esc"])
            skip_both = trig & (
                margin(S_core) > certified_bound(2.0 * w_e, agg["mode"])
            )
            obs_e1 = raw_k[:, esc["pair"][0]][:, None, :]
            S_e1 = _score_terms(obs_e1, [w_e], agg["gamma"], agg["mode"])
            skip_e2 = (
                trig
                & (~skip_both)
                & (margin(S_core + S_e1) > certified_bound(w_e, agg["mode"]))
            )
            eff = c_core + 2 * (trig & (~skip_both) & (~skip_e2)) + (trig & skip_e2)
            return float(eff.mean())

        def add_cand(kind, detail, cand_prog, h, u):
            mkey = mutation_key(kind, detail)
            if mkey in tabu:
                return
            if safe_calls_mean(cand_prog) > 3.0:
                return
            dh, du = summary_score(h, u, dev, cand_prog)
            gh, gu = summary_score(h, u, gate, cand_prog)
            d_du = du - cur_du
            d_dh = dh - cur_dh
            d_gu = gu - cur_gu
            d_gh = gh - cur_gh
            # Cost-aware symmetric cross-block gating:
            # - Cost-reducing/neutral global edits allow bounded drawdown (-3 hits / -3.5 util) across blocks.
            # - Cost-increasing escalation & high-DOF local rules require strict non-negative hits on BOTH blocks.
            if kind in ("co_evolve", "base", "agg"):
                if (d_du + d_gu) > 1.0 and (d_dh + d_gh) >= 2:
                    if (not veto) or (
                        min(d_dh, d_gh) >= -3 and min(d_du, d_gu) >= -3.5
                    ):
                        by_family[kind].append(
                            (
                                round(d_du + d_gu, 9),
                                d_dh + d_gh,
                                d_du,
                                d_dh,
                                kind,
                                detail,
                                cand_prog,
                                mkey,
                                h,
                                u,
                                gh,
                                gu,
                            )
                        )
            elif kind == "escalate":
                if (d_du + d_gu) > 1.5 and (d_dh + d_gh) >= 2:
                    if (not veto) or (
                        d_dh >= 0 and d_gh >= 0 and d_du > 0.0 and d_gu > 0.0
                    ):
                        by_family[kind].append(
                            (
                                round(d_du + d_gu, 9),
                                d_dh + d_gh,
                                d_du,
                                d_dh,
                                kind,
                                detail,
                                cand_prog,
                                mkey,
                                h,
                                u,
                                gh,
                                gu,
                            )
                        )
            else:
                if d_du > 0.5 and d_dh >= 1:
                    by_family[kind].append(
                        (
                            round(d_du, 9),
                            d_dh,
                            d_du,
                            d_dh,
                            kind,
                            detail,
                            cand_prog,
                            mkey,
                            h,
                            u,
                            gh,
                            gu,
                        )
                    )

        # 1. MUT_CO_EVOLVE: joint (base, agg) escape from epistasis (when rules empty)
        if allow_agg and not current["rules"] and current["esc"] is None:
            for pair in pair_pool:
                for agg_c in CO_AGG_GRID:
                    if pair == current["base"] and agg_c == current["agg"]:
                        continue
                    cand = deepcopy(current)
                    cand["base"] = list(pair)
                    cand["agg"] = deepcopy(agg_c)
                    p_c = aggregate(raw_k[:, [0, pair[0], pair[1]]], agg_c)
                    h_c = hit(p_c)
                    u_c = h_c - BRIER_W * brier(p_c)
                    add_cand("co_evolve", (pair, agg_c), cand, h_c, u_c)

        # 2. MUT_BASE: upgrade default order-debiased core pair
        for pair in pair_pool:
            if pair == current["base"]:
                continue
            cand = deepcopy(current)
            cand["base"] = list(pair)
            _, _, _, h_c, u_c = evaluate_program(raw_k, preds, cand)
            add_cand("base", pair, cand, h_c, u_c)

        # 3. MUT_AGG: fine-grained aggregation mutation
        if allow_agg:
            for agg_c in AGG_GRID:
                if agg_c == current["agg"]:
                    continue
                cand = deepcopy(current)
                cand["agg"] = deepcopy(agg_c)
                _, _, _, h_c, u_c = evaluate_program(raw_k, preds, cand)
                add_cand("agg", agg_c, cand, h_c, u_c)

        # 4. MUT_ESCALATE: Stage-2 cross-modal uncertainty-triggered escalation (broad-then-deep:
        #    unlocked after core harness improves past seed, with strict <=3.0 safe-call budget cap).
        if allow_escalate and current != seed_program():
            n_k = len(raw_k)
            idx_k = np.arange(n_k)[:, None]
            cols_c = np.concatenate([np.zeros((n_k, 1), dtype=int), cur_pairs], axis=1)
            obs_c = raw_k[idx_k, cols_c]
            agg = current["agg"]
            S_core = _score_terms(obs_c, agg["w"], agg["gamma"], agg["mode"])
            p_core = _normalize_scores(S_core, agg["mode"])
            m_core = margin(p_core)
            m_S_core = margin(S_core)
            base_set = set(current["base"])
            c_core = 3 if uses_first_read(current) else 2

            # Stage-2 cross-modal escalation: invoke dense transcript specialist if enabled,
            # otherwise fall back to an orthogonal visual specialist pair (evo_no_text2k ablation).
            if allow_text2k:
                esc_pairs = [[min(TEXT_VIEWS), max(TEXT_VIEWS)]]
            else:
                esc_pairs = [pr for pr in pair_pool if not base_set.intersection(pr)]

            for ep in esc_pairs:
                obs_e = raw_k[:, ep]
                S_e_unit = _score_terms(obs_e, [1.0, 1.0], agg["gamma"], agg["mode"])
                S_e1_unit = _score_terms(obs_e[:, :1], [1.0], agg["gamma"], agg["mode"])
                for w_e in ESC_WEIGHTS:
                    p_e_full = _normalize_scores(S_core + w_e * S_e_unit, agg["mode"])
                    skip_both_base = m_S_core > certified_bound(2.0 * w_e, agg["mode"])
                    skip_e2_base = (~skip_both_base) & (
                        margin(S_core + w_e * S_e1_unit)
                        > certified_bound(w_e, agg["mode"])
                    )
                    for tau in ESC_TAUS:
                        esc_cfg = dict(pair=list(ep), tau=float(tau), w_esc=float(w_e))
                        if esc_cfg == current["esc"]:
                            continue
                        trig = m_core < tau
                        # Enforce strict <= 3.00 average safe calls on training blocks!
                        eff_calls = (
                            c_core
                            + 2 * (trig & (~skip_both_base) & (~skip_e2_base))
                            + (trig & skip_e2_base)
                        )
                        if float(eff_calls.mean()) > 3.0:
                            continue
                        p_c = np.where(trig[:, None], p_e_full, p_core)
                        h_c = hit(p_c)
                        u_c = h_c - BRIER_W * brier(p_c)
                        cand = deepcopy(current)
                        cand["esc"] = esc_cfg
                        add_cand("escalate", esc_cfg, cand, h_c, u_c)

        # 5. MUT_ROUTE_ADD: causal pre-read-2 conditional routing (broad-then-deep: unlocked after core evolves)
        if (
            allow_route
            and current != seed_program()
            and len(current["rules"]) < max_rules
            and current["esc"] is None
        ):
            pair_cache = {}
            for pair in pair_pool:
                pp = aggregate(raw_k[:, [0, pair[0], pair[1]]], current["agg"])
                hp = hit(pp)
                up = hp - BRIER_W * brier(pp)
                pair_cache[tuple(pair)] = (hp, up)
            existing_rules = {(r[0], r[1], tuple(r[2])) for r in current["rules"]}
            for pname, pol, mask in eligible_preds:
                if (not uses_first_read(current)) and (pname in FIRST_PREDS):
                    continue
                m_dev = mask & dev
                for pair in pair_pool:
                    pt = tuple(pair)
                    if (pname, pol, pt) in existing_rules:
                        continue
                    mkey = ("add_rule", pname, bool(pol), pt)
                    if mkey in tabu:
                        continue
                    hp, up = pair_cache[pt]
                    d_dh = int((hp[m_dev] - cur_h[m_dev]).sum())
                    d_du = float((up[m_dev] - cur_u[m_dev]).sum()) - COMP_PEN
                    if d_du > 0.5 and d_dh >= 1:
                        h_new = np.where(mask, hp, cur_h)
                        u_new = np.where(mask, up, cur_u)
                        cand = deepcopy(current)
                        cand["rules"].append([pname, bool(pol), list(pair)])
                        gh, gu = summary_score(h_new, u_new, gate, cand)
                        by_family["add_rule"].append(
                            (
                                round(d_du, 9),
                                d_dh,
                                d_du,
                                d_dh,
                                "add_rule",
                                (pname, pol, pair),
                                cand,
                                mkey,
                                h_new,
                                u_new,
                                gh,
                                gu,
                            )
                        )

        # 6. MUT_ROUTE_PRUNE
        if allow_route and current["rules"]:
            for idx_r in range(len(current["rules"])):
                cand = deepcopy(current)
                cand["rules"].pop(idx_r)
                _, _, _, h_c, u_c = evaluate_program(raw_k, preds, cand)
                add_cand("prune_rule", idx_r, cand, h_c, u_c)

        nominations = []
        for fam in ("co_evolve", "escalate", "base", "agg", "add_rule", "prune_rule"):
            cands = by_family[fam]
            if not cands:
                continue
            if random_search:
                nominations.append(cands[int(rng.integers(len(cands)))])
            else:
                nominations.append(max(cands, key=lambda c: (c[0], c[1], str(c[7]))))

        if not nominations:
            break

        accepted = []
        tried = []
        for nom in nominations:
            rank_u, rank_h, d_du, d_dh, kind, detail, cand_prog, mkey, h, u, gh, gu = (
                nom
            )
            d_gh, d_gu = gh - cur_gh, gu - cur_gu
            if not veto:
                ok = True
            elif kind in ("co_evolve", "base", "agg"):
                ok = bool(
                    (d_du + d_gu) > 1.0
                    and (d_dh + d_gh) >= 2
                    and min(d_dh, d_gh) >= -3
                    and min(d_du, d_gu) >= -3.5
                )
            elif kind == "escalate":
                ok = bool(
                    (d_du + d_gu) > 1.5
                    and d_dh >= 0
                    and d_gh >= 0
                    and d_du > 0.0
                    and d_gu > 0.0
                )
            else:
                # Strict zero-regression disjoint gate for high-DOF local routing rules
                ok = bool(d_gh >= 0 and d_gu > 0.5)
            tried.append(
                (
                    ok,
                    round(d_du + d_gu, 9),
                    d_dh + d_gh,
                    d_gu,
                    d_gh,
                    d_du,
                    d_dh,
                    kind,
                    detail,
                    cand_prog,
                    mkey,
                    h,
                    u,
                    gh,
                    gu,
                )
            )
            if ok:
                accepted.append(tried[-1])
            else:
                tabu.add(mkey)

        if accepted:
            if veto:
                win = max(accepted, key=lambda x: (x[1], x[2], x[3], str(x[10])))
            else:
                win = max(accepted, key=lambda x: (x[5], x[6], str(x[10])))
            (
                ok,
                _,
                _,
                d_gu,
                d_gh,
                d_du,
                d_dh,
                kind,
                detail,
                cand_prog,
                mkey,
                h,
                u,
                gh,
                gu,
            ) = win
            current = cand_prog
            cur_pairs = route_pairs(preds, current)
            cur_h, cur_u = h, u
            cur_dh, cur_du = cur_dh + d_dh, cur_du + d_du
            cur_gh, cur_gu = gh, gu
        else:
            rep = max(tried, key=lambda x: (x[5], x[6], str(x[10])))
            ok, _, _, d_gu, d_gh, d_du, d_dh, kind, detail, _, _, _, _, _, _ = rep

        history.append(
            dict(
                generation=gen,
                mutation=kind,
                detail=detail if not isinstance(detail, tuple) else list(detail),
                nominations_tested=len(tried),
                dev_delta_hits=int(d_dh),
                dev_delta_util=round(float(d_du), 6),
                gate_delta_hits=int(d_gh),
                gate_delta_util=round(float(d_gu), 6),
                accept=bool(accepted),
                dev_correct=int(cur_dh),
                gate_correct=int(cur_gh),
                inherited=deepcopy(current),
            )
        )

    return dict(test=int(test_fold), history=history, program=current)


def best_static_fold(raw, fold, test_fold):
    """Best static 3-read order-debiased pair on dev+gate (equal-weight mean, no escalation/routing)."""
    keep = fold != test_fold
    raw_k = raw[keep]
    best_pair, best_score = INITIAL_PAIR, (-1, -1e9)
    agg = dict(w=[1.0, 1.0, 1.0], gamma=0.0, mode="linear")
    for pair in ALL_PAIRS:
        obs = raw_k[:, [0, pair[0], pair[1]]]
        p = aggregate(obs, agg)
        h = int(hit(p).sum())
        u = float((hit(p) - BRIER_W * brier(p)).sum())
        if (h, u) > best_score:
            best_score = (h, u)
            best_pair = pair
    return dict(base=list(best_pair), rules=[], agg=agg, esc=None)


def train_all_variants(x):
    """Train EvoGraph-RSI (<=3-read co-evolved harness) and all controlled ablations across 3 folds."""
    args = (x["p"], x["flags"], x["windows"], x["fold"])
    configs = dict(
        evograph_rsi=dict(
            allow_fine=True,
            allow_text2k=False,
            allow_escalate=False,
            allow_route=True,
            allow_agg=True,
            veto=True,
            random_search=False,
        ),
        evo_escalate=dict(
            allow_fine=True,
            allow_text2k=True,
            allow_escalate=True,
            allow_route=True,
            allow_agg=True,
            veto=True,
            random_search=False,
        ),
        evo_no_fine=dict(
            allow_fine=False,
            allow_text2k=False,
            allow_escalate=False,
            allow_route=True,
            allow_agg=True,
            veto=True,
            random_search=False,
        ),
        evo_no_agg=dict(
            allow_fine=True,
            allow_text2k=False,
            allow_escalate=False,
            allow_route=True,
            allow_agg=False,
            veto=True,
            random_search=False,
        ),
        evo_no_route=dict(
            allow_fine=True,
            allow_text2k=False,
            allow_escalate=False,
            allow_route=False,
            allow_agg=True,
            veto=True,
            random_search=False,
        ),
        evo_no_gate=dict(
            allow_fine=True,
            allow_text2k=False,
            allow_escalate=False,
            allow_route=True,
            allow_agg=True,
            veto=False,
            random_search=False,
        ),
        evo_random=dict(
            allow_fine=True,
            allow_text2k=False,
            allow_escalate=False,
            allow_route=True,
            allow_agg=True,
            veto=True,
            random_search=True,
        ),
    )
    out = {
        name: [evolve_fold(*args, i, **kw) for i in range(3)]
        for name, kw in configs.items()
    }
    out["best_single_static"] = [
        dict(test=i, history=[], program=best_static_fold(x["p"], x["fold"], i))
        for i in range(3)
    ]
    return out


def apply_plans(x, plans, max_gen=None):
    """Evaluate fold-specific plans on held-out folds with multi-step certified early stopping.

    Returns (prob, pairs, calls_full, tokens_full, saved_calls, prob_safe, calls_safe, tokens_safe).
    """
    n = len(x["p"])
    preds = predicates(x["p"][:, 0], x["flags"], x["windows"])
    prob = np.zeros((n, 4), dtype=float)
    prob_safe = np.zeros((n, 4), dtype=float)
    pairs = np.zeros((n, 2), dtype=int)
    saved_calls = np.zeros(n, dtype=int)
    calls_full = np.zeros(n, dtype=int)
    tokens_full = np.zeros(n, dtype=int)
    calls_safe = np.zeros(n, dtype=int)
    tokens_safe = np.zeros(n, dtype=int)

    for plan in plans:
        idx = np.where(x["fold"] == plan["test"])[0]
        if max_gen is None:
            prog = plan["program"]
        elif max_gen == 0 or not plan["history"]:
            prog = seed_program()
        else:
            steps = [h for h in plan["history"] if h["generation"] <= max_gen]
            prog = steps[-1]["inherited"] if steps else seed_program()

        sub_preds = {k: v[idx] for k, v in preds.items()}
        p_full, p_pairs, trig, _, _ = evaluate_program(x["p"][idx], sub_preds, prog)
        prob[idx] = p_full
        pairs[idx] = p_pairs

        agg = prog["agg"]
        need_first = uses_first_read(prog)
        t0 = x["tokens"][idx, 0] if need_first else np.zeros(len(idx), dtype=int)
        t1 = x["tokens"][idx, p_pairs[:, 0]]
        t2 = x["tokens"][idx, p_pairs[:, 1]]
        c_core = np.full(len(idx), 3 if need_first else 2, dtype=int)
        tok_core = t0 + t1 + t2

        esc = prog.get("esc")
        if esc is None:
            calls_full[idx] = c_core
            tokens_full[idx] = tok_core
            # Standard certified stop before final core read v2
            cols2 = np.concatenate(
                [np.zeros((len(idx), 1), dtype=int), p_pairs[:, :1]], axis=1
            )
            obs2 = x["p"][idx[:, None], cols2]
            is_safe = certified_stop(obs2, agg)
            S2 = _score_terms(obs2, agg["w"][:2], agg["gamma"], agg["mode"])
            p2 = _normalize_scores(S2, agg["mode"])
            prob_safe[idx] = np.where(is_safe[:, None], p2, p_full)
            saved_calls[idx] = is_safe.astype(int)
            calls_safe[idx] = c_core - is_safe.astype(int)
            tokens_safe[idx] = tok_core - np.where(is_safe, t2, 0)
        else:
            e_pair = esc["pair"]
            w_e = float(esc["w_esc"])
            t3 = x["tokens"][idx, e_pair[0]]
            t4 = x["tokens"][idx, e_pair[1]]
            calls_full[idx] = c_core + 2 * trig.astype(int)
            tokens_full[idx] = tok_core + np.where(trig, t3 + t4, 0)

            # Multi-step certified early stopping over core + 2 escalation reads:
            cols_c = np.concatenate(
                [np.zeros((len(idx), 1), dtype=int), p_pairs], axis=1
            )
            obs_c = x["p"][idx[:, None], cols_c]
            S_core = _score_terms(obs_c, agg["w"], agg["gamma"], agg["mode"])
            p_core = _normalize_scores(S_core, agg["mode"])

            obs_e1 = x["p"][idx, e_pair[0]][:, None, :]
            S_e1 = _score_terms(obs_e1, [w_e], agg["gamma"], agg["mode"])
            S_after_e1 = S_core + S_e1
            p_after_e1 = _normalize_scores(S_after_e1, agg["mode"])

            # Step A: if margin(S_core) > bound(2 * w_e), skip BOTH escalation reads!
            skip_both = trig & (
                margin(S_core) > certified_bound(2.0 * w_e, agg["mode"])
            )
            # Step B: else if triggered and margin(S_after_e1) > bound(w_e), skip read 4!
            skip_e2 = (
                trig
                & (~skip_both)
                & (margin(S_after_e1) > certified_bound(w_e, agg["mode"]))
            )

            p_s = p_full.copy()
            p_s[skip_both] = p_core[skip_both]
            p_s[skip_e2] = p_after_e1[skip_e2]

            # Step C: for non-triggered items, also check core early stop before read v2!
            cols2 = np.concatenate(
                [np.zeros((len(idx), 1), dtype=int), p_pairs[:, :1]], axis=1
            )
            obs2 = x["p"][idx[:, None], cols2]
            skip_core_v2 = (~trig) & certified_stop(obs2, agg)
            S2 = _score_terms(obs2, agg["w"][:2], agg["gamma"], agg["mode"])
            p2 = _normalize_scores(S2, agg["mode"])
            p_s[skip_core_v2] = p2[skip_core_v2]

            prob_safe[idx] = p_s
            sc = (
                2 * skip_both.astype(int)
                + skip_e2.astype(int)
                + skip_core_v2.astype(int)
            )
            saved_calls[idx] = sc
            calls_safe[idx] = calls_full[idx] - sc
            tok_saved = (
                np.where(skip_both, t3 + t4, 0)
                + np.where(skip_e2, t4, 0)
                + np.where(skip_core_v2, t2, 0)
            )
            tokens_safe[idx] = tokens_full[idx] - tok_saved

    return (
        prob,
        pairs,
        calls_full,
        tokens_full,
        saved_calls,
        prob_safe,
        calls_safe,
        tokens_safe,
    )
