"""Reproduce the manuscript's post hoc checks after running python -m study."""
import json

import numpy as np

from .data import CACHE, RESULTS, TEST, Dataset, dump
from .evaluate import metrics, normalize, topk
from .models import scorer


def validation_check(d, score):
    targets, seen, _ = d.period("validation")
    rows = []
    for u, relevant in targets.items():
        raw = score([u])[0]
        scaled = normalize(raw, seen.indices[seen.indptr[u]:seen.indptr[u+1]])
        rank = topk(scaled - .60*d.pop, d.cfg["k"])
        rows.append(metrics(rank, relevant, d.pop, d.head, d.taste[u]))
    ndcg, _, popularity, _, _ = np.mean(rows, axis=0)
    return dict(uniform_dose=.60, users=len(rows), ndcg=ndcg, popularity=popularity)


def group_and_reach_checks(d, targets, users, ranks):
    events = d.events[d.events.timestamp >= TEST]
    positive = events[events.rating >= d.cfg["positive"]]
    base, taste = ranks["base"], ranks["taste"]
    history = d.taste[users]
    baseline_gap = d.pop[base].mean(axis=1) - history
    taste_gap = d.pop[taste].mean(axis=1) - history
    hit_flags = {p: np.array([np.isin(row, targets[u]) for u,row in zip(users,lists)]) for p,lists in ranks.items()}
    discounts = 1 / np.log2(np.arange(d.cfg["k"]) + 2)
    dcg_change = (hit_flags["taste"].astype(float) - hit_flags["base"]) @ discounts
    groups = {}
    for g, name in enumerate(["lower", "middle", "upper"]):
        mask = d.group[users] == g
        pos = positive[d.group[positive.u] == g]
        groups[name] = dict(training=int((d.group == g).sum()), returning=events[d.group[events.u] == g].u.nunique(),
            positive=pos.u.nunique(), warm=int(mask.sum()), cold_share=float((pos.i < 0).mean()),
            median_training=float(np.median(np.diff(d.ratings.indptr)[users[mask]])),
            mean_abs_gap_base=abs(baseline_gap[mask]).mean(), mean_abs_gap_taste=abs(taste_gap[mask]).mean(),
            improved_abs_gap=float((abs(taste_gap[mask]) < abs(baseline_gap[mask])-1e-12).mean()),
            tail_recipients=int((~d.head[taste[mask]]).any(axis=1).sum()),
            ndcg_gains=int((dcg_change[mask] > 1e-12).sum()), ndcg_losses=int((dcg_change[mask] < -1e-12).sum()))
    reach = {}
    for p, lists in ranks.items():
        tail = ~d.head[lists]
        reach[p] = dict(tail_slots=int(tail.sum()), users_with_tail=int(tail.any(axis=1).sum()),
                        tail_hits=int((hit_flags[p] & tail).sum()), all_hits=int(hit_flags[p].sum()))
    prev, curr = set(base.ravel()), set(taste.ravel())
    new = np.array([~np.isin(row, old) for row,old in zip(taste,base)])
    removed = np.array([~np.isin(old, row) for row,old in zip(taste,base)])
    freq = np.bincount(taste.ravel(), minlength=len(d.movies))
    turnover = dict(new_titles=len(curr-prev), lost_titles=len(prev-curr),
        singletons=int((freq[list(curr-prev)] == 1).sum()), new_pairs=int(new.sum()),
        new_hits=int((new & hit_flags["taste"]).sum()), displaced_hits=int((removed & hit_flags["base"]).sum()))
    return dict(groups=groups, reach=reach, turnover=turnover)


def mechanism_check(d, score, targets, users, seen):
    seed = 6712023
    order = np.random.default_rng(seed).permutation(len(d.movies))
    chosen = json.loads((RESULTS/"selected.json").read_text())["neighbors"]
    policies = ("base", "uniform", "taste")
    variants = ("seeded_ties", "supported_only")
    lists = {key: {p: [] for p in policies} for key in variants}
    supported_counts = []
    eligible_counts = []
    support_users = []
    for u in users:
        raw = score([u])[0]
        scaled = normalize(raw, seen.indices[seen.indptr[u]:seen.indptr[u+1]])
        eligible = np.isfinite(scaled)
        ids = np.flatnonzero(eligible & (raw > 0))
        supported_counts.append(len(ids))
        eligible_counts.append(int(eligible.sum()))
        k = d.cfg["k"]
        if len(ids) >= k:
            support_users.append(u)
        for p, dose in zip(policies, (0., chosen["uniform"], chosen["taste"]*(1-d.taste[u]))):
            scores = scaled-dose*d.pop
            lists["seeded_ties"][p].append(order[topk(scores[order], k)])
            if len(ids) >= k:
                lists["supported_only"][p].append(ids[topk(scores[ids], k)])
    out = dict(tie_seed=seed, median_full_candidates=float(np.median(eligible_counts)),
               median_positive_candidates=float(np.median(supported_counts)), min_positive_candidates=min(supported_counts))
    for variant, by_policy in lists.items():
        rows = users if variant == "seeded_ties" else support_users
        out[variant] = {}
        for p, ranked in by_policy.items():
            array = np.asarray(ranked)
            values = np.array([metrics(items, targets[u], d.pop, d.head, d.taste[u]) for u,items in zip(rows,array)])
            out[variant][p] = dict(users=len(rows), distinct=len(np.unique(array)), ndcg=values[:,0].mean(),
                tail_slots=int((~d.head[array]).sum()), mean_popularity=values[:,2].mean())
    return out


if __name__ == "__main__":
    d = Dataset()
    score = scorer("neighbors", 0, d)
    targets, seen, _ = d.period("test")
    users = np.array(sorted(targets))
    ranks = {p: np.load(CACHE/f"lists-neighbors-0-{p}.npy") for p in ("base","uniform","taste")}
    checks = group_and_reach_checks(d, targets, users, ranks)
    checks["validation"] = validation_check(d, score)
    checks["mechanism"] = mechanism_check(d, score, targets, users, seen)
    dump(RESULTS/"paper-checks.json", checks)
