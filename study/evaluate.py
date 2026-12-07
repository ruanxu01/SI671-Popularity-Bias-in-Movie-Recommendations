"""Evaluate validation first, then apply its locked decisions to the test period."""
import argparse
import json

import numpy as np
import pandas as pd

from .data import CACHE, RESULTS, Dataset, dump
from .models import scorer

MODELS = ("count", "neighbors", "mf")
POLICIES = ("uniform", "taste")
METRICS = ["ndcg", "recall", "popularity", "tail", "gap"]


def normalize(raw, seen):
    s = raw.astype("float64", copy=True)
    s[seen] = -np.inf
    eligible = np.isfinite(s)
    if not eligible.any():
        raise ValueError("Empty candidate set")
    lo, hi = s[eligible].min(), s[eligible].max()
    s[eligible] = (s[eligible] - lo) / (hi - lo) if hi > lo else 0.
    return s


def topk(scores, k):
    """Exact boundary ties go to the smallest catalog index (ascending movie ID)."""
    provisional = np.argpartition(scores, -k)[-k:]
    threshold = scores[provisional].min()
    if not np.isfinite(threshold):
        raise ValueError("Fewer than k eligible items")
    higher = provisional[scores[provisional] > threshold]
    ties = np.flatnonzero(scores == threshold)[:k-len(higher)]
    best = np.concatenate((higher, ties))
    return best[np.lexsort((best, -scores[best]))]


def metrics(rank, relevant, pop, head, taste):
    hits = np.isin(rank, relevant)
    discount = 1 / np.log2(np.arange(len(rank)) + 2)
    ndcg = hits @ discount / discount[:min(len(relevant), len(rank))].sum()
    mean_pop = pop[rank].mean()
    return [ndcg, hits.sum() / len(relevant), mean_pop, (~head[rank]).mean(), mean_pop - taste]


def settings(name, d, model, decisions):
    if name == "validation":
        return [("base", 0.)] + [(p, l) for p in POLICIES for l in d.cfg["grid"] if l > 0]
    return [("base", 0.), *((p, decisions[model][p]) for p in POLICIES),
            ("matched", decisions[model]["taste"])]


def evaluate(name, d, decisions):
    targets, seen, audit = d.period(name)
    users = np.array(sorted(targets))
    dump(RESULTS / f"{name}-cohort.json", audit)
    out, details = [], []
    for model in MODELS:
        variants = settings(name, d, model, decisions)
        for seed in d.cfg["mf_seeds"] if model == "mf" else [0]:
            score = scorer(model, seed, d)
            ranks = np.empty((len(variants), len(users), d.cfg["k"]), dtype="int32")
            for start in range(0, len(users), 16):
                batch = users[start:start + 16]
                for j, (u, raw) in enumerate(zip(batch, score(batch))):
                    s = normalize(raw, seen.indices[seen.indptr[u]:seen.indptr[u+1]])
                    scales = {"uniform": 1., "taste": 1.-d.taste[u],
                              "matched": 1.-d.taste.mean(), "base": 0.}
                    zero = topk(s, d.cfg["k"])
                    for v, (policy, dose) in enumerate(variants):
                        ranks[v, start+j] = topk(s - dose * scales[policy] * d.pop, d.cfg["k"]) if dose else zero
            for (policy, dose), lists in zip(variants, ranks):
                values = np.array([metrics(r, targets[u], d.pop, d.head, d.taste[u])
                                   for u, r in zip(users, lists)])
                ids = {"model": model, "seed": seed, "policy": policy, "dose": dose}
                out.append(dict(**ids, **dict(zip(METRICS, values.mean(axis=0))),
                                coverage=len(np.unique(lists))/len(d.movies)))
                if name == "test":
                    frame = pd.DataFrame(values, columns=METRICS).assign(**ids, u=users, group=d.group[users])
                    details.append(frame)
                    np.save(CACHE / f"lists-{model}-{seed}-{policy}.npy", lists)
            print(name, model, seed, flush=True)
    total = pd.DataFrame(out)
    total.to_csv(RESULTS / f"{name}-seeds.csv", index=False)
    summary = total.groupby(["model", "policy", "dose"], as_index=False)[METRICS+["coverage"]].mean()
    summary.to_csv(RESULTS / f"{name}.csv", index=False)
    if details:
        pd.concat(details).to_pickle(CACHE / "user-metrics.pkl")
    return summary


def select(validation, retention):
    decisions = {}
    for model, rows in validation.groupby("model"):
        decisions[model] = {}
        base = rows[rows.policy == "base"].iloc[0]
        for policy in POLICIES:
            eligible = rows[rows.policy.isin(["base", policy]) & (rows.ndcg >= retention * base.ndcg)]
            best = eligible.sort_values(["popularity", "dose"]).iloc[0]
            decisions[model][policy] = float(best.dose)
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=["validation", "test"])
    period = parser.parse_args().period
    d = Dataset()
    decision_path = RESULTS / "selected.json"
    if period == "validation":
        summary = evaluate(period, d, None)
        dump(decision_path, select(summary, d.cfg["retention"]))
    else:
        evaluate(period, d, json.loads(decision_path.read_text()))
