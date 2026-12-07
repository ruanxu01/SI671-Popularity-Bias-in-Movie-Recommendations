"""Paired inference, conditional summaries, and illustrative lists."""
import numpy as np
import pandas as pd

from .data import CACHE, RESULTS, Dataset, dump
from .evaluate import METRICS, MODELS

GROUPS = ["lower", "middle", "upper"]


def interval(values, cfg):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    # The same user indices apply to every column of this contrast.
    means = []
    for start in range(0, cfg["bootstrap_replicates"], 32):
        n = min(32, cfg["bootstrap_replicates"]-start)
        draws = rng.integers(len(values), size=(n, len(values)))
        means.append(values[draws].mean(axis=1))
    return np.quantile(np.concatenate(means), [.025, .975], axis=0)


def analyze():
    d = Dataset()
    targets, seen, _ = d.period("test")
    users = np.array(sorted(targets))
    details = pd.read_pickle(CACHE / "user-metrics.pkl")
    per_user = details.groupby(["model", "policy", "group", "u"])[METRICS].mean().reset_index()
    contrasts, groups = [], []
    for model in MODELS:
        for g in ["all", *GROUPS]:
            sub = per_user[per_user.model == model]
            if g != "all":
                sub = sub[sub.group == GROUPS.index(g)]
            by_policy = {p: v.sort_values("u").set_index("u")[METRICS] for p,v in sub.groupby("policy")}
            for p, v in by_policy.items():
                groups.append(dict(model=model, group=g, users=len(v), policy=p, **v.mean().to_dict()))
            for p, ref in [("uniform", "base"), ("taste", "base"), ("taste", "uniform"), ("taste", "matched")]:
                diff = (by_policy[p] - by_policy[ref]).to_numpy()
                if not np.isfinite(diff).all():
                    raise ValueError("Unpaired users or missing metrics")
                low, high = interval(diff, d.cfg)
                for m, avg, lo, hi in zip(METRICS, diff.mean(axis=0), low, high):
                    contrasts.append(dict(model=model, group=g, users=len(diff), policy=p,
                        reference=ref, metric=m, delta=avg, lower=lo, upper=hi))
    pd.DataFrame(contrasts).to_csv(RESULTS / "paired-intervals.csv", index=False)
    pd.DataFrame(groups).to_csv(RESULTS / "groups.csv", index=False)
    lower_users = users[d.group[users] == 0]
    u = lower_users[np.lexsort((lower_users, d.taste[lower_users]))[len(lower_users)//2]]
    pos = np.searchsorted(users, u)
    titles = pd.read_csv(CACHE / "titles.csv").set_index("movieId").title
    examples = []
    for model in MODELS:
        seed = d.cfg["mf_seeds"][0] if model == "mf" else 0
        for policy in ["base", "uniform", "taste", "matched"]:
            lists = np.load(CACHE / f"lists-{model}-{seed}-{policy}.npy")
            assert all(len(np.unique(items)) == d.cfg["k"] and not np.intersect1d(
                items, seen.indices[seen.indptr[v]:seen.indptr[v+1]]).size for v, items in zip(users, lists))
            for r, i in enumerate(lists[pos], 1):
                movie = int(d.movies[i])
                examples.append(dict(model=model, seed=seed, policy=policy, rank=r, movieId=movie,
                    title=titles.loc[movie], popularity=d.pop[i], warm_hit=bool(i in targets[u])))
    pd.DataFrame(examples).to_csv(RESULTS / "example-lists.csv", index=False)
    dump(RESULTS / "diagnostics.json", dict(example_taste=float(d.taste[u]), example_warm_targets=len(targets[u]),
        test_mean_taste=float(d.taste[users].mean()), head_training_rating_share=float(d.count[d.head].sum()/d.count.sum()),
        head_items=int(d.head.sum()), test_median_warm_targets=float(np.median([len(x) for x in targets.values()])),
        test_head_target_share=float(d.head[np.concatenate(list(targets.values()))].mean()),
        test_median_eligible=float(np.median(len(d.movies)-np.diff(seen.indptr)[users]))))


if __name__ == "__main__":
    analyze()
