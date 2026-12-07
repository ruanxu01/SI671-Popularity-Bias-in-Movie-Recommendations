"""Audit published results and spot-check ranked lists against an exhaustive independent sort."""
import json
import numpy as np
import pandas as pd

from .data import CACHE, RESULTS, Dataset
from .models import scorer
from .evaluate import MODELS


def verify():
    d = Dataset()
    targets, seen, _ = d.period("test")
    users = np.array(sorted(targets))
    idx = np.random.default_rng(2023).choice(len(users), min(12, len(users)), replace=False)
    decisions = json.loads((RESULTS / "selected.json").read_text())
    val = pd.read_csv(RESULTS / "validation.csv")
    test = pd.read_csv(RESULTS / "test.csv")
    for model in MODELS:
        v = val[val.model == model]
        base = v[v.policy == "base"].iloc[0]
        for p in ("uniform", "taste"):
            options = v[(v.policy.isin([p, "base"])) & (v.ndcg >= d.cfg["retention"] * base.ndcg)]
            chosen = min(options.itertuples(), key=lambda row: (row.popularity, row.dose))
            assert np.isclose(chosen.dose, decisions[model][p])
        for seed in d.cfg["mf_seeds"] if model == "mf" else [0]:
            raw = scorer(model, seed, d)(users[idx]).astype(float)
            eligible = ~seen[users[idx]].toarray()
            for policy in ("base", "uniform", "taste", "matched"):
                ranked = np.load(CACHE / f"lists-{model}-{seed}-{policy}.npy")
                # Check every stored list for repeats, out-of-range IDs and prior consumption.
                assert ranked.shape == (len(users), d.cfg["k"])
                assert np.all((ranked >= 0) & (ranked < len(d.movies)))
                assert np.all(np.diff(np.sort(ranked, axis=1), axis=1) > 0)
                prior = seen[np.repeat(users, ranked.shape[1]), ranked.ravel()]
                assert not np.asarray(prior).any()
                dose = test[(test.model == model) & (test.policy == policy)].iloc[0].dose
                for j, (r, mask, u) in enumerate(zip(raw, eligible, users[idx])):
                    ids = np.flatnonzero(mask)
                    scores = r[ids]
                    span = np.ptp(scores)
                    scores = (scores - scores.min()) / span if span else np.zeros_like(scores)
                    scale = {"base": 0., "uniform": 1., "taste": 1.-d.taste[u], "matched": 1.-d.taste.mean()}[policy]
                    order = np.lexsort((ids, -(scores - dose * scale * d.pop[ids])))
                    np.testing.assert_array_equal(ranked[idx[j]], ids[order[:d.cfg["k"]]])
    print("Validated choices, every test list, and exhaustive-sort spot checks.")


if __name__ == "__main__":
    verify()
