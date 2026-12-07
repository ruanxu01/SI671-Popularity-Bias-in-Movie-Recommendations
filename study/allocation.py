"""Exploratory test-cohort controls for the selected neighbor taste policy.

Hold the test dose distribution exactly fixed in each shuffled assignment. The
controls use no held-out outcomes to set doses. Generated after primary analysis.
"""
import json

import numpy as np
import pandas as pd

from .analysis import GROUPS, interval
from .data import CACHE, RESULTS, Dataset
from .evaluate import METRICS, metrics, normalize, topk
from .models import scorer


def run():
    d = Dataset()
    targets, seen, _ = d.period("test")
    users = np.array(sorted(targets))
    nominal = json.loads((RESULTS/"selected.json").read_text())["neighbors"]["taste"]
    doses = nominal * (1 - d.taste[users])
    rng = np.random.default_rng(671031)
    assignments = np.stack([doses, np.full_like(doses, doses.mean()),
                            *(rng.permutation(doses) for _ in range(32))])
    ranks = np.empty((*assignments.shape, d.cfg["k"]), dtype="int32")
    score = scorer("neighbors", 0, d)
    for start in range(0, len(users), 32):
        batch = users[start:start+32]
        for j, (u, raw) in enumerate(zip(batch, score(batch)), start):
            s = normalize(raw, seen.indices[seen.indptr[u]:seen.indptr[u+1]])
            # Every penalty is nonnegative. At every tested dose at least k
            # scores exceed or equal the kth score at the largest dose. Items
            # below this bound even at the smallest dose can never enter.
            low, high = assignments[:, j].min(), assignments[:, j].max()
            kth = np.partition(s-high*d.pop, -d.cfg["k"])[-d.cfg["k"]]
            ids = np.flatnonzero(s-low*d.pop >= kth)
            for a, dose in enumerate(assignments[:, j]):
                ranks[a, j] = ids[topk(s[ids]-dose*d.pop[ids], d.cfg["k"])]
    np.testing.assert_array_equal(ranks[0], np.load(CACHE/"lists-neighbors-0-taste.npy"))
    records, contrasts, values = [], [], []
    for a, lists in enumerate(ranks):
        v = np.array([metrics(r, targets[u], d.pop, d.head, d.taste[u]) for u,r in zip(users, lists)])
        values.append(v)
        records.append(dict(assignment=["individual", "test_mean"][a] if a < 2 else "shuffle",
            replicate=a-1 if a>=2 else 0, mean_dose=assignments[a].mean(), **dict(zip(METRICS,v.mean(axis=0))),
            distinct_items=len(np.unique(lists))))
    for label, reference in [("test_mean",values[1]), ("shuffle_mean",np.mean(values[2:],axis=0))]:
        for g in ["all", *GROUPS]:
            mask = np.ones(len(users),dtype=bool) if g=="all" else d.group[users]==GROUPS.index(g)
            diff = (values[0]-reference)[mask]
            lo, hi = interval(diff, d.cfg)
            for m, avg, lower, upper in zip(METRICS,diff.mean(axis=0),lo,hi):
                contrasts.append(dict(reference=label,group=g,metric=m,delta=avg,lower=lower,upper=upper))
    pd.DataFrame(records).to_csv(RESULTS/"allocation.csv",index=False)
    pd.DataFrame(contrasts).to_csv(RESULTS/"allocation-intervals.csv",index=False)


if __name__ == "__main__":
    run()
