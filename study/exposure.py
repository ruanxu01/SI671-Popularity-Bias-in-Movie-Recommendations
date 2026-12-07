"""Post-hoc inventory audit and uncertainty around the prespecified retention margin."""
import numpy as np
import pandas as pd

from .analysis import interval
from .data import CACHE, RESULTS, Dataset
from .evaluate import MODELS
from .models import scorer


def audit():
    d = Dataset()
    users = np.array(sorted(d.period("test")[0]))
    metrics = pd.read_pickle(CACHE / "user-metrics.pkl")
    metrics = metrics.groupby(["model", "policy", "u"]).ndcg.mean()
    outcomes, margins = [], []
    for model in MODELS:
        for policy in ("base", "uniform", "taste", "matched"):
            v = metrics.loc[(model, policy)] - d.cfg["retention"] * metrics.loc[(model, "base")]
            lo, hi = interval(v.to_numpy()[:, None], d.cfg).ravel()
            margins.append(dict(model=model, policy=policy, margin=v.mean(), lower=lo, upper=hi))
            for seed in d.cfg["mf_seeds"] if model == "mf" else [0]:
                lists = np.load(CACHE / f"lists-{model}-{seed}-{policy}.npy")
                exposed = np.bincount(lists.ravel(), minlength=len(d.movies))
                row = dict(model=model, seed=seed, policy=policy, distinct_items=int((exposed>0).sum()),
                           distinct_tail=int(((exposed>0) & ~d.head).sum()),
                           top10_slot_share=np.sort(exposed)[-10:].sum()/exposed.sum())
                if model == "neighbors":
                    score = scorer(model, seed, d)
                    zeros = []
                    for start in range(0, len(users), 32):
                        batch = users[start:start+32]
                        raw = score(batch)
                        zeros.append(np.take_along_axis(raw, lists[start:start+len(batch)], axis=1) == 0)
                    zero = np.concatenate(zeros)
                    tail = ~d.head[lists]
                    row["zero_score_slots"] = int(zero.sum())
                    row["tail_slots"] = int(tail.sum())
                    row["zero_score_tail_slots"] = int((zero & tail).sum())
                outcomes.append(row)
    pd.DataFrame(outcomes).to_csv(RESULTS / "inventory.csv", index=False)
    pd.DataFrame(margins).to_csv(RESULTS / "retention-margin.csv", index=False)


if __name__ == "__main__":
    audit()
