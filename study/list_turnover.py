"""Exploratory list turnover for the final report. Run after python -m study."""
import numpy as np
import pandas as pd

from .data import CACHE, RESULTS, Dataset


def summarize():
    data = Dataset()
    targets, _, _ = data.period("test")
    users = sorted(targets)
    base, taste = [np.load(CACHE / f"lists-neighbors-0-{p}.npy") for p in ("base", "taste")]
    assert base.shape == taste.shape == (len(users), data.cfg["k"])
    # Membership is independent of order. Each list has k unique titles.
    added = (~(taste[:, :, None] == base[:, None, :]).any(axis=2)).sum(axis=1)
    identical = (base == taste).all(axis=1)
    tail = (~data.head[taste]).sum(axis=1)

    def hits(lists):
        return np.array([np.isin(row, targets[u]).sum() for row, u in zip(lists, users)])

    before, after = hits(base), hits(taste)
    masks = {"Identical": identical, "Reordered only": (added == 0) & ~identical,
             "One replacement": added == 1, "Two or three": (added >= 2) & (added <= 3),
             "Four or more": added >= 4}
    assert np.all(np.stack(list(masks.values())).sum(axis=0) == 1)
    frame = pd.DataFrame({"users": np.ones(len(users), dtype=int), "new_pairs": added,
                          "tail_slots": tail, "tail_recipients": (tail > 0).astype(int),
                          "baseline_hits": before, "taste_hits": after})
    summary = pd.DataFrame({label: frame.loc[mask].sum() for label, mask in masks.items()}).T
    pd.testing.assert_series_equal(summary.sum(), frame.sum())
    summary.loc["All users"] = frame.sum()
    summary.to_csv(RESULTS / "list-turnover.csv", index_label="change")
    print(summary.to_string())


if __name__ == "__main__":
    summarize()
