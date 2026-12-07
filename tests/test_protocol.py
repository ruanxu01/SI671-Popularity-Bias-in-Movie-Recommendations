from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

from study.data import Dataset, START, VALID, TEST, in_training
from study.evaluate import metrics, normalize, select, topk
from study.models import als_step, neighbor_graph


def test_full_catalog_ties_match_exhaustive_sort():
    rng = np.random.default_rng(7)
    for _ in range(100):
        scores = rng.integers(-3, 4, size=60).astype(float)
        scores[:5] = -np.inf
        expected = np.lexsort((np.arange(len(scores)), -scores))[:10]
        np.testing.assert_array_equal(topk(scores, 10), expected)


def test_normalization_excludes_seen_extremes_and_handles_constants():
    assert normalize(np.array([900., 3., 5.]), [0]).tolist() == [-np.inf, 0., 1.]
    assert normalize(np.array([7., 7., 7.]), [2]).tolist() == [0., 0., -np.inf]


def test_metrics_use_warm_target_count_and_binary_discounts():
    ndcg, recall, pop, tail, gap = metrics(np.array([0, 1, 2]), [1, 3],
        np.array([.2, .4, .6, .8]), np.array([False, False, False, True]), .5)
    assert np.isclose(ndcg, (1/np.log2(3))/(1 + 1/np.log2(3)))
    assert np.allclose([recall, pop, tail, gap], [.5, .4, 1., -.1])


def test_validation_floor_and_smaller_dose_tie_break():
    frame = pd.DataFrame({"model": ["x"]*4, "policy": ["base", "uniform", "uniform", "taste"],
                          "dose": [0., .1, .2, .1], "ndcg": [1., .95, .96, .949],
                          "popularity": [.8, .7, .7, .65]})
    assert select(frame, .95)["x"] == {"uniform": .1, "taste": 0.}


def test_temporal_boundaries_cold_targets_and_past_mask():
    ts = np.array([START-1, START, VALID-1, VALID, TEST, TEST+1, TEST+2])
    assert in_training(ts).tolist() == [False, True, True, False, False, False, False]
    d = SimpleNamespace(events=pd.DataFrame({"u": [0]*6+[1], "i": [0,1,2,3,4,-1,-1],
        "rating": [2,3,4,2,5,4,5], "timestamp": ts}), cfg={"positive": 4},
        ratings=sparse.csr_matrix((2, 5)), cuts=np.zeros(2), taste=np.ones(2), fallback=np.zeros(2))
    targets, seen, audit = Dataset.period(d, "test")
    assert list(targets) == [0] and targets[0].tolist() == [4]
    assert seen[0].indices.tolist() == [0,1,2,3]
    assert audit["warm_users"] == 1 and audit["cold_targets"] == 2


def test_als_matches_observed_only_ridge_solution():
    x = sparse.csr_matrix([[1., 0., -1.], [0., .5, 0.]])
    observed = x.copy()
    observed.data.fill(1)
    fixed = np.array([[.2, -.4], [.3, .8], [-.4, .3]])
    fitted = als_step(x, observed, fixed, 2.)
    for row, expected in zip(range(2), fitted):
        local = fixed[x[row].indices]
        np.testing.assert_allclose(expected, np.linalg.solve(local.T @ local + 2*np.eye(2), local.T @ x[row].data))


def test_neighbor_self_exclusion_support_and_tie_order():
    x = sparse.csr_matrix([[1., 1., 1.], [1., 1., 0.], [1., 0., 1.]])
    graph = neighbor_graph(x, 1, 2, block=2)
    assert graph[0].indices.tolist() == [1]
    assert np.isclose(graph[0, 1], 2/np.sqrt(6) * .5)
    assert np.all(graph.diagonal() == 0)
