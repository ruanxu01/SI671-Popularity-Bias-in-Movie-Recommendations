"""Frozen full-catalog scorers. Run once after study.data."""
import numpy as np
from scipy import sparse

from .data import CACHE, Dataset


def neighbor_graph(positive, k, shrinkage, block=96):
    """Outgoing top-k neighbors by positive-user cosine, discounted for low support."""
    item_user = positive.T.tocsr()
    support = np.diff(item_user.indptr)
    indices, weights, indptr = [], [], [0]
    for start in range(0, len(support), block):
        co = (item_user[start:start + block] @ positive).tocsr()
        for local in range(co.shape[0]):
            item = start + local
            span = slice(co.indptr[local], co.indptr[local+1])
            ids, shared = co.indices[span], co.data[span]
            other = ids != item
            ids, shared = ids[other], shared[other]
            sim = (shared / np.sqrt(float(support[item]) * support[ids])
                   * shared / (shared + shrinkage))
            best = np.lexsort((ids, -sim))[:k]
            indices.append(ids[best])
            weights.append(sim[best].astype("float32"))
            indptr.append(indptr[-1] + len(best))
    return sparse.csr_matrix((np.concatenate(weights), np.concatenate(indices), indptr),
                             shape=(len(support), len(support)))


def fit_biases(r, ridge):
    coo = r.tocoo()
    centered = coo.data - float(r.data.mean())
    nu, ni = r.shape
    den_u = np.bincount(coo.row, minlength=nu) + ridge
    den_i = np.bincount(coo.col, minlength=ni) + ridge
    bi = np.zeros(ni)
    for _ in range(8):
        bu = np.bincount(coo.row, centered - bi[coo.col], minlength=nu) / den_u
        bi = np.bincount(coo.col, centered - bu[coo.row], minlength=ni) / den_i
    residual = r.copy()
    residual.data = (centered - bu[coo.row] - bi[coo.col]).astype("float32")
    return residual, bi.astype("float32")


def als_step(residual, observed, fixed, ridge):
    """Solve regularized normal equations, counting only observed entries."""
    dim = fixed.shape[1]
    outer = (fixed[:, :, None] * fixed[:, None, :]).reshape(len(fixed), -1)
    gram = (observed @ outer).reshape(-1, dim, dim)
    diag = np.arange(dim)
    gram[:, diag, diag] += ridge
    rhs = residual @ fixed
    return np.linalg.solve(gram, rhs[:, :, None]).squeeze(-1)


def fit():
    d = Dataset()
    c = d.cfg
    graph = neighbor_graph(d.positive, c["neighbors"], c["similarity_shrinkage"])
    sparse.save_npz(CACHE / "neighbors.npz", graph)
    residual, bi = fit_biases(d.ratings, c["als_ridge"])
    observed = residual.copy()
    observed.data.fill(1)
    residual_t, observed_t = residual.T.tocsr(), observed.T.tocsr()
    for seed in c["mf_seeds"]:
        items = np.random.default_rng(seed).normal(0, .1, (len(bi), c["factors"])).astype("float32")
        for _ in range(c["als_iterations"]):
            users = als_step(residual, observed, items, c["als_ridge"])
            items = als_step(residual_t, observed_t, users, c["als_ridge"])
        np.savez(CACHE / f"mf-{seed}.npz", users=users, items=items, bias=bi)
        print(f"Saved MF seed {seed}", flush=True)


def scorer(model, seed, d):
    if model == "count":
        return lambda users: np.broadcast_to(d.count, (len(users), len(d.count)))
    if model == "neighbors":
        graph = sparse.load_npz(CACHE / "neighbors.npz")
        return lambda users: (d.positive[users] @ graph).toarray()
    if model != "mf":
        raise ValueError(model)
    with np.load(CACHE / f"mf-{seed}.npz") as f:
        u, q, bias = f["users"], f["items"], f["bias"]
    return lambda users: u[users] @ q.T + bias


if __name__ == "__main__":
    fit()
