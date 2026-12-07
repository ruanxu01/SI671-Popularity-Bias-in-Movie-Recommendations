"""Verify the two source members and construct the training-only sample."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse

CONFIG = Path("config.json")
CACHE = Path(".cache")
RESULTS = Path("results")
ARCHIVE = Path("ml-32m.zip")
START, VALID, TEST = (int(pd.Timestamp(year=y, month=1, day=1, tz="UTC").timestamp())
                     for y in (2019, 2022, 2023))
HASHES = {"ratings.csv": "cf12b74f9ad4b94a011f079e26d4270a",
          "movies.csv": "0df90835c19151f9d819d0822e190797"}


def config():
    return json.loads(CONFIG.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def batches(z):
    with z.open("ml-32m/ratings.csv") as f:
        yield from pd.read_csv(f, chunksize=500_000, dtype={
            "userId": "int32", "movieId": "int32", "timestamp": "int64", "rating": "float32"})


def in_training(ts):
    return (ts >= START) & (ts < VALID)


def prepare():
    cfg = config()
    CACHE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        for name, expected in HASHES.items():
            with z.open("ml-32m/" + name) as f:
                if hashlib.file_digest(f, "md5").hexdigest() != expected:
                    raise ValueError(f"GroupLens member hash mismatch: {name}")
        counts = []
        nrows = 0
        for chunk in batches(z):
            nrows += len(chunk)
            counts.append(chunk.loc[in_training(chunk.timestamp), "userId"].value_counts())
        counts = pd.concat(counts).groupby(level=0).sum().sort_index()
        eligible = counts[counts >= cfg["min_train"]].index.to_numpy()
        rng = np.random.default_rng(cfg["sample_seed"])
        users = np.sort(rng.choice(eligible, min(len(eligible), cfg["max_users"]), replace=False))
        frames = [chunk[chunk.userId.isin(users)] for chunk in batches(z)]
        events = pd.concat(frames, ignore_index=True)
        titles = pd.read_csv(z.open("ml-32m/movies.csv")).set_index("movieId").title
    if events.duplicated(["userId", "movieId"]).any():
        raise ValueError("Repeated user/movie pairs require a target deduplication decision")
    train = events[in_training(events.timestamp)]
    movies = np.sort(train.movieId.unique())
    events["u"] = np.searchsorted(users, events.userId)
    events["i"] = pd.Index(movies).get_indexer(events.movieId)
    events[["u", "i", "rating", "timestamp"]].to_pickle(CACHE / "events.pkl")
    np.save(CACHE / "movies.npy", movies)
    titles.loc[movies].to_csv(CACHE / "titles.csv")
    dump(RESULTS / "sample.json", dict(archive_ratings=nrows, member_md5=HASHES,
        training_window_ratings=int(counts.sum()), eligible_users=len(eligible), users=len(users),
        training_ratings=len(train), catalog=len(movies), before_window_ratings=int((events.timestamp < START).sum())))


class Dataset:
    def __init__(self):
        self.cfg = config()
        self.events = pd.read_pickle(CACHE / "events.pkl")
        self.movies = np.load(CACHE / "movies.npy")
        train = self.events[in_training(self.events.timestamp)]
        self.ratings = sparse.csr_matrix((train.rating, (train.u, train.i)),
                                         shape=(int(train.u.max()) + 1, len(self.movies)))
        self.count = np.bincount(train.i, minlength=len(self.movies))
        self.pop = np.log1p(self.count) / np.log1p(self.count.max())
        self.head = np.zeros(len(self.movies), dtype=bool)
        order = np.lexsort((self.movies, -self.count))
        self.head[order[:int(np.ceil(.2 * len(self.movies)))]] = True
        self.positive = (self.ratings >= self.cfg["positive"]).astype("float32").tocsr()
        npos = np.asarray(self.positive.sum(axis=1)).ravel()
        sums = self.positive @ self.pop
        self.fallback = npos == 0
        self.taste = np.divide(sums, npos, out=np.full_like(sums, sums.sum()/npos.sum()), where=npos > 0)
        self.cuts = np.quantile(self.taste, [1/3, 2/3])
        self.group = np.searchsorted(self.cuts, self.taste, side="left")

    def period(self, name):
        if name not in {"validation", "test"}:
            raise ValueError(name)
        lo = VALID if name == "validation" else TEST
        e = self.events
        period = e[e.timestamp.ge(lo) & (e.timestamp.lt(TEST) if name == "validation" else True)]
        pos = period[period.rating >= self.cfg["positive"]]
        warm = pos[pos.i >= 0]
        targets = {u: g.i.to_numpy() for u, g in warm.groupby("u", sort=True)}
        past = e[(e.timestamp < lo) & (e.i >= 0)]
        seen = sparse.csr_matrix((np.ones(len(past), dtype=bool), (past.u, past.i)), shape=self.ratings.shape)
        audit = dict(sample_users=self.ratings.shape[0], active_users=period.u.nunique(),
                     positive_users=pos.u.nunique(), warm_users=len(targets), period_ratings=len(period),
                     positive_targets=len(pos), warm_targets=len(warm), cold_targets=len(pos)-len(warm),
                     taste_cutpoints=self.cuts.tolist(), users_without_training_positives=int(self.fallback.sum()),
                     train_mean_taste=float(self.taste.mean()))
        return targets, seen, audit


if __name__ == "__main__":
    prepare()
