"""Compute the decoy-oriented difference features (src/v2/diff_features.py) for the
existing v2 pair sets and store them as `D` in artifacts/v2_pairs/<split>.npz; the
learned word lists go to artifacts/v2_pairs/word_lists.json."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.utils.config import ARTIFACTS_DIR, TRAIN_DIR  # noqa: E402
from src.v2.candgen import CountryIndex  # noqa: E402
from src.v2.diff_features import diff_matrix, learn_word_lists  # noqa: E402
from src.v2.normalize import name_key  # noqa: E402

PAIRS = ARTIFACTS_DIR / "v2_pairs"
CACHE = ARTIFACTS_DIR / "v2_cache" / "train"
_IX: dict = {}


def _ix(c):
    if c not in _IX:
        _IX[c] = CountryIndex(CACHE / c)
    return _IX[c]


def _chunk(args):
    c, rows, qn, qa, qk, decoy, filler = args
    ix = _ix(c)
    cn = [ix.text("raw_names", r) for r in rows]
    ca = [ix.text("raw_addrs", r) for r in rows]
    ck = [ix.text("name_key", r) for r in rows]
    return diff_matrix(qn, qa, qk, cn, ca, ck, decoy, filler)


def main():
    t0 = time.time()
    s1 = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    raw = {e: (n, a) for e, n, a in zip(s1["entity_id"], s1["business_name"], s1["business_address"])}
    comb_i = json.loads((PAIRS / "meta.json").read_text())["features"].index("comb")
    data = {sp: dict(np.load(PAIRS / f"{sp}.npz")) for sp in ("train", "val")}

    # learn word lists on a train sample: positives + hard negatives
    d = data["train"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d["y"]), 600_000, replace=False)
    lab = np.where(d["y"][idx] == 1, 1, np.where(d["X"][idx, comb_i] > 1.4, 0, -1))
    ents = d["entity"][d["group"][idx]]
    qk = [name_key(raw[e][0]) for e in ents]
    ck = [_ix(c).text("name_key", int(r)) for c, r in zip(d["ent_country"][d["group"][idx]], d["rows"][idx])]
    decoy, filler = learn_word_lists(qk, ck, lab)
    (PAIRS / "word_lists.json").write_text(json.dumps({"decoy": sorted(decoy), "filler": sorted(filler)}, indent=0))
    print(f"[{time.time()-t0:.0f}s] learned {len(decoy)} decoy words, {len(filler)} filler words; "
          f"decoy sample {sorted(decoy)[:25]}; filler {sorted(filler)[:40]}", flush=True)

    with ProcessPoolExecutor(12) as pool:
        for sp, d in data.items():
            ents = d["entity"][d["group"]]
            ctry = d["ent_country"][d["group"]]
            tasks = []
            B = 50_000
            for a in range(0, len(ents), B):
                e = ents[a : a + B]
                c = ctry[a : a + B]
                assert (c == c[0]).all() or True
                for cc in np.unique(c):
                    m = c == cc
                    qn = [raw[x][0] for x in e[m]]
                    qa = [raw[x][1] for x in e[m]]
                    tasks.append(((a, m), (str(cc), d["rows"][a : a + B][m].tolist(), qn, qa, [name_key(x) for x in qn], decoy, filler)))
            D = np.zeros((len(ents), 25), np.float32)
            for (a, m), res in zip([t[0] for t in tasks], pool.map(_chunk, [t[1] for t in tasks])):
                D[a : a + len(m)][m] = res
            d["D"] = D
            np.savez(PAIRS / f"{sp}.npz", **d)
            print(f"[{time.time()-t0:.0f}s] {sp}: diff features {D.shape}", flush=True)


if __name__ == "__main__":
    main()
