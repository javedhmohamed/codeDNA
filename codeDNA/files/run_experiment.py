#!/usr/bin/env python3
"""
Main experiment driver.

For each (dataset, k, error rate, seed):
  simulate reads once, extract per-sequence count and depth, then run stratified
  5-fold CV. Inside each fold the IDF, the global count histogram and the fitted
  mixture model are computed from TRAINING sequences only and applied unchanged
  to the test fold, so no test information reaches the representation.

Three representations are compared, which doubles as the ablation:
  baseline : raw k-mer count vector
  tfidf    : tf * log(N/df)                      (eq. 1)
  proposed : tf * log(N/df) * (1 - P(error|c))   (eq. 1 + eq. 3)
"""
import argparse
import json
import os
import sys
import time
import numpy as np
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import encode, extract_corpus, fit_mixture
from verify_data import load_promoters, load_splice

DATA = "/home/claude/exp/data"


def load_gene_family(path, max_len=None):
    seqs, labels = [], []
    with open(path) as fh:
        fh.readline()
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            if len(p) < 2:
                continue
            s = p[0].upper()
            if max_len:
                s = s[:max_len]
            seqs.append(s)
            labels.append(p[1].strip())
    return seqs, labels


def get_dataset(name, max_len=3000):
    if name == "promoter":
        s, y = load_promoters(f"{DATA}/promoters.data")
    elif name == "splice":
        s, y = load_splice(f"{DATA}/splice.data")
    elif name == "genefamily":
        s, y = load_gene_family(f"{DATA}/human_data.txt", max_len=max_len)
    else:
        raise ValueError(name)
    return s, np.asarray(y)


RF_TREES = 50


def make_clf(name, seed):
    if name == "svm":
        return LinearSVC(C=1.0, max_iter=50000, tol=1e-3, random_state=seed, dual="auto")
    if name == "rf":
        return RandomForestClassifier(n_estimators=RF_TREES, random_state=seed,
                                      n_jobs=-1, min_samples_leaf=1)
    if name == "mnb":
        return MultinomialNB(alpha=0.1)
    raise ValueError(name)


def weight_matrix(tf, idf, conf=None):
    """Column-scale a sparse count matrix."""
    scale = idf if conf is None else idf * conf
    return tf @ sparse.diags(scale.astype(np.float32))


def run_cell(seqs, y, k, read_len, coverage, err, seed, clf_names, n_folds=5,
             mix_maxiter=60):
    enc = [encode(s) for s in seqs]
    t0 = time.time()
    tf, dfc, nreads = extract_corpus(enc, k, read_len, coverage, err,
                                     np.random.default_rng(seed))
    t_extract = time.time() - t0

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    t_mix_total = 0.0

    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        # ---- statistics from training sequences only
        total = np.asarray(tf[tr].sum(axis=0)).ravel()
        df = np.asarray(dfc[tr].sum(axis=0)).ravel()
        N = int(nreads[tr].sum())

        with np.errstate(divide="ignore", invalid="ignore"):
            idf = np.log(np.maximum(N, 1) / np.maximum(df, 1.0))
        idf = np.maximum(np.nan_to_num(idf, nan=0.0, posinf=0.0), 0.0)

        tot_int = np.rint(total).astype(np.int64)
        present = tot_int[tot_int > 0]
        if present.size:
            hist = np.bincount(tot_int[tot_int > 0])
            tm = time.time()
            fit = fit_mixture(hist, seed=seed, maxiter=mix_maxiter)
            t_mix_total += time.time() - tm
        else:
            fit = None

        if fit is not None and not fit.get("degenerate", False):
            pe = fit["p_error"]
            cl = np.clip(tot_int, 0, len(pe) - 1)
            conf = (1.0 - pe[cl]).astype(np.float32)
        else:
            # unidentifiable fit: fall back to TF-IDF with no error weighting
            conf = np.ones_like(idf, dtype=np.float32)

        reps = {
            "baseline": tf,
            "tfidf": weight_matrix(tf, idf),
            "proposed": weight_matrix(tf, idf, conf),
        }

        for rep_name, X in reps.items():
            Xtr, Xte = X[tr], X[te]
            for cname in clf_names:
                clf = make_clf(cname, seed)
                Xa, Xb = (Xtr, Xte)
                if cname == "rf":
                    Xa, Xb = Xa.toarray(), Xb.toarray()
                try:
                    tfit = time.time()
                    clf.fit(Xa, y[tr])
                    tfit = time.time() - tfit
                    pred = clf.predict(Xb)
                except Exception as exc:  # record rather than abort the sweep
                    out.append(dict(fold=fold, rep=rep_name, clf=cname,
                                    error=str(exc)[:120]))
                    continue
                acc = accuracy_score(y[te], pred)
                pr, rc, f1, _ = precision_recall_fscore_support(
                    y[te], pred, average="macro", zero_division=0)
                out.append(dict(fold=fold, rep=rep_name, clf=cname,
                                acc=float(acc), f1=float(f1),
                                prec=float(pr), rec=float(rc),
                                fit_s=float(tfit)))

        if fold == 0 and fit is not None:
            out.append(dict(fold=-1, rep="_mixture", clf="_",
                            pi_e=fit["pi_e"], mu_e=fit["mu_e"],
                            mu_hom=fit["mu_hom"], objective=fit["objective"],
                            degenerate=bool(fit.get("degenerate", False)),
                            p_err_median=float(fit.get("p_err_median", float("nan"))),
                            p_err_1=float(fit["p_error"][1]) if len(fit["p_error"]) > 1 else None,
                            frac_singleton=float((tot_int == 1).sum() / max(present.size, 1)),
                            distinct=int(present.size), vocab=int(4 ** k),
                            conf_mean=float(conf[tot_int > 0].mean()),
                            frac_zeroed=float((conf[tot_int > 0] < 0.01).mean())))

    return out, dict(t_extract=t_extract, t_mixture=t_mix_total,
                     n_reads=int(nreads.sum()),
                     nnz_tf=int(tf.nnz), vocab=int(4 ** k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--errors", default="0.0,0.001,0.005,0.01,0.02,0.05")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--clf", default="svm,rf,mnb")
    ap.add_argument("--coverage", type=float, default=30.0)
    ap.add_argument("--read-len", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=3000)
    ap.add_argument("--rf-trees", type=int, default=50)
    args = ap.parse_args()

    global RF_TREES
    RF_TREES = args.rf_trees
    seqs, y = get_dataset(args.dataset, max_len=args.max_len)
    if args.limit:
        rs = np.random.default_rng(0)
        idx = rs.permutation(len(seqs))[:args.limit]
        seqs = [seqs[i] for i in idx]
        y = y[idx]

    errors = [float(x) for x in args.errors.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    clf_names = args.clf.split(",")

    records = []
    for err in errors:
        for seed in seeds:
            t0 = time.time()
            rows, meta = run_cell(seqs, y, args.k, args.read_len, args.coverage,
                                  err, seed, clf_names)
            for r in rows:
                r.update(dataset=args.dataset, k=args.k, err=err, seed=seed)
                records.append(r)
            records.append(dict(dataset=args.dataset, k=args.k, err=err,
                                seed=seed, rep="_meta", clf="_", **meta))
            print(f"  {args.dataset} k={args.k} err={err} seed={seed} "
                  f"({time.time()-t0:.1f}s, extract {meta['t_extract']:.1f}s, "
                  f"mix {meta['t_mixture']:.1f}s)", flush=True)
        # checkpoint after each error rate so a interrupted sweep keeps its work
        with open(args.out, "w") as fh:
            json.dump(records, fh)

    with open(args.out, "w") as fh:
        json.dump(records, fh)
    print(f"wrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
