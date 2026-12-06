import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer

ADULT_SEEDS = 5      # set to 1 for a quick test run
GERMAN_SEEDS = 10
METHODS = ["Baseline", "Reweighing", "Feldman", "Reductions", "Hardt"]
SETTINGS = [("adult", "sex"), ("adult", "race"), ("adult", "age"),
            ("german", "sex"), ("german", "age")]
PRIV, UNPRIV = "Priv", "Unpriv"
AGE_CUTOFF = 25      # privileged group: age >= 25


def load(dataset, attr):
    if dataset == "adult":
        df = fetch_openml("adult", version=2, as_frame=True, parser="liac-arff").frame
        y = (df["class"] == ">50K").astype(int)
        if attr == "sex":
            prot = np.where(df["sex"].astype(str) == "Male", PRIV, UNPRIV)
        elif attr == "race":
            prot = np.where(df["race"].astype(str) == "White", PRIV, UNPRIV)
        else:
            prot = np.where(df["age"].astype(float) >= AGE_CUTOFF, PRIV, UNPRIV)
    else:
        df = fetch_openml("credit-g", version=1, as_frame=True, parser="liac-arff").frame
        y = (df["class"] == "good").astype(int)
        if attr == "sex":
            prot = np.where(df["personal_status"].astype(str).str.startswith("female"),
                            UNPRIV, PRIV)
        else:
            prot = np.where(df["age"].astype(float) >= AGE_CUTOFF, PRIV, UNPRIV)
    drop_col = "personal_status" if (dataset == "german" and attr == "sex") else attr
    feats = df.drop(columns=["class", drop_col])
    return feats, y, pd.Series(prot, index=df.index)


def raw_model(kind):
    if kind == "logreg":
        return LogisticRegression(max_iter=1000)
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=0)


def metrics(pred, y_true, s):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    p = (s == PRIV).values
    u = (s == UNPRIV).values
    acc = (pred == y_true).mean()
    dp = abs(pred[p].mean() - pred[u].mean())
    eo = abs(pred[p & (y_true == 1)].mean() - pred[u & (y_true == 1)].mean())
    di = pred[u].mean() / pred[p].mean()
    return acc, dp, eo, di


def feldman_repair(Xtr, str_, Xte, ste, cols):
    """Simplified Feldman et al. repair (full repair, lambda = 1), numeric features only."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[cols] = Xtr[cols].astype(float)
    Xte[cols] = Xte[cols].astype(float)
    qs = np.linspace(0, 1, 101)
    groups = [PRIV, UNPRIV]
    for c in cols:
        sv = {g: np.sort(Xtr.loc[(str_ == g).values, c].values) for g in groups}
        med = np.median(np.vstack([np.quantile(sv[g], qs) for g in groups]), axis=0)
        for X_, s_ in ((Xtr, str_), (Xte, ste)):
            for g in groups:
                m = (s_ == g).values
                v = X_.loc[m, c].values
                q = np.searchsorted(sv[g], v, side="right") / len(sv[g])
                X_.loc[m, c] = np.interp(q, qs, med)
    return Xtr, Xte


def run_methods(kind, Xtr, Xte, ytr, str_, ste, num_cols):
    out = {}
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)

    # Baseline
    base = raw_model(kind).fit(A, ytr)
    out["Baseline"] = (base.predict(A), base.predict(B))

    # Reweighing (Kamiran & Calders)
    w = np.ones(len(ytr))
    for s in [PRIV, UNPRIV]:
        for label in [0, 1]:
            mask = ((str_ == s) & (ytr == label)).values
            w[mask] = (str_ == s).mean() * (ytr == label).mean() / mask.mean()
    rw = raw_model(kind).fit(A, ytr, sample_weight=w)
    out["Reweighing"] = (rw.predict(A), rw.predict(B))

    # Disparate impact remover (Feldman et al.), simplified
    Ftr, Fte = feldman_repair(Xtr, str_, Xte, ste, num_cols)
    sc2 = StandardScaler().fit(Ftr)
    C, D = sc2.transform(Ftr), sc2.transform(Fte)
    fd = raw_model(kind).fit(C, ytr)
    out["Feldman"] = (fd.predict(C), fd.predict(D))

    # Reductions (Agarwal et al.)
    eg = ExponentiatedGradient(raw_model(kind), constraints=DemographicParity(), eps=0.01)
    eg.fit(A, ytr, sensitive_features=str_)
    out["Reductions"] = (eg.predict(A, random_state=0), eg.predict(B, random_state=0))

    # Equalized odds post-processing (Hardt et al.)
    post = ThresholdOptimizer(estimator=base, constraints="equalized_odds",
                              objective="accuracy_score", prefit=True,
                              predict_method="predict_proba")
    post.fit(A, ytr, sensitive_features=str_)
    out["Hardt"] = (post.predict(A, sensitive_features=str_, random_state=0),
                    post.predict(B, sensitive_features=ste, random_state=0))
    return out


rows = []
for dataset, attr in SETTINGS:
    seeds = range(ADULT_SEEDS) if dataset == "adult" else range(GERMAN_SEEDS)
    feats, y, sens = load(dataset, attr)
    print(dataset, attr, "unprivileged share:", round((sens == UNPRIV).mean(), 3), flush=True)
    X = pd.get_dummies(feats).astype(float)
    num_cols = [c for c in feats.columns if pd.api.types.is_numeric_dtype(feats[c])]
    for kind in ["logreg", "tree"]:
        for seed in seeds:
            Xtr, Xte, ytr, yte, str_, ste = train_test_split(
                X, y, sens, test_size=0.3, random_state=seed, stratify=y)
            Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
            ytr, yte = ytr.reset_index(drop=True), yte.reset_index(drop=True)
            str_, ste = str_.reset_index(drop=True), ste.reset_index(drop=True)
            out = run_methods(kind, Xtr, Xte, ytr, str_, ste, num_cols)
            for name, (ptr, pte) in out.items():
                for split, p, yy, ss in (("train", ptr, ytr, str_), ("test", pte, yte, ste)):
                    a, d, e, i = metrics(p, yy, ss)
                    rows.append(dict(dataset=dataset, attr=attr, model=kind, method=name,
                                     seed=seed, split=split, acc=a, di=i, dp=d, eo=e))
            print(dataset, attr, kind, "seed", seed, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
summary = df.groupby(["dataset", "attr", "model", "method", "split"])[["acc", "di", "dp", "eo"]] \
            .agg(["mean", "std"]).round(3)
print(summary)

# plots: train vs test fairness gaps
for dataset, attr in SETTINGS:
    for kind in ["logreg", "tree"]:
        sub = df[(df["dataset"] == dataset) & (df["attr"] == attr) & (df["model"] == kind)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric, title in zip(axes, ["dp", "eo"],
                                     ["Demographic parity difference",
                                      "Equal opportunity difference"]):
            g = sub.groupby(["method", "split"])[metric].agg(["mean", "std"]).unstack()
            g = g.reindex(METHODS)
            x = np.arange(len(g))
            ax.bar(x - 0.2, g[("mean", "train")], 0.4,
                   yerr=g[("std", "train")].fillna(0), label="train")
            ax.bar(x + 0.2, g[("mean", "test")], 0.4,
                   yerr=g[("std", "test")].fillna(0), label="test")
            ax.set_xticks(x)
            ax.set_xticklabels(g.index, rotation=20)
            ax.set_title(title)
            ax.legend()
        fig.suptitle(dataset + " / " + attr + " / " + kind)
        fig.tight_layout()
        fig.savefig("gap_" + dataset + "_" + attr + "_" + kind + ".png", dpi=150)
        plt.close(fig)
print("saved results.csv and plots")