"""Train and evaluate the career map (GMM with a K-means baseline), decisions D6-D8.

Steps
1. BIC search: GMM with 4 covariance types x K = 2..40, 3 random seeds each.
2. Choose the covariance type with the lowest BIC, then K = the smallest K whose
   mean BIC is within one seed standard deviation of that type's minimum
   (differences smaller than seed-to-seed noise are not meaningful).
3. K-means baseline: silhouette for K = 2..40, and the same K as the GMM.
4. Adjusted Rand index (ARI) of both against the official O*NET families.
5. Experiment: add the 52 abilities (120 features) and compare.
6. Fit the final CareerMap, save it, and print a summary of each family so
   the families can be named by a person (D8: name AFTER looking).

Run:  .venv/Scripts/python scripts/train_career_map.py
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from fitcheck import paths, viz
from fitcheck.career_map import COVARIANCE, N_COMPONENTS, CareerMap, feature_columns
from fitcheck.career_map_names import FAMILY_NAMES

K_RANGE = range(2, 41)
SEEDS = (0, 1, 2)
COV_TYPES = ("full", "tied", "diag", "spherical")


def latent(X: np.ndarray, n_components: int = N_COMPONENTS) -> np.ndarray:
    return PCA(n_components=n_components, random_state=0).fit_transform(StandardScaler().fit_transform(X))


def bic_search(Z: np.ndarray, families: np.ndarray) -> pd.DataFrame:
    rows = []
    for cov in COV_TYPES:
        for k in K_RANGE:
            bics, labels = [], []
            for seed in SEEDS:
                g = GaussianMixture(k, covariance_type=cov, n_init=5, reg_covar=1e-4,
                                    random_state=seed).fit(Z)
                bics.append(g.bic(Z))
                labels.append(g.predict(Z))
            stability = np.mean([adjusted_rand_score(labels[i], labels[j])
                                 for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))])
            rows.append({"cov": cov, "k": k, "bic_mean": np.mean(bics), "bic_sd": np.std(bics),
                         "seed_stability": stability, "ari_official": adjusted_rand_score(families, labels[0])})
        print(f"  BIC search: {cov} done")
    return pd.DataFrame(rows)


def choose_k(bic: pd.DataFrame, cov: str) -> int:
    d = bic[bic["cov"] == cov]
    threshold = d["bic_mean"].min() + d["bic_sd"].mean()
    return int(d.loc[d["bic_mean"] <= threshold, "k"].min())


def kmeans_curve(Z: np.ndarray, families: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=10, random_state=0).fit(Z)
        rows.append({"k": k, "silhouette": silhouette_score(Z, km.labels_), "inertia": km.inertia_,
                     "ari_official": adjusted_rand_score(families, km.labels_)})
    return pd.DataFrame(rows)


def plot_bic(bic: pd.DataFrame, chosen_cov: str, chosen_k: int) -> None:
    viz.apply_style()
    fig, ax = viz.plt.subplots(figsize=(7.5, 4.2))
    for i, cov in enumerate(COV_TYPES):
        d = bic[bic["cov"] == cov]
        ax.plot(d["k"], d["bic_mean"] / 1000, color=viz.SERIES[i], label=cov)
        ax.annotate(cov, (d["k"].iloc[-1], d["bic_mean"].iloc[-1] / 1000), xytext=(4, 0),
                    textcoords="offset points", va="center", color=viz.INK_2, fontsize=9)
    sel = bic[(bic["cov"] == chosen_cov) & (bic["k"] == chosen_k)].iloc[0]
    ax.scatter([chosen_k], [sel["bic_mean"] / 1000], s=60, color=viz.INK, zorder=5)
    ax.annotate(f"chosen: {chosen_cov}, K = {chosen_k}", (chosen_k, sel["bic_mean"] / 1000),
                xytext=(0, 16), textcoords="offset points", ha="center", color=viz.INK, fontsize=9)
    ax.set_ylim(bic["bic_mean"].min() / 1000 - 1, bic[bic["cov"] != "spherical"]["bic_mean"].quantile(0.9) / 1000)
    ax.set_xlabel("number of families K")
    ax.set_ylabel("BIC (thousands, lower is better)")
    ax.set_title("GMM model selection: BIC by covariance type")
    ax.legend(loc="upper left", ncols=4)
    viz.save(fig, paths.FIGURES / "career_map_bic.png")


def plot_silhouette(km: pd.DataFrame, chosen_k: int) -> None:
    viz.apply_style()
    fig, ax = viz.plt.subplots(figsize=(7.5, 3.4))
    ax.plot(km["k"], km["silhouette"], color=viz.SERIES[0])
    ax.axvline(chosen_k, color=viz.AXIS, lw=1, ls="--")
    ax.annotate(f"K = {chosen_k}", (chosen_k, km["silhouette"].max()), xytext=(4, 0),
                textcoords="offset points", color=viz.INK_2, fontsize=9)
    ax.set_ylim(0, max(0.3, km["silhouette"].max() + 0.03))
    ax.set_xlabel("number of clusters K")
    ax.set_ylabel("silhouette (higher = better separated)")
    ax.set_title("K-means baseline: clusters overlap at every K")
    viz.save(fig, paths.FIGURES / "career_map_kmeans_silhouette.png")


def plot_map(cm: CareerMap) -> None:
    viz.apply_style()
    occ = cm.occupations
    fig, ax = viz.plt.subplots(figsize=(10, 7.5))
    ax.scatter(occ["x"], occ["y"], s=10, color=viz.MUTED, alpha=0.8, linewidths=0)
    for c, grp in occ.groupby("cluster"):
        cx, cy = grp["x"].median(), grp["y"].median()
        ax.annotate(cm.family_names.get(c, f"Family {c}"), (cx, cy), ha="center", va="center",
                    fontsize=7.5, color=viz.INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=viz.AXIS, lw=0.5, alpha=0.9))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE layout: nearby dots have similar skill profiles (axes have no units)")
    ax.set_title(f"Career map: {len(occ)} occupations, {cm.n_families} GMM families (label = family centre)")
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    viz.save(fig, paths.FIGURES / "career_map.png")


def describe_families(cm: CareerMap, occupations: pd.DataFrame) -> str:
    """Text summary per family: size, top occupations, official families, top features."""
    feats = cm.features
    z = pd.DataFrame(cm.scaler.transform(occupations[feats].to_numpy()), columns=feats)
    z["cluster"] = cm.occupations["cluster"].to_numpy()
    centroid = z.groupby("cluster").mean()
    lines = []
    for c in range(cm.n_families):
        g = cm.occupations[cm.occupations["cluster"] == c].sort_values("cluster_prob", ascending=False)
        top_feats = centroid.loc[c].sort_values(ascending=False).head(5).index.str[3:].tolist()
        fams = g["family"].value_counts().head(3).to_dict()
        lines.append(f"[{c}] n={len(g)} name={cm.family_names.get(c)!r}\n"
                     f"    occupations: {g['title'].head(8).tolist()}\n"
                     f"    official families: {fams}\n    high on: {top_feats}")
    return "\n".join(lines)


def main() -> None:
    occ = pd.read_parquet(paths.PROCESSED / "occupations.parquet")
    occ_skills = pd.read_parquet(paths.PROCESSED / "occupation_skills.parquet")
    feats = feature_columns(occ)
    families = occ["family"].factorize()[0]
    Z = latent(occ[feats].to_numpy())

    print("1. BIC search ...")
    bic = bic_search(Z, families)
    bic.to_csv(paths.REPORTS / "career_map_bic.csv", index=False)
    best_cov = bic.loc[bic["bic_mean"].idxmin(), "cov"]
    assert best_cov == COVARIANCE, f"lowest BIC is now '{best_cov}'; update career_map.COVARIANCE"
    k = choose_k(bic, best_cov)
    print(f"   lowest BIC covariance: {best_cov}; chosen K = {k}")

    print("2. K-means baseline ...")
    km = kmeans_curve(Z, families)
    km.to_csv(paths.REPORTS / "career_map_kmeans.csv", index=False)

    print("3. Abilities experiment ...")
    abil = pd.read_parquet(paths.PROCESSED / "occupation_abilities.parquet").set_index("code").loc[occ["code"]]
    X120 = np.hstack([occ[feats].to_numpy(), abil.to_numpy()])
    Z120 = latent(X120, n_components=int(np.searchsorted(np.cumsum(
        PCA().fit(StandardScaler().fit_transform(X120)).explained_variance_ratio_), 0.85) + 1))
    g120 = GaussianMixture(k, covariance_type=best_cov, n_init=5, reg_covar=1e-4, random_state=0).fit(Z120)

    print("4. Final model ...")
    cm = CareerMap(n_families=k).fit(occ, occ_skills)
    cm.family_names = dict(FAMILY_NAMES) if len(FAMILY_NAMES) == k else {}
    gmm_labels = cm.occupations["cluster"].to_numpy()
    km_labels = cm.occupations["kmeans_cluster"].to_numpy()

    metrics = {
        "n_occupations": int(len(occ)), "n_features": len(feats), "pca_components": N_COMPONENTS,
        "pca_variance_kept": float(cm.pca.explained_variance_ratio_.sum()),
        "covariance": best_cov, "k": k,
        "gmm_ari_vs_official_families": float(adjusted_rand_score(families, gmm_labels)),
        "kmeans_ari_vs_official_families": float(adjusted_rand_score(families, km_labels)),
        "gmm_vs_kmeans_ari": float(adjusted_rand_score(gmm_labels, km_labels)),
        "gmm_silhouette": float(silhouette_score(cm.pca.transform(cm.scaler.transform(occ[feats].to_numpy())), gmm_labels)),
        "kmeans_silhouette": float(km.loc[km["k"] == k, "silhouette"].iloc[0]),
        "kmeans_best_silhouette_k": int(km.loc[km["silhouette"].idxmax(), "k"]),
        "mean_max_membership_prob": float(cm.occupations["cluster_prob"].mean()),
        "share_occupations_below_80pct_membership": float((cm.occupations["cluster_prob"] < 0.8).mean()),
        "abilities_experiment_ari_vs_official": float(adjusted_rand_score(families, g120.predict(Z120))),
        "abilities_experiment_pca_components": int(Z120.shape[1]),
        "quiz_items": cm.quiz_items,
    }
    (paths.REPORTS / "career_map_metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(cm, paths.MODELS / "career_map.joblib")
    cm.occupations.to_parquet(paths.PROCESSED / "occupation_map.parquet", index=False)

    plot_bic(bic, best_cov, k)
    plot_silhouette(km, k)
    plot_map(cm)
    summary = describe_families(cm, occ)
    (paths.REPORTS / "career_map_families.txt").write_text(summary, encoding="utf-8")
    print(json.dumps({k_: v for k_, v in metrics.items() if k_ != "quiz_items"}, indent=2))
    print("quiz items:", cm.quiz_items)
    print(summary)


if __name__ == "__main__":
    main()
