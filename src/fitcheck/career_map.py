"""Career map: Gaussian Mixture Model over O*NET occupations (decisions D6-D8).

Pipeline (fit):
  68 importance ratings  --StandardScaler-->  z-scores
                         --PCA(16)-->         16 components (85% of variance)
                         --GaussianMixture(K, covariance="tied")-->  families

Why each step:
- StandardScaler: every rating is 1-5, but some (e.g. "Mathematics") vary far
  more across occupations than others; z-scores stop high-variance ratings
  from dominating the distances.
- PCA(16): the 68 ratings are strongly correlated ("Programming" and
  "Computers and Electronics" move together). 16 components keep 85% of the
  information and leave the GMM far fewer parameters to estimate from only
  910 occupations.
- GMM, not only K-means: occupations form a continuum (K-means silhouette
  is only ~0.15), so each occupation and each user gets a PROBABILITY of
  belonging to every family ("55% Data, 30% Software ...") instead of one
  hard label.
- covariance_type="tied": all families share one covariance matrix. It had
  the lowest BIC of the four types: "full" needs 16x17/2 = 136 covariance
  parameters PER family, which 910 occupations cannot support.
- K: chosen by BIC (see scripts/train_career_map.py) as the smallest K whose
  BIC is within one random-seed standard deviation of the minimum.

Placing a user (D7) needs a 68-rating profile, but users have a CV and a
short quiz, not O*NET ratings:
1. CV skills -> the occupations that use those skills (rare skills count
   more, like IDF in search engines) -> weighted average of THEIR rating
   profiles = the CV-based estimate.
2. The quiz asks the user to rate 12 of the 68 items directly; those
   answers replace the CV-based estimate for those items.
3. The 68-value profile goes through the same scaler -> PCA -> GMM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

N_COMPONENTS = 16
COVARIANCE = "tied"
N_QUIZ_ITEMS = 12


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("S: ", "K: "))]


@dataclass
class CareerMap:
    n_families: int
    random_state: int = 0
    scaler: StandardScaler = field(init=False)
    pca: PCA = field(init=False)
    gmm: GaussianMixture = field(init=False)
    kmeans: KMeans = field(init=False)
    map_latent: np.ndarray = field(init=False)  # occupations in the 16-D space (for map placement)
    features: list[str] = field(init=False)
    occupations: pd.DataFrame = field(init=False)
    occupation_skills: pd.DataFrame = field(init=False)
    skill_weight: pd.Series = field(init=False)
    quiz_items: list[str] = field(init=False)
    family_names: dict[int, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def fit(self, occupations: pd.DataFrame, occupation_skills: pd.DataFrame) -> "CareerMap":
        self.features = feature_columns(occupations)
        X = occupations[self.features].to_numpy()
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.pca = PCA(n_components=N_COMPONENTS, random_state=self.random_state).fit(Xs)
        Z = self.pca.transform(Xs)
        self.gmm = GaussianMixture(self.n_families, covariance_type=COVARIANCE, n_init=10,
                                   reg_covar=1e-4, random_state=self.random_state).fit(Z)
        self.kmeans = KMeans(self.n_families, n_init=20, random_state=self.random_state).fit(Z)

        occ = occupations[["code", "title", "family", "job_zone"]].copy()
        probs = self.gmm.predict_proba(Z)
        occ["cluster"] = probs.argmax(1)
        occ["cluster_prob"] = probs.max(1)
        occ["kmeans_cluster"] = self.kmeans.labels_
        # 2-D layout for DRAWING the map only (the GMM itself works in 16-D).
        # Linear projections (PCA, LDA) overlapped the 21 families badly
        # (2-D silhouette below 0); t-SNE keeps similar occupations together.
        xy = TSNE(2, perplexity=15, init="pca", random_state=self.random_state).fit_transform(Z)
        occ["x"], occ["y"] = xy[:, 0], xy[:, 1]
        self.map_latent = Z
        self.occupations = occ.reset_index(drop=True)
        self._profiles = pd.DataFrame(X, columns=self.features, index=occ["code"].to_numpy())

        # Skill weights for placing users: a skill used by few occupations is
        # more informative (log inverse document frequency).
        self.occupation_skills = occupation_skills[occupation_skills["code"].isin(occ["code"])]
        n_occ = len(occ)
        df_counts = self.occupation_skills.groupby("skill")["code"].nunique()
        self.skill_weight = np.log(n_occ / df_counts)

        self.quiz_items = self._choose_quiz_items(X, occ["cluster"].to_numpy())
        return self

    def _choose_quiz_items(self, X: np.ndarray, clusters: np.ndarray,
                           max_corr: float = 0.6) -> list[str]:
        """Pick 12 ratings that separate the families well AND ask different things.

        Items are ranked by F-statistic (variance BETWEEN families divided by
        variance WITHIN families), then taken greedily, skipping any item that
        correlates above ``max_corr`` with one already chosen. Without this,
        "Installation", "Repairing", "Equipment Maintenance" and
        "Troubleshooting" all make the list but ask the same question.
        """
        from sklearn.feature_selection import f_classif
        f, _ = f_classif(X, clusters)
        corr = np.corrcoef(X, rowvar=False)
        chosen: list[int] = []
        for i in np.argsort(-f):
            if all(abs(corr[i, j]) <= max_corr for j in chosen):
                chosen.append(int(i))
            if len(chosen) == N_QUIZ_ITEMS:
                break
        return [self.features[i] for i in chosen]

    # --------------------------------------------------------- transforms
    def _to_latent(self, profiles: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(profiles))

    def family_probabilities(self, profiles: np.ndarray) -> np.ndarray:
        return self.gmm.predict_proba(self._to_latent(np.atleast_2d(profiles)))

    def map_xy(self, profiles: np.ndarray, k: int = 8) -> np.ndarray:
        """Where to draw a new profile on the map.

        t-SNE cannot place new points, so a user is drawn at the
        distance-weighted average position of the k occupations nearest to
        them in the 16-D space the GMM uses.
        """
        out = []
        xy = self.occupations[["x", "y"]].to_numpy()
        for z in self._to_latent(np.atleast_2d(profiles)):
            d = np.linalg.norm(self.map_latent - z, axis=1)
            idx = np.argsort(d)[:k]
            w = 1 / (d[idx] + 1e-6)
            out.append((xy[idx] * w[:, None]).sum(0) / w.sum())
        return np.array(out)

    # ------------------------------------------------------ user placement
    def profile_from_skills(self, skills: set[str]) -> tuple[np.ndarray, pd.Series]:
        """CV-based 68-rating estimate: weighted average of the profiles of the
        occupations that use the CV's skills. Returns (profile, occupation weights)."""
        os_ = self.occupation_skills[self.occupation_skills["skill"].isin(skills)]
        if os_.empty:  # no known skills: fall back to the average occupation
            return self._profiles.mean().to_numpy(), pd.Series(dtype=float)
        w = os_.assign(w=os_["skill"].map(self.skill_weight)).groupby("code")["w"].sum()
        w = w / w.sum()
        prof = (self._profiles.loc[w.index].mul(w, axis=0)).sum().to_numpy()
        return prof, w.sort_values(ascending=False)

    def family_mix_from_skills(self, skills: set[str]) -> np.ndarray:
        """Smooth family mix for a skill set, used by the fit model.

        Weighted average of the GMM memberships of the occupations that use
        the skills (same IDF weights as ``profile_from_skills``). Running the
        GMM on the averaged profile instead gives near one-hot mixes that can
        jump between families when one skill is added; this version moves
        gradually, so adding a job's own skills almost always moves a CV
        towards that job.
        """
        if not hasattr(self, "_occ_membership"):
            self._occ_membership = self.gmm.predict_proba(self.map_latent)
            self._occ_row = {c: i for i, c in enumerate(self.occupations["code"])}
        _, w = self.profile_from_skills(skills)
        if w.empty:
            return np.full(self.n_families, 1 / self.n_families)
        rows = [self._occ_row[c] for c in w.index]
        return (self._occ_membership[rows] * w.to_numpy()[:, None]).sum(axis=0)

    def place_user(self, skills: set[str], quiz: dict[str, float] | None = None) -> dict:
        """Full D7 placement: CV estimate, then quiz answers override their items.

        ``quiz`` maps a feature name (one of ``quiz_items``) to a 1-5 rating.
        """
        profile, occ_weights = self.profile_from_skills(skills)
        profile = profile.copy()
        for item, rating in (quiz or {}).items():
            profile[self.features.index(item)] = float(np.clip(rating, 1, 5))
        probs = self.family_probabilities(profile)[0]
        xy = self.map_xy(profile)[0]
        return {
            "profile": pd.Series(profile, index=self.features),
            "family_probs": pd.Series(probs, index=[self.family_names.get(i, f"Family {i}")
                                                    for i in range(self.n_families)]).sort_values(ascending=False),
            "xy": xy,
            "nearest_occupations": self.nearest_occupations(profile),
            "evidence_occupations": occ_weights.head(10),
        }

    def nearest_occupations(self, profile: np.ndarray, n: int = 10) -> pd.DataFrame:
        """Occupations closest to a profile in the standardised 68-rating space."""
        z_user = self.scaler.transform(np.atleast_2d(profile))
        z_occ = self.scaler.transform(self._profiles.to_numpy())
        d = np.linalg.norm(z_occ - z_user, axis=1)
        out = self.occupations.assign(distance=d).nsmallest(n, "distance")
        # Similarity in 0-100: 100 = identical profile.
        out["similarity"] = (100 * np.exp(-out["distance"] / np.sqrt(len(self.features)))).round(1)
        return out

    def skill_gaps(self, profile: np.ndarray, code: str, n: int = 8) -> pd.DataFrame:
        """Ratings where an occupation needs more than the user's profile shows."""
        target = self._profiles.loc[code]
        gap = (target - pd.Series(profile, index=self.features)).sort_values(ascending=False)
        return gap[gap > 0].head(n).rename("gap").to_frame().assign(required=target[gap.index[:n]])
