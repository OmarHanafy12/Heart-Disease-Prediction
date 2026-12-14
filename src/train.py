from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from faiss.contrib.e_means import NumpyEmeans
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from src.data import PROJECT_ROOT
from src.evaluate import evaluate_predictions, metrics_to_dataframe
from src.features import build_preprocessor

CONFIG_PATH = PROJECT_ROOT / "configs/config.yaml"


def _to_dense_float32(X) -> np.ndarray:
    arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return np.ascontiguousarray(arr, dtype=np.float32)


# Base 2-cluster binary classifier aligning cluster centroids to target labels and scoring by relative squared centroid distance.
class _TwoClusterClassifier(ClassifierMixin, BaseEstimator):
    def _align_centroids(
        self, centroids: np.ndarray, cluster_labels: np.ndarray, y
    ) -> None:
        classes, y_idx = np.unique(np.asarray(y), return_inverse=True)
        if len(classes) != 2:
            raise ValueError("2-cluster classifier requires binary target labels.")
        self.classes_ = classes

        pos_rates = [
            float(y_idx[cluster_labels == c].mean()) if np.any(cluster_labels == c) else -1.0
            for c in (0, 1)
        ]
        pos_cluster = int(pos_rates[1] >= pos_rates[0])
        neg_cluster = 1 - pos_cluster
        self.centroids_ = np.vstack([centroids[neg_cluster], centroids[pos_cluster]]).astype(
            np.float32, copy=False
        )

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "centroids_")
        X_arr = _to_dense_float32(X)
        dists_sq = euclidean_distances(X_arr, self.centroids_, squared=True)
        d0, d1 = dists_sq[:, 0], dists_sq[:, 1]
        denom = d0 + d1
        p1 = np.clip(np.where(denom > 0, d0 / denom, 0.5), 0.0, 1.0).astype(float)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        idx = (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        return self.classes_[idx]


# Binary classifier built on 2-cluster K-Means with train-fold label alignment and relative centroid-distance probabilities.
class KMeansClassifier(_TwoClusterClassifier):
    def __init__(self, n_init: int | str = 10, max_iter: int = 300, random_state: int = 42):
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        X_arr = _to_dense_float32(X)
        self.n_features_in_ = X_arr.shape[1]
        km = KMeans(
            n_clusters=2,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        labels = km.fit_predict(X_arr)
        self._align_centroids(km.cluster_centers_, labels, y)
        return self


# Binary classifier built on Meta FAIR's 2-cluster E-Means (arXiv:2611.09501) with train-fold label alignment and relative centroid-distance probabilities.
class EMeansClassifier(_TwoClusterClassifier):
    def __init__(
        self,
        nepochs: int | float = 5,
        batch_law: str = "auto",
        random_state: int = 42,
    ):
        self.nepochs = nepochs
        self.batch_law = batch_law
        self.random_state = random_state

    def fit(self, X, y):
        X_arr = _to_dense_float32(X)
        self.n_features_in_ = X_arr.shape[1]
        em = NumpyEmeans(
            d=self.n_features_in_,
            k=2,
            nepochs=self.nepochs,
            batch_law=self.batch_law,
            seed=self.random_state,
        )
        em.train(X_arr)
        _, labels = em.assign(X_arr)
        self._align_centroids(em.centroids, labels, y)
        return self


# Run out-of-fold cross-validation for an estimator and return evaluation metrics.
def run_cv_experiment(
    estimator,
    X,
    y,
    cv,
    *,
    model_name: str = "Model",
    preprocessor=None,
    **eval_kwargs,
) -> dict:
    prep = build_preprocessor() if preprocessor is None else preprocessor
    pipeline = make_pipeline(prep, estimator)

    oof_prob = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    y_arr = np.asarray(y)
    fold_aucs = np.asarray(
        [roc_auc_score(y_arr[val_idx], oof_prob[val_idx]) for _, val_idx in cv.split(X, y)],
        dtype=float,
    )

    metrics = evaluate_predictions(
        y_true=y,
        y_prob=oof_prob,
        model_name=model_name,
        **eval_kwargs,
    )
    metrics["fold_auc_mean"] = fold_aucs.mean().item()
    metrics["fold_auc_std"] = fold_aucs.std(ddof=1).item()
    return metrics


# Sort experiment metric dictionaries into a ranked leaderboard DataFrame.
def rank_experiments(
    results: list[dict] | dict,
    *,
    sort_by: tuple[str, ...] = ("roc_auc", "f1", "recall"),
) -> pd.DataFrame:
    if isinstance(results, dict) and results and all(isinstance(v, dict) for v in results.values()):
        results = list(results.values())
    df = metrics_to_dataframe(results).sort_values(by=list(sort_by), ascending=False)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


# Load YAML pipeline and model configuration.
def load_config(config_path: str | Path = CONFIG_PATH) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Construct the configured production pipeline (KNNImputer preprocessing + XGBoost).
def build_final_pipeline(config: dict | None = None) -> Pipeline:
    cfg = load_config() if config is None else config
    prep_cfg = cfg["preprocessing"]
    prep = build_preprocessor(
        n_neighbors=prep_cfg["imputer_n_neighbors"],
        weights=prep_cfg["imputer_weights"],
    )
    return make_pipeline(prep, XGBClassifier(**cfg["model"]["params"]))


# Fit the final pipeline on the full training split and persist the model bundle to disk.
def train_and_save_final_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    config_path: str | Path = CONFIG_PATH,
    artifact_path: str | Path | None = None,
) -> dict:
    cfg = load_config(config_path)
    pipeline = build_final_pipeline(cfg).fit(X_train, y_train)
    out_path = (
        Path(artifact_path)
        if artifact_path is not None
        else PROJECT_ROOT / cfg["model"]["artifact_path"]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "pipeline": pipeline,
        "threshold": float(cfg["model"]["threshold"]),
        "model_name": cfg["model"]["name"],
    }
    joblib.dump(bundle, out_path)
    return bundle
