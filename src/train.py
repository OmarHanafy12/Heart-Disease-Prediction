import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

from src.evaluate import evaluate_predictions, metrics_to_dataframe
from src.features import build_preprocessor


# Run out-of-fold cross-validation for an estimator and return evaluation metrics.
def run_cv_experiment(
    estimator,
    X,
    y,
    cv,
    *,
    model_name: str = "Model",
    preprocessor="scaled",
    use_cholesterol: bool = True,
    **eval_kwargs,
) -> dict:
    prep = (
        build_preprocessor(preprocessor, use_cholesterol=use_cholesterol)
        if isinstance(preprocessor, str)
        else preprocessor
    )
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
