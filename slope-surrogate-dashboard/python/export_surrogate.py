import json
import numpy as np

FEATURES = ["GSI", "UCS", "mi", "y", "D", "ru", "H", "alpha"]


def export_sklearn_tree(tree_estimator, feature_names, include_leaf_samples=False, leaf_values_map=None):
    """Konversi DecisionTreeRegressor scikit-learn ke struktur JSON rekursif dashboard."""
    tree_ = tree_estimator.tree_

    def recurse(node_id):
        if tree_.children_left[node_id] == tree_.children_right[node_id]:
            if include_leaf_samples and leaf_values_map is not None:
                samples = leaf_values_map.get(node_id, [float(tree_.value[node_id][0, 0])])
                return {"samples": [round(float(v), 4) for v in samples]}
            return {"v": round(float(tree_.value[node_id][0, 0]), 5)}

        feat_name = feature_names[tree_.feature[node_id]]
        thresh = round(float(tree_.threshold[node_id]), 5)
        return {
            "f": feat_name,
            "t": thresh,
            "l": recurse(tree_.children_left[node_id]),
            "r": recurse(tree_.children_right[node_id]),
        }

    return recurse(0)


def build_model_bundle(
    mlp_scaler,
    mlp_model,
    xgb_models_dict,      # {"p10": xgb_p10, "p50": xgb_p50, "p90": xgb_p90}
    qrf_trees_with_leaves,# list of (tree_estimator, {leaf_id: [y_samples...]})
    cv_folds_records,     # list of {"model": "qrf"|"xgboost"|"mlp", "fold": 1..5, "r2": ..., "rmse": ..., "mae": ..., "picp": ...}
    shap_summary_dict,    # {"qrf": {feat: {"mean_abs": float, "points": [[shap_val, norm_feat_val], ...]}}, ...}
    output_path="model_bundle.json",
    model_name="Surrogate Hoek-Brown Terlatih"
):
    bundle = {
        "metadata": {
            "name": model_name,
            "threshold_fk": 1.30,
            "features": FEATURES,
        },
        "models": {
            "mlp": {
                "label": "MLP Quantile",
                "scaler": {
                    "mean": [round(float(x), 6) for x in mlp_scaler.mean_],
                    "std": [round(float(x), 6) for x in mlp_scaler.scale_],
                },
                "W1": np.round(mlp_model.coefs_[0].T, 6).tolist(),
                "b1": np.round(mlp_model.intercepts_[0], 6).tolist(),
                "W2": np.round(mlp_model.coefs_[1].T, 6).tolist(),
                "b2": np.round(mlp_model.intercepts_[1], 6).tolist(),
            },
            "xgboost": {
                "label": "XGBoost Quantile",
                "base_score": {"p10": 0.0, "p50": 0.0, "p90": 0.0},
                "trees": {
                    q: [
                        export_sklearn_tree(est, FEATURES, include_leaf_samples=False)
                        for est in xgb_models_dict[q]
                    ]
                    for q in ["p10", "p50", "p90"]
                },
            },
            "qrf": {
                "label": "Quantile Random Forest (QRF)",
                "trees": [
                    export_sklearn_tree(est, FEATURES, include_leaf_samples=True, leaf_values_map=leaf_map)
                    for est, leaf_map in qrf_trees_with_leaves
                ],
            },
        },
        "evaluation": {"folds": cv_folds_records},
        "shap": shap_summary_dict,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)
    print(f"Artefak model berhasil diekspor ke: {output_path}")
