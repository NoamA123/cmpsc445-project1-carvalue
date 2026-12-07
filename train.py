"""Train/compare Linear Regression, Decision Tree and KNN; rank features; plot depreciation effects."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import config
from eda import save
from features import load_dataset, make_preprocessor

MODELS = {
    "Linear Regression": (LinearRegression(), {}),
    "Decision Tree": (DecisionTreeRegressor(random_state=config.RANDOM_STATE),
                      {"model__max_depth": [4, 6, 8, 12, None], "model__min_samples_leaf": [1, 5, 10, 20]}),
    "KNN": (KNeighborsRegressor(),
            {"model__n_neighbors": [3, 5, 10, 20, 40], "model__weights": ["uniform", "distance"]}),
}


def main():
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    X, y, _ = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_STATE)
    cv = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    fitted, rows, preds = {}, [], {}
    for name, (estimator, grid) in MODELS.items():
        search = GridSearchCV(Pipeline([("prep", make_preprocessor()), ("model", estimator)]),
                              grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        preds[name] = search.predict(X_test)
        rows.append({
            "model": name, "best_params": search.best_params_, "cv_rmse": -search.best_score_,
            "test_mae": mean_absolute_error(y_test, preds[name]),
            "test_rmse": root_mean_squared_error(y_test, preds[name]),
            "test_r2": r2_score(y_test, preds[name]),
        })
        print(rows[-1])
    metrics = pd.DataFrame(rows).set_index("model")
    metrics.to_csv(config.OUTPUT_DIR / "metrics.csv")
    print(metrics.round(4).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["test_mae", "test_rmse", "test_r2"]):
        metrics[col].plot.bar(ax=ax, rot=0, color=["C0", "C1", "C2"])
        ax.set_title(col.replace("test_", "Test ").upper())
    save(fig, "model_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for ax, (name, p) in zip(axes, preds.items()):
        ax.scatter(y_test, p, s=6, alpha=0.5)
        ax.plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=1)
        ax.set(title=name, xlabel="Actual retention", ylabel="Predicted retention")
    save(fig, "predicted_vs_actual.png")

    # Permutation importance on raw input columns: comparable across all three models.
    importance = pd.DataFrame({
        name: permutation_importance(model, X_test, y_test, n_repeats=10, random_state=config.RANDOM_STATE,
                                     scoring="neg_root_mean_squared_error").importances_mean
        for name, model in fitted.items()
    }, index=X.columns).sort_values("Decision Tree")
    importance.to_csv(config.OUTPUT_DIR / "permutation_importance.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    importance.plot.barh(ax=ax)
    ax.set(xlabel="Increase in test RMSE when shuffled", title="Permutation feature importance")
    save(fig, "feature_importance.png")

    lr = fitted["Linear Regression"]
    coefs = pd.Series(lr["model"].coef_, index=lr["prep"].get_feature_names_out())
    top = coefs.reindex(coefs.abs().sort_values().index[-20:])
    tree = fitted["Decision Tree"]
    tree_imp = pd.Series(tree["model"].feature_importances_, index=tree["prep"].get_feature_names_out())
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    top.plot.barh(ax=axes[0], color=np.where(top > 0, "C2", "C3"))
    axes[0].set(title="Linear regression coefficients (standardized inputs)", xlabel="Change in retention")
    tree_imp.sort_values().iloc[-20:].plot.barh(ax=axes[1])
    axes[1].set(title="Decision tree impurity importance", xlabel="Importance")
    save(fig, "model_specific_importance.png")

    best = metrics["test_r2"].idxmax()
    fig, ax = plt.subplots(figsize=(10, 4))
    PartialDependenceDisplay.from_estimator(fitted[best], X_train, ["age", "mileage"], ax=ax)
    fig.suptitle(f"Partial dependence of retention on age and mileage ({best})")
    save(fig, "partial_dependence.png")
    print(f"\nOutputs saved to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
