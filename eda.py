"""Attribute statistics and data-characteristic plots for the integrated dataset."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from features import load_dataset


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / name, dpi=150)
    plt.close(fig)


def main():
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _, _, df = load_dataset()

    df.describe().T.round(2).to_csv(config.OUTPUT_DIR / "numeric_summary.csv")
    df.isna().mean().round(3).rename("missing_rate").to_csv(config.OUTPUT_DIR / "missing_rates.csv")
    print(df.describe().T.round(2).to_string())
    for col in ["source", "make", "drivetrain", "fuel_type", "transmission", "exterior_color"]:
        print(f"\n{df[col].value_counts(dropna=False).to_string()}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, label in zip(axes, ["price", "mileage", "retention"], ["Price ($)", "Mileage", "Price / MSRP"]):
        for source, g in df.groupby("source"):
            ax.hist(g[col], bins=40, alpha=0.6, label=source)
        ax.set(xlabel=label, ylabel="Listings", title=f"{label} distribution")
        ax.legend()
    save(fig, "distributions.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    df.groupby(["make", "model", "source"]).size().unstack("source").plot.bar(ax=ax)
    ax.set(ylabel="Listings", title="Listings per make/model by source")
    save(fig, "make_model_counts.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby(["age", "make"])["retention"].median().unstack("make").plot(ax=ax, marker="o")
    ax.set(xlabel="Vehicle age (years)", ylabel="Median price / MSRP", title="Depreciation curve by make")
    save(fig, "retention_vs_age.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for make, g in df.groupby("make"):
        ax.scatter(g["mileage"], g["retention"], s=6, alpha=0.4, label=make)
    ax.set(xlabel="Mileage", ylabel="Price / MSRP", title="Retention vs mileage")
    ax.legend()
    save(fig, "retention_vs_mileage.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df.select_dtypes("number").drop(columns=["price"]).corr()
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(im)
    ax.set_title("Correlation of numeric attributes")
    save(fig, "correlations.png")
    print(f"\nFigures saved to {config.FIGURE_DIR}")


if __name__ == "__main__":
    main()
