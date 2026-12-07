# Predicting Used-Car Value Retention

**Author:** _name_ · **Course:** CMPSC 445 · **Repository:** _link_

---

## 1. Project Description (5%)

- Problem: predict value retention ratio = current listing price / original MSRP.
- Why it matters (buyers, sellers, lenders/insurers; depreciation is the largest ownership cost).
- Scope: 3 makes x 3 models, model years 2015-2024, two listing sites.
- Pipeline overview (one sentence per stage: scrape → integrate → engineer → model → analyze).

## 2. Data Collection (5%)

### 2.1 Sources
- **Cars.com** and **TrueCar**: why these two (national inventory, structured spec sections, VIN shown on every listing).
- **MSRP source:** _where the numbers came from_; convention used (base trim, excluding destination).

### 2.2 Method
- Playwright driving a visible Chromium browser with a persistent profile; why (sites block plain HTTP clients).
- Two-phase crawl: paginate search results per model → visit each listing page.
- Extraction: CSS selectors + `<dt>/<dd>` spec lists + JSON-LD / embedded Next.js data.
- Rate limiting, resumability, handling bot checks.

### 2.3 Collected data

| Source | Listings scraped | Raw attributes |
|---|---|---|
| Cars.com | | |
| TrueCar | | |

- Listings per make/model per source (table or reference `make_model_counts.png`).
- The 10+ original attributes kept: _list them_.

### 2.4 Discussion
- What was hard (bot detection, markup differences, missing fields, lazy-loaded content).

## 3. Preprocessing and Integration (5%)

- Schema unification: how differently named fields were mapped onto one schema (`CANDIDATES` in `preprocess.py`).
- Format/unit normalization: price and mileage strings → numbers; MPG range → single value;
  drivetrain, fuel, transmission, and color vocabularies collapsed to standard categories;
  accident/owner history text (Cars.com) vs. counts (TrueCar) → binary flags.
- Filtering: year range, implausible price/mileage, retention outside [0.05, 1.5].
- Duplicate removal: within source by URL, across sources by VIN. _N_ cars appeared on both sites.
- MSRP merge on (make, model, year); rows without a match.

| Stage | Rows |
|---|---|
| Raw (Cars.com + TrueCar) | |
| After filtering | |
| After de-duplication | |
| After MSRP merge (final) | |

### 3.1 Attribute statistics
- Summary of `outputs/numeric_summary.csv` and `outputs/missing_rates.csv`.
- Notable observations (skew, missingness by source, category imbalance).

## 4. Feature Engineering (5%)

| Feature | Definition | Rationale |
|---|---|---|
| `age` | scrape year − model year | primary depreciation driver |
| `miles_per_year` | mileage / max(age, 1) | usage intensity, separates age from mileage |
| `desc_one_owner` | regex on description | from listing text |
| `desc_clean_history` | "clean carfax", "no accidents", ... | from listing text |
| `desc_certified` | "certified", "CPO" | from listing text |
| `desc_warranty`, `desc_new_tires` | regex | from listing text |
| `model_trim` | model + trim | trim is only meaningful within a model |

### 4.1 Encoding high-cardinality features
- `model_trim` and `seller` have many levels → **target encoding** (cross-fitted inside the pipeline to avoid leakage), then scaled.
- Why not one-hot (dimensionality, sparse rare levels, hurts KNN distances); low-cardinality categoricals are one-hot encoded with rare levels grouped.
- Numeric features standardized (required for KNN; makes linear coefficients comparable).

## 5. Model Development (5%)

- Models: Linear Regression (baseline, interpretable), Decision Tree (non-linear, interactions), KNN (instance-based).
- 80/20 train/test split; 5-fold CV on the training set for hyperparameter tuning (grids in `train.py`).
- All preprocessing inside a `Pipeline`, so it is fit only on training folds.
- Selected hyperparameters: _from `outputs/metrics.csv`_.

## 6. Evaluation Results (5%)

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Linear Regression | | | | |
| Decision Tree | | | | |
| KNN | | | | |

![Model comparison](../outputs/figures/model_comparison.png)
![Predicted vs actual](../outputs/figures/predicted_vs_actual.png)

- Which model wins and why; error in dollar terms (e.g., MAE x typical MSRP).
- Where models fail (very old/high-mileage cars, rare trims, trucks).

## 7. Depreciation Analysis (5%)

![Permutation importance](../outputs/figures/feature_importance.png)
![Coefficients and tree importance](../outputs/figures/model_specific_importance.png)
![Partial dependence](../outputs/figures/partial_dependence.png)
![Depreciation by make](../outputs/figures/retention_vs_age.png)

- Effect of **age**: retention lost per year (linear coefficient / slope of the depreciation curve); is it linear or front-loaded?
- Effect of **mileage**: per 10k miles, after controlling for age.
- Other factors: make/model (e.g., trucks vs. sedans), accident history, one owner, trim, drivetrain.
- Agreement/disagreement between the three ranking methods.

## 8. Visualizations (5%)

![Distributions](../outputs/figures/distributions.png)
![Listings per make/model](../outputs/figures/make_model_counts.png)
![Retention vs mileage](../outputs/figures/retention_vs_mileage.png)
![Correlations](../outputs/figures/correlations.png)

- One or two sentences per figure: what it shows, what to take away.

## 9. Conclusion (6%)

### 9.1 Summary of findings
- Most important factors affecting vehicle value.
- Major drivers of depreciation.

### 9.2 What I learned

### 9.3 Challenges
- Data collection (anti-bot measures, site changes).
- Integration (inconsistent fields/units, cross-site duplicates, MSRP matching).

### 9.4 Limitations
- Listing (asking) price ≠ transaction price; dealer-heavy sample.
- Base-trim MSRP understates the original price of higher trims.
- Single snapshot in time, limited geography, 3 makes only.
- Model limitations (linear assumptions, tree variance, KNN in high dimensions).

## 10. AI Usage Statement (4%)

- **Tools used:** _e.g., Cursor (Claude) for project skeleton/code scaffolding; ..._
- **AI-assisted portions:** _which files/sections and how they were reviewed/changed_.
- **Completed independently:** _data collection runs, MSRP research, selector fixes, analysis, interpretation, report writing, ..._
