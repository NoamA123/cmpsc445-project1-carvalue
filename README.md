# Used-Car Value Retention

Predicts the **value retention ratio** (listing price / original MSRP) of used vehicles scraped from
Cars.com and TrueCar, and ranks the factors that drive depreciation.

- **Makes/models (3 x 3):** Toyota Camry, Corolla, RAV4; Honda Civic, Accord, CR-V; Ford F-150, Escape, Explorer
- **Model years:** 2015-2024
- **Models:** Linear Regression, Decision Tree, K-Nearest Neighbors

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Scrape Cars.com | `python -m scrapers.carscom` | `data/raw/carscom.jsonl`, `.csv` |
| 2. Scrape TrueCar | `python -m scrapers.truecar` | `data/raw/truecar.jsonl`, `.csv` |
| 3. Fill MSRP table | edit `data/msrp.csv` | base MSRP per make/model/year |
| 4. Integrate + clean | `python preprocess.py` | `data/processed/cars_clean.csv` |
| 5. Explore | `python eda.py` | `outputs/*.csv`, `outputs/figures/` |
| 6. Train + analyze | `python train.py` | `outputs/metrics.csv`, `outputs/figures/` |

### Scraping notes

- Scrapers drive a visible Chromium window through Playwright with a persistent profile per site
  (`.browser_profile/<site>/`), so cookies from a solved bot check carry over between runs and both
  scrapers can run at the same time in separate terminals.
- If a Cloudflare / "press and hold" check appears, solve it in the window; the scraper waits up to 5 minutes.
- Runs are resumable: already-scraped URLs are skipped. Useful flags: `--per-model 60` (default), `--only CR-V`, `--max-pages 20`.
- **Do a small test first** (`python -m scrapers.carscom --per-model 3 --only Camry`), then run
  `python preprocess.py --inspect` to see which raw columns were captured. If a site changed its markup,
  update the CSS selectors in `scrapers/<site>.py` and/or the column `CANDIDATES` in `preprocess.py`.

### MSRP

`data/msrp.csv` holds one row per make/model/year. Use the **base-trim MSRP excluding destination**
for consistency, and record where each number came from in the `source` column (manufacturer press
release, Edmunds, KBB, etc.).

## Layout

```
config.py          targets, year range, paths, scraping settings
scrapers/          common.py (browser, bot-check wait, generic extraction, run loop) + one file per site
preprocess.py      unify schemas, normalize formats/units, dedupe by VIN, merge MSRP, compute target
features.py        engineered features + shared sklearn preprocessing (scaling, one-hot, target encoding)
eda.py             attribute statistics and data-characteristic plots
train.py           CV-tuned models, test metrics, feature ranking, partial dependence
report/REPORT.md   final report
```
