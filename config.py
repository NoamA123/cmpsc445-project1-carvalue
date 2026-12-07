from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MSRP_CSV = ROOT / "data" / "msrp.csv"
CLEAN_CSV = PROCESSED_DIR / "cars_clean.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
BROWSER_PROFILE_DIR = ROOT / ".browser_profile"  # one subfolder per site so scrapers can run concurrently

YEAR_MIN, YEAR_MAX = 2015, 2024
ZIP_CODE = "16802"
RANDOM_STATE = 42

# Each source must contribute >= 500 listings and >= 1,000 must survive cleaning/dedup overall:
# 9 models x 60 = 540 per site. If short after preprocessing, rerun with a higher --per-model to top up.
LISTINGS_PER_MODEL = 60

# None = Playwright's bundled Chromium; "chrome" = installed Google Chrome.
BROWSER_CHANNEL = "chrome"
DELAY_SECONDS = (3.0, 7.0)

# (make, model, cars.com slug, truecar slug)
TARGETS = [
    ("Toyota", "Camry", "toyota-camry", "toyota/camry"),
    ("Toyota", "Corolla", "toyota-corolla", "toyota/corolla"),
    ("Toyota", "RAV4", "toyota-rav4", "toyota/rav4"),
    ("Honda", "Civic", "honda-civic", "honda/civic"),
    ("Honda", "Accord", "honda-accord", "honda/accord"),
    ("Honda", "CR-V", "honda-cr_v", "honda/cr-v"),
    ("Ford", "F-150", "ford-f_150", "ford/f-150"),
    ("Ford", "Escape", "ford-escape", "ford/escape"),
    ("Ford", "Explorer", "ford-explorer", "ford/explorer"),
]
