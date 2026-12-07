"""Cars.com scraper. Run from the project root: python -m scrapers.carscom [--per-model N] [--only MODEL]"""
import json
from urllib.parse import urlencode

import config
from scrapers.common import first_text, run, slug

SITE = "carscom"
LINK_PATTERN = r"cars\.com/vehicledetail/[^/]+/$"

# Fields kept from the page's embedded analytics JSON (script#initial-activity-data).
ACTIVITY_KEYS = [
    "listing_id", "vin", "make", "model", "year", "trim", "price", "mileage", "stock_type",
    "exterior_color", "interior_color", "drivetrain", "fuel_type", "bodystyle",
    "cpo_indicator", "no_accidents", "clean_title", "single_owner", "personal_use_only",
    "dealer_name", "seller_type",
]
# "Features & specs" entries read like "<value> <suffix>", e.g. "28-39 mpg", "Automatic transmission".
BASICS_SUFFIXES = ["exterior color", "interior color", "fuel type", "engine", "mpg", "drivetrain", "transmission"]


def search_url(target, page_num):
    make, _, slug_, _ = target
    params = {
        "stock_type": "used", "makes[]": make.lower(), "models[]": slug_,
        "year_min": config.YEAR_MIN, "year_max": config.YEAR_MAX,
        "maximum_distance": "all", "zip": config.ZIP_CODE,
        "page_size": 100, "page": page_num,
    }
    return "https://www.cars.com/shopping/results/?" + urlencode(params)


def parse_listing(page, url):
    activity = json.loads(page.locator("script#initial-activity-data").text_content())
    rec = {k: activity.get(k) for k in ACTIVITY_KEYS}
    rec["title"] = first_text(page, ["h1#vehicle-title", "h1"])
    rec["dealer_address"] = first_text(page, [".dealers-info-stack .map-link a"])
    rec["description"] = first_text(page, ["#sellers-notes cars-line-clamp", "#sellers-notes"])
    for text in page.locator("li[data-qa='basics-entry']").all_inner_texts():
        text = " ".join(text.split())
        suffix = next((s for s in BASICS_SUFFIXES if text.lower().endswith(s)), None)
        if suffix:
            rec["basics_" + slug(suffix)] = text[: -len(suffix)].strip()
    return rec


if __name__ == "__main__":
    run(SITE, search_url, LINK_PATTERN, parse_listing)
