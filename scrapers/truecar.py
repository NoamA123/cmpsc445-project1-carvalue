"""TrueCar scraper. Run from the project root: python -m scrapers.truecar [--per-model N] [--only MODEL]"""
import json
import re

import config
from scrapers.common import first_text, next_data_cache, resolve_refs, run

SITE = "truecar"
LINK_PATTERN = r"truecar\.com/used-cars-for-sale/listing/[A-HJ-NPR-Z0-9]{17}/"


def search_url(target, page_num):
    slug = target[3]
    return (f"https://www.truecar.com/used-cars-for-sale/listings/{slug}/"
            f"year-{config.YEAR_MIN}-{config.YEAR_MAX}/?page={page_num}")


def dig(obj, path):
    for key in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def parse_listing(page, url):
    vin = re.search(r"/listing/([A-HJ-NPR-Z0-9]{17})/", url).group(1)
    cache = next_data_cache(page)
    listing = next((resolve_refs(cache, obj) for key, obj in cache.items()
                    if key.startswith("Listing:") and vin in json.dumps(obj)), None)
    if listing is None:
        raise ValueError("listing data not found in __NEXT_DATA__")

    v, history = listing.get("vehicle") or {}, dig(listing, "vehicleDetails.vehicleHistory") or {}
    title_problem = any(dig(history, f"titleInfo.{k}") for k in ("isSalvage", "isLemon", "isTheftRecovered"))
    city, highway = dig(v, "mpg.city"), dig(v, "mpg.highway")
    return {
        "vin": vin,
        "title": first_text(page, ["h1"]),
        "year": v.get("year"),
        "trim": dig(v, "style.trim.name"),
        # Advertised price includes dealer fees, matching the Cars.com headline price.
        "price": dig(listing, "pricing.listPrice"),
        "mileage": v.get("mileage"),
        "exterior_color": dig(v, "exteriorColor.name"),
        "interior_color": dig(v, "interiorColor.name"),
        "drivetrain": dig(v, "style.driveType.acronym"),
        "fuel_type": v.get("fuelType"),
        "transmission": v.get("transmission"),
        "engine": v.get("engine"),
        "mpg": f"{city}-{highway}" if city and highway else None,
        "bodystyle": v.get("bodyStyle"),
        "accident_count": history.get("accidentCount"),
        "owner_count": history.get("ownerCount"),
        "personal_use_only": None if not history else not (history.get("isFleetCar") or history.get("isRentalCar")),
        "clean_title": None if not history else not title_problem,
        "dealer_name": dig(listing, "dealership.name"),
        "dealer_type": dig(listing, "dealership.type"),
        "dealer_state": dig(listing, "dealership.location.geolocation.state"),
        "listed_at": listing.get("listedAt"),
        "key_features": "; ".join(f["name"] for f in dig(listing, "vehicleDetails.overview.keyFeatures") or []),
        "description": v.get("sellerNotes"),
    }


if __name__ == "__main__":
    run(SITE, search_url, LINK_PATTERN, parse_listing)
