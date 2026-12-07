"""Integrate raw listings from all sources into one clean dataset with MSRP and the retention target.

    python preprocess.py --inspect   # list raw columns + fill rates (use to tune CANDIDATES)
    python preprocess.py             # write data/processed/cars_clean.csv
"""
import argparse
import re

import numpy as np
import pandas as pd

import config

SOURCES = ["carscom", "truecar"]

# Unified attribute -> raw columns that may hold it, in priority order (row-wise coalesce).
CANDIDATES = {
    "vin": ["vin"],
    "title": ["title"],
    "year_raw": ["year"],
    "trim": ["trim"],
    "price": ["price"],
    "mileage": ["mileage"],
    "exterior_color": ["exterior_color", "basics_exterior_color"],
    "interior_color": ["interior_color", "basics_interior_color"],
    "drivetrain": ["drivetrain", "basics_drivetrain"],
    "fuel_type": ["fuel_type", "basics_fuel_type"],
    "transmission": ["transmission", "basics_transmission"],
    "engine": ["engine", "basics_engine"],
    "mpg": ["mpg", "basics_mpg"],
    "body_style": ["bodystyle"],
    "accident_count": ["accident_count"],
    "no_accidents_raw": ["no_accidents"],
    "owner_count": ["owner_count"],
    "single_owner_raw": ["single_owner"],
    "certified_raw": ["cpo_indicator"],
    "clean_title_raw": ["clean_title"],
    "personal_use_raw": ["personal_use_only"],
    "seller": ["dealer_name"],
    "seller_state": ["dealer_state"],
    "seller_address": ["dealer_address"],
    "description": ["description"],
}
BASE_COLORS = ["black", "white", "silver", "gray", "blue", "red", "green", "brown", "beige", "gold", "orange", "yellow"]


def load_raw(source):
    path = config.RAW_DIR / f"{source}.jsonl"
    return pd.read_json(path, lines=True, dtype=False) if path.exists() else pd.DataFrame()


def unify(raw):
    """Map one source's raw columns onto the unified schema."""
    df = pd.DataFrame(index=raw.index)
    for col, cands in CANDIDATES.items():
        present = [c for c in cands if c in raw.columns]
        df[col] = raw[present].astype("object").bfill(axis=1).iloc[:, 0] if present else np.nan
    for col in ["source", "url", "scraped_at"]:
        df[col] = raw[col]
    df["make"], df["model"] = raw["search_make"], raw["search_model"]
    return df


def to_number(s):
    """'$23,995' -> 23995.0; '28-34 MPG' -> 31.0 (mean of the numbers found)."""
    def parse(v):
        if pd.isna(v):
            return np.nan
        nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", str(v))]
        return np.mean(nums) if nums else np.nan
    return s.map(parse)


def keyword_map(s, mapping, default="Other"):
    """First mapping key found (case-insensitive) in the text -> its label."""
    def f(v):
        if pd.isna(v):
            return np.nan
        v = str(v).lower()
        return next((label for key, label in mapping.items() if key in v), default)
    return s.map(f)


def clean(df):
    df = df.copy()
    df["year"] = to_number(df["year_raw"])
    df["price"] = to_number(df["price"])
    df["mileage"] = to_number(df["mileage"])
    df["mpg"] = to_number(df["mpg"])
    address_state = df["seller_address"].str.extract(r",\s*([A-Z]{2})\s+\d{5}", expand=False)
    df["seller_state"] = df["seller_state"].fillna(address_state)

    df["drivetrain"] = keyword_map(df["drivetrain"], {"all": "AWD", "awd": "AWD", "4": "4WD", "four": "4WD",
                                                      "front": "FWD", "fwd": "FWD", "rear": "RWD", "rwd": "RWD"})
    df["fuel_type"] = keyword_map(df["fuel_type"], {"plug": "Plug-in Hybrid", "hybrid": "Hybrid", "electric": "Electric",
                                                    "diesel": "Diesel", "gas": "Gasoline", "flex": "Flex Fuel"})
    df["transmission"] = keyword_map(df["transmission"], {"cvt": "CVT", "variable": "CVT", "manual": "Manual",
                                                          "auto": "Automatic"}, default="Automatic")
    color_map = {c: c.title() for c in BASE_COLORS} | {"grey": "Gray", "tan": "Beige"}
    df["exterior_color"] = keyword_map(df["exterior_color"], color_map)
    df["interior_color"] = keyword_map(df["interior_color"], color_map)

    # History: TrueCar gives counts, Cars.com gives booleans (no_accidents, single_owner).
    accidents, owners = to_number(df["accident_count"]), to_number(df["owner_count"])
    df["has_accident"] = accidents.gt(0).astype(float).where(accidents.notna()).fillna(1 - bool_flag(df["no_accidents_raw"]))
    df["one_owner"] = owners.eq(1).astype(float).where(owners.notna()).fillna(bool_flag(df["single_owner_raw"]))
    df["certified"] = bool_flag(df["certified_raw"])
    df["clean_title"] = bool_flag(df["clean_title_raw"])
    df["personal_use"] = bool_flag(df["personal_use_raw"])
    return df.drop(columns=["year_raw", "seller_address", "accident_count", "no_accidents_raw", "owner_count",
                            "single_owner_raw", "certified_raw", "clean_title_raw", "personal_use_raw"])


def bool_flag(s):
    """True/'true' -> 1.0, False/'false' -> 0.0, missing -> NaN."""
    return s.map(lambda v: np.nan if pd.isna(v) else float(str(v).lower() in ("true", "1", "yes")))


def merge_msrp(df):
    msrp = pd.read_csv(config.MSRP_CSV).dropna(subset=["msrp"])
    if msrp.empty:
        raise SystemExit(f"{config.MSRP_CSV} has no MSRP values yet; fill it in first.")
    out = df.merge(msrp[["make", "model", "year", "msrp"]], on=["make", "model", "year"], how="left")
    missing = out["msrp"].isna()
    if missing.any():
        print(f"  {missing.sum()} rows have no MSRP match (make/model/year):")
        print(out.loc[missing].groupby(["make", "model", "year"]).size().to_string())
    return out[~missing]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    raws = {s: load_raw(s) for s in SOURCES}
    if args.inspect:
        for s, raw in raws.items():
            print(f"\n=== {s}: {len(raw)} rows ===")
            print(raw.notna().mean().sort_values(ascending=False).round(2).to_string())
        return

    frames = []
    for s, raw in raws.items():
        u = unify(raw).drop_duplicates(subset="url")
        print(f"{s}: {len(u)} parsed listings")
        frames.append(u)
    df = clean(pd.concat(frames, ignore_index=True))

    n0 = len(df)
    df = df[df["year"].between(config.YEAR_MIN, config.YEAR_MAX)
            & df["price"].between(1_000, 200_000)
            & df["mileage"].between(0, 400_000)]
    print(f"Dropped {n0 - len(df)} rows with missing/implausible year, price or mileage")

    # Same physical car can be listed on both sites: VIN is the cross-source key.
    df["vin"] = df["vin"].astype("string").str.upper().str.strip()
    dup = df["vin"].notna() & df.duplicated(subset="vin", keep="first")
    on_both = df.groupby("vin")["source"].nunique().gt(1).sum()
    print(f"Dropped {dup.sum()} duplicate VINs ({on_both} VINs were listed on both sites)")
    df = df[~dup]

    df = merge_msrp(df)
    df["retention"] = df["price"] / df["msrp"]
    df = df[df["retention"].between(0.05, 1.5)]

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_CSV, index=False)
    print(f"\nSaved {len(df)} rows -> {config.CLEAN_CSV}")
    print(df.groupby(["source"]).size().to_string())
    print(df.groupby(["make", "model"]).size().to_string())


if __name__ == "__main__":
    main()
