"""Shared Playwright helpers: browser session, bot-check handling, page extraction, resumable run loop."""
import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone

import pandas as pd
from playwright.sync_api import sync_playwright

import config

BLOCK_TITLES = ("just a moment", "access to this page has been denied", "attention required", "are you a robot")


class Blocked(Exception):
    pass


def pause(lo=None, hi=None):
    lo, hi = (lo, hi) if lo is not None else config.DELAY_SECONDS
    time.sleep(random.uniform(lo, hi))


def is_blocked(page):
    try:
        return any(t in page.title().lower() for t in BLOCK_TITLES)
    except Exception:
        return False


def goto(page, url, wait_ms=2000, solve_timeout_s=300):
    """Navigate; if a bot check appears, wait for the user to clear it in the visible browser window."""
    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(wait_ms)
    if not is_blocked(page):
        return
    print(f"\n[!] Bot check on {url}\n    Solve it in the browser window (waiting up to {solve_timeout_s}s)...")
    deadline = time.time() + solve_timeout_s
    while is_blocked(page) and time.time() < deadline:
        page.wait_for_timeout(2000)
    if is_blocked(page):
        raise Blocked("Still blocked. Wait a while (or switch networks) and rerun; progress is saved.")
    page.wait_for_timeout(wait_ms)


def links_matching(page, pattern):
    hrefs = page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
    seen = {}
    for h in hrefs:
        h = h.split("?")[0].split("#")[0]
        if re.search(pattern, h):
            seen.setdefault(h, None)
    return list(seen)


def first_text(page, selectors):
    for sel in selectors:
        loc = page.locator(sel).first
        if loc.count():
            text = loc.inner_text().strip()
            if text:
                return text
    return None


def next_data_cache(page):
    """Apollo cache embedded in a Next.js page's __NEXT_DATA__ (dict of 'Typename:id' -> object)."""
    loc = page.locator("script#__NEXT_DATA__")
    if not loc.count():
        return {}

    def find(o):
        if isinstance(o, dict):
            if "ROOT_QUERY" in o:
                return o
            for v in o.values():
                if (r := find(v)) is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                if (r := find(v)) is not None:
                    return r
        return None

    return find(json.loads(loc.text_content())) or {}


def resolve_refs(cache, obj, depth=3):
    if isinstance(obj, dict):
        if "__ref" in obj:
            return resolve_refs(cache, cache.get(obj["__ref"], {}), depth - 1) if depth > 0 else None
        return {k: resolve_refs(cache, v, depth) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_refs(cache, v, depth) for v in obj]
    return obj


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def run(site, search_url, link_pattern, parse_listing):
    """Resumable scrape: page through search results per target model, visit each listing, append to JSONL."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-model", type=int, default=config.LISTINGS_PER_MODEL)
    ap.add_argument("--max-pages", type=int, default=20)
    ap.add_argument("--only", help="Scrape a single model, e.g. --only CR-V")
    args = ap.parse_args()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RAW_DIR / f"{site}.jsonl"
    records = [json.loads(line) for line in out_path.open(encoding="utf-8")] if out_path.exists() else []
    done = {r["url"] for r in records}
    counts = Counter((r["search_make"], r["search_model"]) for r in records)

    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            str(config.BROWSER_PROFILE_DIR / site), args=["--disable-blink-features=AutomationControlled"],
            ignore_default_args=["--enable-automation"], headless=False, 
            channel=config.BROWSER_CHANNEL, viewport={"width": 1366, "height": 900}
        )
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        with out_path.open("a", encoding="utf-8") as out:
            for target in config.TARGETS:
                make, model = target[:2]
                if args.only and model.lower() != args.only.lower():
                    continue
                for page_num in range(1, args.max_pages + 1):
                    if counts[(make, model)] >= args.per_model:
                        break
                    goto(page, search_url(target, page_num))
                    links = links_matching(page, link_pattern)
                    print(f"{site} {make} {model} p{page_num}: {len(links)} links, have {counts[(make, model)]}")
                    if not links:
                        break
                    for url in links:
                        if url in done or counts[(make, model)] >= args.per_model:
                            continue
                        pause()
                        try:
                            goto(page, url)
                            rec = parse_listing(page, url)
                        except Blocked:
                            raise
                        except Exception as e:
                            print(f"  skip {url}: {e}")
                            continue
                        rec.update(source=site, url=url, search_make=make, search_model=model,
                                   scraped_at=datetime.now(timezone.utc).isoformat())
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                        done.add(url)
                        counts[(make, model)] += 1
                    pause()
        ctx.close()

    df = pd.read_json(out_path, lines=True)
    df.to_csv(config.RAW_DIR / f"{site}.csv", index=False)
    print(f"{site}: {len(df)} listings saved to {out_path.name} / {site}.csv")
    print(df.groupby(["search_make", "search_model"]).size().to_string())
