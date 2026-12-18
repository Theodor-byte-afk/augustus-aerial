"""Augustus Aerial - Open-Licensed (Wikimedia Commons) Reference Fetcher.

Fetches ~20 high-resolution, openly licensed (CC0 / CC-BY / CC-BY-SA / Public Domain)
elevated/aerial reference photographs of German Christmas markets, music festivals,
dense crowds, stadium concourses, and city plazas from Wikimedia Commons.
Saves full attribution & license metadata to sources.json for research compliance.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent
REFS_DIR = BASE_DIR / "inputs" / "mavic_refs"

USER_AGENT = "AugustusAerialResearchDataFactory/1.0 (https://augustusaerial.de; contact: dietzeltheodor@gmail.com)"
WIKI_API = "https://commons.wikimedia.org/w/api.php"

SEARCH_BUCKETS: list[tuple[str, str, int]] = [
    ("christmas_market", "Weihnachtsmarkt von oben OR Weihnachtsmarkt aerial OR Striezelmarkt oben", 6),
    ("festival", "festival crowd aerial OR music festival crowd above OR concert crowd elevated", 6),
    ("stadium", "football stadium crowd entrance OR Stadion Zuschauer Vorplatz OR stadium crowd aerial", 4),
    ("plaza", "city square crowd aerial OR Marktplatz Menschenmenge OR pedestrian zone aerial Germany", 4),
]

ALLOWED_LICENSES = ("cc0", "cc-by", "cc by", "public domain", "pd-")


def is_open_license(extmeta: dict[str, Any]) -> tuple[bool, str]:
    short = str(extmeta.get("LicenseShortName", {}).get("value", "")).strip()
    low = short.lower()
    ok = any(tok in low for tok in ALLOWED_LICENSES)
    return ok, short or "unknown"


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def search_wikimedia(query: str, limit: int = 25) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1280,
    }
    r = requests.get(WIKI_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=25)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    return list(pages.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ~20 CC-licensed Wikimedia aerial references.")
    parser.add_argument("--out", type=Path, default=REFS_DIR)
    parser.add_argument("--target", type=int, default=20)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sources_path = args.out / "sources.json"
    records: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    # Keep track of user-provided refs already in folder
    for p in sorted(args.out.glob("user_ref_*.jpg")):
        records.append(
            {
                "file": p.name,
                "category": "christmas_market" if "01" in p.name or "02" in p.name else "festival",
                "source": "user_uploaded",
                "license": "user_provided",
            }
        )

    downloaded = 0
    for category, query, want in SEARCH_BUCKETS:
        if downloaded >= args.target:
            break
        print(f"[Wiki] Searching category '{category}' ({want} wanted)...")
        try:
            pages = search_wikimedia(query, limit=30)
        except Exception as exc:
            print(f"  [WARN] Search failed for {category}: {exc}")
            continue

        got_cat = 0
        for page in pages:
            if got_cat >= want or downloaded >= args.target:
                break
            title = str(page.get("title", ""))
            if not title or title in seen_titles:
                continue
            ii_list = page.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = str(ii.get("mime", ""))
            if mime not in ("image/jpeg", "image/png"):
                continue
            w = int(ii.get("width", 0))
            h = int(ii.get("height", 0))
            # Prefer landscape or square high-res photos (>= 800px wide)
            if w < 800 or h < 500 or (w / max(1, h)) < 0.9:
                continue
            ext = ii.get("extmetadata") or {}
            ok_lic, lic_name = is_open_license(ext)
            if not ok_lic:
                continue

            img_url = ii.get("thumburl") or ii.get("url")
            if not img_url:
                continue

            try:
                resp = requests.get(img_url, headers={"User-Agent": USER_AGENT}, timeout=25)
                if resp.status_code != 200 or len(resp.content) < 25_000:
                    continue
                arr = np.frombuffer(resp.content, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[1] < 640 or bgr.shape[0] < 400:
                    continue
            except Exception:
                continue

            seen_titles.add(title)
            got_cat += 1
            downloaded += 1
            fname = f"wiki_{category}_{got_cat:02d}.jpg"
            out_path = args.out / fname
            cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            records.append(
                {
                    "file": fname,
                    "category": category,
                    "source": "wikimedia_commons",
                    "title": title,
                    "url": ii.get("descriptionurl") or img_url,
                    "license": lic_name,
                    "artist": strip_html(str(ext.get("Artist", {}).get("value", "")))[:120],
                    "width": int(bgr.shape[1]),
                    "height": int(bgr.shape[0]),
                }
            )
            print(f"  [{downloaded:02d}/{args.target}] {fname} ({bgr.shape[1]}x{bgr.shape[0]}, {lic_name})")
            time.sleep(0.25)

    sources_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {downloaded} Wikimedia references + user refs -> {sources_path} (total {len(records)})")


if __name__ == "__main__":
    main()
