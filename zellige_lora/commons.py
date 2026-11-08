"""Download candidates with explicit licence metadata; never auto-approve them."""
import argparse
import html
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageOps

from .common import read_jsonl, sha256, write_json, write_jsonl

API = "https://commons.wikimedia.org/w/api.php"
ALLOWED = re.compile(r"^(CC BY(?:-SA)? (?:2\.0|2\.5|3\.0|4\.0)|CC0)$", re.I)


def plain(value):
    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def api(session, **params):
    response = session.get(API, params={"action": "query", "format": "json", **params}, timeout=45)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload


def collect(root, limit=60, category="Category:Zellij in Morocco", all_titles=False):
    root = Path(root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "ZelligeLoRA-EducationalDataset/0.1 (local academic project)"
    pages, continuation = [], {}
    while True:
        payload = api(session, list="categorymembers", cmtitle=category, cmtype="file", cmlimit=500, **continuation)
        pages.extend(payload.get("query", {}).get("categorymembers", []))
        continuation = payload.get("continue", {})
        if not continuation:
            break
    # Prioritise detail images, while keeping the source category as provenance.
    keywords = re.compile(r"zellij|zellige|mosaic|mosaik|tile|tessellation", re.I)
    pages = [p for p in pages if (all_titles or keywords.search(p["title"])) and p["title"].lower().endswith((".jpg", ".jpeg", ".png"))]
    rows, evidence, errors = [], {}, []
    for offset in range(0, len(pages), 40):
        batch = pages[offset:offset + 40]
        payload = api(session, pageids="|".join(str(p["pageid"]) for p in batch), prop="imageinfo", iiprop="url|size|extmetadata|sha1", iiurlwidth=1024)
        for page in payload.get("query", {}).get("pages", {}).values():
            if len(rows) >= limit:
                break
            info = page.get("imageinfo", [{}])[0]
            meta = info.get("extmetadata", {})
            get = lambda key: plain(meta.get(key, {}).get("value", ""))
            licence = get("LicenseShortName")
            if not ALLOWED.fullmatch(licence) or min(info.get("width", 0), info.get("height", 0)) < 512:
                continue
            if not get("Artist") or not get("LicenseUrl"):
                continue
            image_id = f"commons-{page['pageid']}"
            evidence[image_id] = page
            url = info.get("thumburl", info["url"])
            suffix = Path(info["url"]).suffix.lower()
            path = raw / f"{image_id}{suffix}"
            try:
                if not path.exists():
                    response = session.get(url, timeout=60)
                    response.raise_for_status()
                    path.write_bytes(response.content)
                with Image.open(path) as image:
                    image.verify()
                rows.append({
                    "id": image_id, "file_name": path.relative_to(root).as_posix(),
                    "title": page["title"], "source_url": info["descriptionurl"],
                    "download_url": url, "author": get("Artist"), "license": licence,
                    "license_url": get("LicenseUrl"), "source_description": get("ImageDescription"),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(), "sha256": sha256(path),
                    "caption": "", "group_id": "", "approved": False,
                    "visual_reviewed": False, "license_reviewed": False, "watermark_free": False,
                    "review_notes": "À examiner : contenu, licence, filigrane, légende et groupe de motif."
                })
                print(f"{len(rows):02d}: {image_id} {licence}", flush=True)
            except (requests.RequestException, OSError) as exc:
                errors.append({"id": image_id, "url": url, "error": str(exc)})
            time.sleep(0.2)
        if len(rows) >= limit:
            break
    # Candidates are separate from the curated manifest, so reruns cannot erase reviews.
    write_jsonl(root / "candidates.jsonl", rows)
    write_json(root / "commons_metadata.json", evidence)
    write_json(root / "download_errors.json", errors)
    return rows


def contact_sheets(rows, root, out, page_size=20):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), page_size):
        sheet = Image.new("RGB", (1000, 1100), "white")
        draw = ImageDraw.Draw(sheet)
        for idx, row in enumerate(rows[start:start + page_size]):
            x, y = (idx % 4) * 250, (idx // 4) * 220
            with Image.open(Path(root) / row["file_name"]) as im:
                thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (242, 188))
                sheet.paste(thumb, (x + (250 - thumb.width) // 2, y))
            draw.text((x + 5, y + 190), row["id"], fill="black")
            draw.text((x + 5, y + 204), row.get("license", ""), fill="black")
        sheet.save(out / f"contact-{start // page_size + 1:02d}.jpg", quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--contact-only", action="store_true")
    parser.add_argument("--category", default="Category:Zellij in Morocco")
    parser.add_argument("--all-titles", action="store_true")
    args = parser.parse_args()
    rows = read_jsonl(Path(args.root) / "candidates.jsonl") if args.contact_only else collect(args.root, args.limit, args.category, args.all_titles)
    contact_sheets(rows, args.root, Path("outputs/curation") / Path(args.root).name)
    print(f"{len(rows)} candidats ; aucune validation automatique.")


if __name__ == "__main__":
    main()

