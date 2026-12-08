#!/usr/bin/env python3
"""
scripts/seed_test_data.py -- LabelCheck AI BigQuery Test Data Seeder

Bypasses GCS Eventarc triggers and directly invokes the Phase 1 compilers
against local files.  Requires Application Default Credentials (ADC) with
BigQuery Data Editor on the target project.

What it seeds
-------------
--checklist PATH   CHK-01 master checklist PDF or Kids Pack CSV
                   → Checklist_Rules table
--specs PATH       SPEC-02 product spec PDF  (+ --sku to override SKU)
                   → Product_Specs table
--competition PATH CSV of competitor claims    (see format below)
                   → Competition_DB table
--web PATH         Plain-text regulatory page (Markdown or plain text) +
                   --web-url + --web-country
                   → Raw_Web_Scrapes + Web_Rules tables

Any combination of the four flags may be used in a single run.

Competition CSV format (UTF-8, with header row)
------------------------------------------------
product_name,brand,country,claim_type,claim_text
Monster Energy,Monster,MY,NUTRITIONAL,"160mg caffeine per can"
Red Bull,Red Bull,MY,CLAIMS_MARKETING,"Vitalizes body and mind"

Usage examples
--------------
# Seed the master checklist only:
python scripts/seed_test_data.py \\
    --checklist "../samples/CHK-01.pdf" \\
    --project your-gcp-project

# Seed Energy Can spec with explicit SKU:
python scripts/seed_test_data.py \\
    --specs "../samples/Energy Drink/SRA_EnergyCan.pdf" \\
    --sku ENERGYCAN-MY-240ML \\
    --project your-gcp-project

# Seed everything for a full E2E test run:
python scripts/seed_test_data.py \\
    --checklist "../samples/CHK-01.pdf" \\
    --specs "../samples/Energy Drink/SRA_EnergyCan.pdf" \\
    --sku ENERGYCAN-MY-240ML \\
    --competition "../data/competition_sample.csv" \\
    --project your-gcp-project

# Dry run — validates inputs without touching BigQuery:
python scripts/seed_test_data.py \\
    --checklist "../samples/CHK-01.pdf" \\
    --specs "../samples/Energy Drink/SRA_EnergyCan.pdf" \\
    --sku ENERGYCAN-MY-240ML \\
    --project your-gcp-project \\
    --dry-run
"""

from __future__ import annotations

import argparse
import csv
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve(raw: str) -> Path:
    """Resolve a path relative to the working directory and assert it exists."""
    p = Path(raw).expanduser().resolve()
    if not p.exists():
        print(f"  [ERROR] File not found: {p}")
        sys.exit(1)
    return p


def _ok(label: str) -> None:
    print(f"  [OK]  {label}")


def _info(label: str) -> None:
    print(f"  [..]  {label}")


def _skip(label: str) -> None:
    print(f"  [--]  {label} (dry run — no BQ write)")


# ---------------------------------------------------------------------------
# Checklist seeder
# ---------------------------------------------------------------------------

def seed_checklist(path: Path, project_id: str, dry_run: bool) -> None:
    print(f"\n[1/4] Checklist compiler  ->  {path.name}")

    from compilers.checklist_compiler import compile_checklist

    if dry_run:
        _skip(f"Would compile {path}")
        return

    _info(f"Extracting rules from {path} ...")
    try:
        rules = compile_checklist(str(path), project_id)
        _ok(f"Inserted {len(rules)} checklist rule(s) into Checklist_Rules")

        # Print a brief summary grouped by country
        from collections import defaultdict
        by_country: dict[str, int] = defaultdict(int)
        by_category: dict[str, int] = defaultdict(int)
        for r in rules:
            by_country[r.country.value] += 1
            if r.category:
                by_category[r.category.value] += 1
        print("       Countries:", dict(by_country))
        print("       Categories:", dict(by_category))
    except Exception as exc:
        print(f"  [FAIL] Checklist compilation failed: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Specs seeder
# ---------------------------------------------------------------------------

def seed_specs(path: Path, project_id: str, sku: str | None, dry_run: bool) -> None:
    print(f"\n[2/4] Specs compiler  ->  {path.name}")
    if sku:
        _info(f"Using explicit SKU override: {sku}")

    from compilers.specs_compiler import compile_product_spec

    if dry_run:
        _skip(f"Would compile {path}" + (f" as SKU={sku}" if sku else ""))
        return

    _info(f"Extracting spec from {path} ...")
    try:
        spec = compile_product_spec(str(path), project_id, sku_override=sku)
        _ok(f"Inserted ProductSpec: SKU={spec.product_sku}  spec_id={spec.spec_id[:8]}...")
        if spec.nip_json:
            import json
            nip_keys = list(json.loads(spec.nip_json).keys())
            print(f"       NIP rows: {nip_keys}")
        if spec.mandatory_claims:
            print(f"       Claims: {spec.mandatory_claims}")
    except Exception as exc:
        print(f"  [FAIL] Spec compilation failed: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Competition DB seeder (direct BQ insert from CSV — no compiler needed)
# ---------------------------------------------------------------------------

def seed_competition(path: Path, project_id: str, dry_run: bool) -> None:
    print(f"\n[3/4] Competition DB  ->  {path.name}")

    # Parse CSV
    rows_to_insert: list[dict] = []
    required_cols = {"product_name", "brand", "country", "claim_type", "claim_text"}
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                print("  [ERROR] Competition CSV is empty or has no header row.")
                sys.exit(1)
            missing = required_cols - set(reader.fieldnames)
            if missing:
                print(f"  [ERROR] Competition CSV missing columns: {sorted(missing)}")
                print(f"         Expected header: product_name,brand,country,claim_type,claim_text")
                sys.exit(1)
            for row in reader:
                if not row.get("claim_text", "").strip():
                    continue  # skip blank rows
                doc_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{row['brand']}::{row['claim_text']}::{row['country']}",
                    )
                )
                rows_to_insert.append({
                    "doc_id": doc_id,
                    "product_name": row.get("product_name") or None,
                    "brand": row.get("brand") or None,
                    "country": row["country"].strip().upper(),
                    "claim_type": row.get("claim_type") or None,
                    "claim_text": row["claim_text"].strip(),
                    "source_gcs": None,
                    "is_active": True,
                    "inserted_at": datetime.now(timezone.utc).isoformat(),
                })
    except Exception as exc:
        print(f"  [ERROR] Could not read competition CSV: {exc}")
        sys.exit(1)

    _info(f"Parsed {len(rows_to_insert)} competition record(s)")

    if dry_run:
        for r in rows_to_insert[:5]:
            print(f"       {r['brand']} | {r['country']} | {r['claim_text'][:60]}")
        if len(rows_to_insert) > 5:
            print(f"       ... ({len(rows_to_insert) - 5} more)")
        _skip("No BQ write")
        return

    from google.cloud import bigquery
    from schemas.bq_schemas import DATASET_ID, TABLE_COMPETITION_DB, get_table_ref

    client = bigquery.Client(project=project_id)
    table_ref = get_table_ref(project_id, TABLE_COMPETITION_DB)

    errors = client.insert_rows_json(table_ref, rows_to_insert)
    if errors:
        print(f"  [FAIL] BQ insert errors: {errors[:3]}")
        sys.exit(1)
    _ok(f"Inserted {len(rows_to_insert)} competition record(s) into Competition_DB")


# ---------------------------------------------------------------------------
# Web rules seeder (from a local Markdown / plain-text file)
# ---------------------------------------------------------------------------

def seed_web(
    path: Path,
    project_id: str,
    web_url: str,
    web_country: str,
    dry_run: bool,
) -> None:
    print(f"\n[4/4] Web compiler  ->  {path.name}")
    _info(f"URL: {web_url}  |  Country: {web_country}")

    content = path.read_text(encoding="utf-8")

    from schemas.pydantic_models import Country, RawWebScrapeRecord

    try:
        country_enum = Country(web_country.upper())
    except ValueError:
        print(f"  [ERROR] Unsupported country code: {web_country!r}. Use: SG MY TH KH VN CN")
        sys.exit(1)

    scrape_id = str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"{web_url}::seed::{path.stem}")
    )
    record = RawWebScrapeRecord(
        scrape_id=scrape_id,
        scrape_batch_id=f"SEED-{datetime.now(timezone.utc).strftime('%Y-W%V')}-{web_country.upper()}",
        source_url=web_url,
        agency=None,
        timestamp=datetime.now(timezone.utc),
        country=country_enum,
        content_markdown=content,
        language="en",
    )

    if dry_run:
        _skip(f"Would compile {len(content)} chars from {path.name}")
        return

    from compilers.web_compiler import compile_web_scrape

    _info(f"Extracting actionable rules from {path.name} ...")
    try:
        rules = compile_web_scrape(record, project_id, require_hitl_approval=False)
        _ok(f"Inserted {len(rules)} web rule(s) into Web_Rules")
        from collections import defaultdict
        by_cat: dict[str, int] = defaultdict(int)
        for r in rules:
            by_cat[r.category.value if r.category else "UNCATEGORISED"] += 1
        print("       Categories:", dict(by_cat))
    except Exception as exc:
        print(f"  [FAIL] Web compilation failed: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# BQ table bootstrap (idempotent)
# ---------------------------------------------------------------------------

def ensure_tables(project_id: str, dry_run: bool) -> None:
    if dry_run:
        return
    _info("Ensuring BQ tables exist (idempotent) ...")
    try:
        from schemas.bq_schemas import ensure_tables_exist
        ensure_tables_exist(project_id)
        _ok("All tables exist / created")
    except Exception as exc:
        print(f"  [WARN] ensure_tables_exist failed: {exc}")
        print("         Continuing — tables may already exist.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="seed_test_data.py",
        description="Seed LabelCheck AI BigQuery tables from local files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "--project", "-p",
        default="your-gcp-project",
        help="GCP project ID (default: your-gcp-project)",
    )
    p.add_argument(
        "--checklist",
        metavar="PATH",
        help="Path to CHK-01 checklist PDF or Kids Pack CSV",
    )
    p.add_argument(
        "--specs",
        metavar="PATH",
        help="Path to SPEC-02 product spec PDF",
    )
    p.add_argument(
        "--sku",
        metavar="SKU",
        help="Product SKU override for --specs (e.g. ENERGYCAN-MY-240ML)",
    )
    p.add_argument(
        "--competition",
        metavar="PATH",
        help="Path to competition CSV (columns: product_name,brand,country,claim_type,claim_text)",
    )
    p.add_argument(
        "--web",
        metavar="PATH",
        help="Path to a regulatory page saved as Markdown / plain text",
    )
    p.add_argument(
        "--web-url",
        metavar="URL",
        default="https://example.com/regulations",
        help="Source URL to associate with the --web content",
    )
    p.add_argument(
        "--web-country",
        metavar="CODE",
        default="MY",
        help="ISO country code for the --web content (default: MY)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and show what would be done — no BQ writes",
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # At least one action required
    if not any([args.checklist, args.specs, args.competition, args.web]):
        parser.print_help()
        print("\n[ERROR] Provide at least one of: --checklist --specs --competition --web")
        sys.exit(1)

    mode = "DRY RUN" if args.dry_run else "LIVE"
    print(f"\n=== LabelCheck AI Seeder [{mode}]  |  project={args.project} ===")

    # Add project root to sys.path so we can import compilers/schemas
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # Bootstrap tables (no-op if already exist)
    ensure_tables(args.project, args.dry_run)

    tasks_run = 0

    if args.checklist:
        seed_checklist(_resolve(args.checklist), args.project, args.dry_run)
        tasks_run += 1

    if args.specs:
        seed_specs(_resolve(args.specs), args.project, args.sku, args.dry_run)
        tasks_run += 1

    if args.competition:
        seed_competition(_resolve(args.competition), args.project, args.dry_run)
        tasks_run += 1

    if args.web:
        seed_web(
            _resolve(args.web),
            args.project,
            args.web_url,
            args.web_country,
            args.dry_run,
        )
        tasks_run += 1

    print(f"\n=== Done  |  {tasks_run} task(s) completed ===\n")


if __name__ == "__main__":
    main()
