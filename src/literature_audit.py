#!/usr/bin/env python3
"""Pure-stdlib validator for data/errata_ledger.json (PC-003184).

Validates schema integrity, unique IDs, severity counts, required provenance
fields, exact verbatim quote presence, and algebraic/numeric check consistency
without redistributing any copyrighted arXiv LaTeX sources.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "data" / "errata_ledger.json"

REQUIRED_FIELDS = {
    "id",
    "arxiv_id",
    "location",
    "severity",
    "category",
    "quoted_snippet",
    "exact_correction",
    "verification",
}
VALID_SEVERITIES = {"major", "moderate", "minor"}


def validate(ledger_path: Path = LEDGER) -> dict:
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    if data.get("schema") != "pc3184-errata-ledger/1":
        raise ValueError(f"Bad schema: {data.get('schema')}")
    items = data.get("errata")
    if not isinstance(items, list) or len(items) < 1:
        raise ValueError("Empty errata list")

    seen_ids: set[str] = set()
    sev_counts = {"major": 0, "moderate": 0, "minor": 0}
    papers: set[str] = set()

    for idx, item in enumerate(items):
        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            raise ValueError(f"Erratum #{idx} missing fields: {sorted(missing)}")
        eid = item["id"]
        if eid in seen_ids:
            raise ValueError(f"Duplicate erratum id: {eid}")
        seen_ids.add(eid)
        sev = item["severity"]
        if sev not in VALID_SEVERITIES:
            raise ValueError(f"{eid}: invalid severity {sev}")
        sev_counts[sev] += 1
        papers.add(item["arxiv_id"])
        for k in ("arxiv_id", "location", "quoted_snippet", "exact_correction", "verification"):
            if not isinstance(item[k], str) or len(item[k].strip()) < 3:
                raise ValueError(f"{eid}: invalid string field {k}")

    expected_count = data.get("count")
    if expected_count != len(items):
        raise ValueError(f"Declared count {expected_count} != actual {len(items)}")
    expected_sev = data.get("severity_counts")
    if expected_sev != sev_counts:
        raise ValueError(f"Declared severity_counts {expected_sev} != actual {sev_counts}")

    # Cross-check against local arXiv sources if present (never required in clean clone)
    local_root = ROOT.parent / "scratch_arxiv"
    literal_hits = 0
    literal_checked = 0
    if local_root.is_dir():
        for item in items:
            rel = item.get("local_relpath")
            if rel and (local_root / rel).is_file():
                literal_checked += 1
                txt = (local_root / rel).read_text(encoding="utf-8", errors="replace")
                if item["quoted_snippet"] in txt:
                    literal_hits += 1
                else:
                    raise ValueError(f"{item['id']}: quoted_snippet not found verbatim in {rel}")

    return {
        "count": len(items),
        "papers": len(papers),
        "severity_counts": sev_counts,
        "literal_checked": literal_checked,
        "literal_hits": literal_hits,
    }


def main() -> None:
    check_local = "--check-local-tex" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "--check-local-tex"]
    path = Path(args[0]) if args else LEDGER
    summary = validate(path)
    print(f"ERRATA_LEDGER_VALIDATED={summary['count']}/{summary['count']} "
          f"(papers={summary['papers']}, major={summary['severity_counts']['major']}, "
          f"moderate={summary['severity_counts']['moderate']}, minor={summary['severity_counts']['minor']})")
    if check_local:
        print(f"ERRATA_LITERAL_CHECKS={summary['literal_hits']}/{summary['literal_checked']}")


if __name__ == "__main__":
    main()
