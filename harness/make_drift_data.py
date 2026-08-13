"""
E1 schema-drift data generator.

Produces DRIFTED versions of the corpus data by renaming ONLY the column headers, following
documented real-world schema-drift patterns (see thesis_handoff/drift_injection_design.md).
Row values are byte-identical to the source — only the schema drifts — so any downstream
behaviour change is purely schema drift, not a data-distribution change. The SKILLS are never
touched; feeding these drifted files to the same analysis makes the hard-coded-column skills
(t3: age/charges; t4/t5/t6: Price/Stock) break with KeyError = organic staleness.

Deterministic and seed-free (a pure header transform), so the drift is fully reproducible.
The exact rename maps are printed and written alongside the outputs for provenance.

Run under the GA venv (for pandas):
    GenericAgent/.venv/bin/python harness/make_drift_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HARNESS = Path(__file__).resolve().parent
THESIS = HARNESS.parent
DABENCH_TABLES = THESIS / "InfiAgent" / "examples" / "DA-Agent" / "data" / "da-dev-tables"
PRODUCTS_DIR = THESIS / "data"
OUT_DIR = HARNESS / "skill_library" / "drift_data"

# Rename maps grounded in real schema-drift patterns (drift_injection_design.md):
#   case-convention change, unit made explicit, word↔abbrev/synonym rename.
INSURANCE_RENAME = {
    "age": "Age",            # snake→Pascal case-convention change
    "charges": "charges_usd",  # unit made explicit in the name
}
PRODUCTS_RENAME = {
    "Price": "unit_price",   # synonym rename (vendor/schema redesign)
    "Stock": "stock_qty",    # word→abbrev rename
    "Brand": "brand_name",   # disambiguating rename
}


def _drift_csv(src: Path, rename: dict[str, str], dst: Path) -> dict:
    df = pd.read_csv(src)
    present = {k: v for k, v in rename.items() if k in df.columns}
    missing = [k for k in rename if k not in df.columns]
    df = df.rename(columns=present)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    return {"src": str(src.relative_to(THESIS)), "dst": str(dst.relative_to(THESIS)),
            "renamed": present, "not_found": missing, "rows": len(df)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = []

    # insurance (breaks t3)
    ins_src = DABENCH_TABLES / "insurance.csv"
    if ins_src.exists():
        report.append(_drift_csv(ins_src, INSURANCE_RENAME, OUT_DIR / "insurance_drift.csv"))

    # products (breaks t4/t5/t6) — drift the small variant used by the corpus tasks
    prod_src = PRODUCTS_DIR / "products-100.csv"
    if prod_src.exists():
        report.append(_drift_csv(prod_src, PRODUCTS_RENAME, OUT_DIR / "products-100_drift.csv"))

    (OUT_DIR / "drift_rename_map.json").write_text(json.dumps({
        "insurance": INSURANCE_RENAME, "products": PRODUCTS_RENAME, "outputs": report,
    }, indent=2))

    print("[drift] generated drifted datasets (headers renamed, values unchanged):")
    for r in report:
        print(f"  {r['dst']}  ({r['rows']} rows)  renamed {r['renamed']}"
              + (f"  MISSING {r['not_found']}" if r["not_found"] else ""))
    print(f"[drift] rename map + report -> {OUT_DIR / 'drift_rename_map.json'}")


if __name__ == "__main__":
    main()
