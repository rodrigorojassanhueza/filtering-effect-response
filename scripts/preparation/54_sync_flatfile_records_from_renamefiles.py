"""
Synchronize Flatfile_chileanRecord_v8.csv and Records/*.h5 using RenameFiles.xlsx.

Rules:
- Column "Name in FlatFile (new)" is the canonical record name.
- Column "Name in h5 (old)" is the obsolete record name.
- A record name is interpreted as "<EventID>_<StationID>".
- CSV rows whose EventID_StationID equals an old name are updated to the new name.
- H5 files whose stem equals an old name are renamed to the new name.
- Names not present in the XLSX mapping are left untouched.

The script defaults to dry-run mode. Use --apply and --allow-source-mutation to modify files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import openpyxl
except ImportError as exc:  # pragma: no cover - environment check
    raise SystemExit(
        "Missing dependency: openpyxl. Install it or run this script in the "
        "environment where openpyxl is available."
    ) from exc


DEFAULT_DATA_DIR = Path(
    r"F:\GM_DB_CL_2024"
    r"\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2"
    r"\data"
)
DEFAULT_CSV = "Flatfile_chileanRecord_v8.csv"
DEFAULT_XLSX = "RenameFiles.xlsx"
DEFAULT_RECORDS = "Records"

NEW_COL = "Name in FlatFile (new)"
OLD_COL = "Name in h5 (old)"
RECORDED_COL = "Station recorded the Event?"
CSV_EVENT_COL = "EventID"
CSV_STATION_COL = "StationID"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync record names in the flatfile and Records folder from RenameFiles.xlsx."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--csv-name", default=DEFAULT_CSV)
    parser.add_argument("--xlsx-name", default=DEFAULT_XLSX)
    parser.add_argument("--records-name", default=DEFAULT_RECORDS)
    parser.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--apply", action="store_true", help="Apply changes. Without this, only reports.")
    parser.add_argument(
        "--allow-source-mutation",
        action="store_true",
        help="Required together with --apply because the default data directory points at the source dataset.",
    )
    parser.add_argument(
        "--no-csv-backup",
        action="store_true",
        help="Do not copy the original CSV before rewriting it in --apply mode.",
    )
    return parser.parse_args()


def validate_apply_safety(*, apply: bool, allow_source_mutation: bool) -> None:
    if apply and not allow_source_mutation:
        raise SystemExit(
            "--apply would modify the source dataset. Re-run only with --allow-source-mutation "
            "after confirming you are not operating on the protected research dataset by accident."
        )


def clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def split_record_name(name: str) -> tuple[str, str]:
    if "_" not in name:
        raise ValueError(f"Record name lacks underscore separator: {name!r}")
    event_id, station_id = name.rsplit("_", 1)
    if not event_id or not station_id:
        raise ValueError(f"Record name has an empty EventID or StationID: {name!r}")
    return event_id, station_id


def load_mapping(xlsx_path: Path) -> tuple[dict[str, str], list[dict[str, str]], list[str]]:
    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    worksheet = workbook.active
    header_values = next(worksheet.iter_rows(min_row=1, max_row=1, values_only=True))
    headers = [clean_cell(value) for value in header_values]

    missing = [col for col in (NEW_COL, OLD_COL) if col not in headers]
    if missing:
        raise SystemExit(f"Missing required column(s) in {xlsx_path}: {missing}")

    new_index = headers.index(NEW_COL)
    old_index = headers.index(OLD_COL)
    recorded_index = headers.index(RECORDED_COL) if RECORDED_COL in headers else None

    rows: list[dict[str, str]] = []
    problems: list[str] = []

    for excel_row_number, row in enumerate(worksheet.iter_rows(min_row=2, values_only=True), start=2):
        new_name = clean_cell(row[new_index] if new_index < len(row) else "")
        old_name = clean_cell(row[old_index] if old_index < len(row) else "")
        recorded = clean_cell(row[recorded_index] if recorded_index is not None and recorded_index < len(row) else "")

        if not new_name and not old_name:
            continue
        if not new_name or not old_name:
            problems.append(f"Row {excel_row_number}: incomplete mapping old={old_name!r}, new={new_name!r}")
            continue

        try:
            split_record_name(new_name)
            split_record_name(old_name)
        except ValueError as exc:
            problems.append(f"Row {excel_row_number}: {exc}")
            continue

        rows.append(
            {
                "excel_row": str(excel_row_number),
                "new": new_name,
                "old": old_name,
                "recorded": recorded,
            }
        )

    old_to_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        old_to_rows[row["old"]].append(row)

    mapping: dict[str, str] = {}
    for old_name, matching_rows in old_to_rows.items():
        new_names = sorted({row["new"] for row in matching_rows})
        if len(new_names) > 1:
            excel_rows = ", ".join(row["excel_row"] for row in matching_rows)
            problems.append(
                f"Old name {old_name!r} has multiple new targets {new_names} in rows {excel_rows}; skipped."
            )
            continue
        mapping[old_name] = new_names[0]

    return mapping, rows, problems


def load_records(records_dir: Path) -> dict[str, Path]:
    files_by_stem: dict[str, Path] = {}
    duplicate_stems: list[str] = []
    for entry in os.scandir(records_dir):
        if not entry.is_file():
            continue
        path = Path(entry.path)
        if path.suffix.lower() != ".h5":
            continue
        stem = path.stem
        if stem in files_by_stem:
            duplicate_stems.append(stem)
        files_by_stem[stem] = path
    if duplicate_stems:
        print(f"Warning: duplicate record stems seen: {duplicate_stems[:10]}", file=sys.stderr)
    return files_by_stem


def analyze_records(records_dir: Path, mapping: dict[str, str]) -> dict[str, Any]:
    files_by_stem = load_records(records_dir)
    new_names = set(mapping.values())

    actions: list[dict[str, str]] = []
    status_counts: Counter[str] = Counter()

    for old_name, new_name in sorted(mapping.items()):
        old_path = files_by_stem.get(old_name)
        new_path = files_by_stem.get(new_name)
        if old_path and not new_path:
            status = "rename_old_to_new"
            source = str(old_path)
            target = str(records_dir / f"{new_name}.h5")
        elif old_path and new_path:
            status = "collision_old_and_new_exist"
            source = str(old_path)
            target = str(new_path)
        elif not old_path and new_path:
            status = "already_new"
            source = ""
            target = str(new_path)
        else:
            status = "missing_old_and_new"
            source = ""
            target = ""

        status_counts[status] += 1
        actions.append(
            {
                "old": old_name,
                "new": new_name,
                "status": status,
                "source": source,
                "target": target,
            }
        )

    not_in_xlsx = sorted(stem for stem in files_by_stem if stem not in mapping and stem not in new_names)
    return {
        "h5_total": len(files_by_stem),
        "h5_not_in_xlsx": len(not_in_xlsx),
        "status_counts": dict(status_counts),
        "actions": actions,
    }


def detect_csv_encoding_and_newline(csv_path: Path) -> tuple[str, str]:
    with csv_path.open("rb") as handle:
        sample = handle.read(8192)
    encoding = "utf-8-sig" if sample.startswith(b"\xef\xbb\xbf") else "utf-8"
    newline = "\r\n" if b"\r\n" in sample else "\n"
    return encoding, newline


def analyze_csv(csv_path: Path, mapping: dict[str, str]) -> dict[str, Any]:
    new_names = set(mapping.values())
    encoding, _ = detect_csv_encoding_and_newline(csv_path)

    actions: list[dict[str, str]] = []
    status_counts: Counter[str] = Counter()
    generated_names: Counter[str] = Counter()
    bad_rows: list[dict[str, str]] = []

    with csv_path.open("r", encoding=encoding, newline="") as read_handle:
        reader = csv.DictReader(read_handle, delimitr=",")
        if reader.fieldnames is None:
            raise SystemExit(f"CSV has no header: {csv_path}")
        required = [CSV_EVENT_COL, CSV_STATION_COL]
        missing = [col for col in required if col not in reader.fieldnames]
        if missing:
            raise SystemExit(f"CSV missing required column(s): {missing}")

        for line_number, row in enumerate(reader, start=2):
            event_id = clean_cell(row.get(CSV_EVENT_COL))
            station_id = clean_cell(row.get(CSV_STATION_COL))
            current_name = f"{event_id}_{station_id}"
            generated_names[current_name] += 1

            if current_name in mapping:
                new_name = mapping[current_name]
                try:
                    new_event_id, new_station_id = split_record_name(new_name)
                except ValueError as exc:
                    bad_rows.append({"line": str(line_number), "name": current_name, "problem": str(exc)})
                    continue
                status = "update_old_to_new"
                actions.append(
                    {
                        "line": str(line_number),
                        "old": current_name,
                        "new": new_name,
                        "new_event_id": new_event_id,
                        "new_station_id": new_station_id,
                        "status": status,
                    }
                )
                status_counts[status] += 1
            elif current_name in new_names:
                status_counts["already_new"] += 1
            else:
                status_counts["not_in_xlsx"] += 1

    duplicate_names = {name: count for name, count in generated_names.items() if count > 1}
    return {
        "csv_rows": sum(generated_names.values()),
        "csv_unique_event_station_names": len(generated_names),
        "csv_duplicate_event_station_names": len(duplicate_names),
        "csv_duplicate_examples": dict(list(sorted(duplicate_names.items()))[:20]),
        "status_counts": dict(status_counts),
        "actions": actions,
        "bad_rows": bad_rows,
    }


def write_report(report_dir: Path, report: dict[str, Any], timestamp: str) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"rename_sync_report_{timestamp}.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report_path


def write_actions_csv(report_dir: Path, report: dict[str, Any], timestamp: str) -> Path:
    path = report_dir / f"rename_sync_actions_{timestamp}.csv"
    fieldnames = ["section", "status", "old", "new", "line", "source", "target"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for action in report["records"]["actions"]:
            writer.writerow(
                {
                    "section": "records",
                    "status": action.get("status", ""),
                    "old": action.get("old", ""),
                    "new": action.get("new", ""),
                    "line": "",
                    "source": action.get("source", ""),
                    "target": action.get("target", ""),
                }
            )
        for action in report["csv"]["actions"]:
            writer.writerow(
                {
                    "section": "csv",
                    "status": action.get("status", ""),
                    "old": action.get("old", ""),
                    "new": action.get("new", ""),
                    "line": action.get("line", ""),
                    "source": "",
                    "target": "",
                }
            )
    return path


def apply_record_renames(records_report: dict[str, Any]) -> dict[str, Any]:
    applied: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    for action in records_report["actions"]:
        if action["status"] != "rename_old_to_new":
            continue
        source = Path(action["source"])
        target = Path(action["target"])
        if not source.exists():
            skipped.append({**action, "apply_status": "source_missing_at_apply"})
            continue
        if target.exists():
            skipped.append({**action, "apply_status": "target_exists_at_apply"})
            continue
        source.rename(target)
        applied.append({**action, "apply_status": "renamed"})

    return {
        "applied_count": len(applied),
        "skipped_count": len(skipped),
        "applied": applied,
        "skipped": skipped,
    }


def backup_csv(csv_path: Path, report_dir: Path, timestamp: str) -> Path:
    backup_path = report_dir / f"{csv_path.name}.{timestamp}.bak"
    shutil.copy2(csv_path, backup_path)
    return backup_path


def apply_csv_updates(csv_path: Path, mapping: dict[str, str]) -> dict[str, Any]:
    encoding, newline = detect_csv_encoding_and_newline(csv_path)
    updates = 0
    untouched = 0
    bad_rows: list[dict[str, str]] = []

    temp_fd, temp_name = tempfile.mkstemp(
        prefix=f"{csv_path.stem}.",
        suffix=".tmp",
        dir=str(csv_path.parent),
        text=False,
    )
    os.close(temp_fd)
    temp_path = Path(temp_name)

    try:
        with csv_path.open("r", encoding=encoding, newline="") as read_handle, temp_path.open(
            "w", encoding=encoding, newline=""
        ) as write_handle:
            reader = csv.DictReader(read_handle, delimitr=",")
            if reader.fieldnames is None:
                raise SystemExit(f"CSV has no header: {csv_path}")
            writer = csv.DictWriter(
                write_handle,
                fieldnames=reader.fieldnames,
                delimitr=",",
                lineterminator=newline,
                extrasaction="ignore",
            )
            writer.writeheader()

            for line_number, row in enumerate(reader, start=2):
                current_name = f"{clean_cell(row.get(CSV_EVENT_COL))}_{clean_cell(row.get(CSV_STATION_COL))}"
                if current_name in mapping:
                    new_name = mapping[current_name]
                    try:
                        new_event_id, new_station_id = split_record_name(new_name)
                    except ValueError as exc:
                        bad_rows.append({"line": str(line_number), "name": current_name, "problem": str(exc)})
                    else:
                        row[CSV_EVENT_COL] = new_event_id
                        row[CSV_STATION_COL] = new_station_id
                        updates += 1
                else:
                    untouched += 1
                writer.writerow(row)

        os.replace(temp_path, csv_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    return {
        "updated_rows": updates,
        "untouched_rows": untouched,
        "bad_rows": bad_rows,
    }


def print_summary(report: dict[str, Any], apply_result: dict[str, Any] | None) -> None:
    print("RenameFiles mapping:")
    print(f"  valid mappings: {report['mapping']['valid_mappings']}")
    print(f"  Excel rows read: {report['mapping']['excel_rows']}")
    print(f"  mapping problems: {len(report['mapping']['problems'])}")

    print("Records:")
    print(f"  total .h5 files: {report['records']['h5_total']}")
    print(f"  not in xlsx: {report['records']['h5_not_in_xlsx']}")
    for key, value in sorted(report["records"]["status_counts"].items()):
        print(f"  {key}: {value}")

    print("CSV:")
    print(f"  rows: {report['csv']['csv_rows']}")
    print(f"  unique EventID_StationID: {report['csv']['csv_unique_event_station_names']}")
    print(f"  duplicate EventID_StationID names: {report['csv']['csv_duplicate_event_station_names']}")
    for key, value in sorted(report["csv"]["status_counts"].items()):
        print(f"  {key}: {value}")

    if apply_result is not None:
        print("Applied:")
        print(f"  record renames: {apply_result['records']['applied_count']}")
        print(f"  record rename skips during apply: {apply_result['records']['skipped_count']}")
        print(f"  csv updated rows: {apply_result['csv']['updated_rows']}")
        backup_path = apply_result.get("csv_backup")
        if backup_path:
            print(f"  csv backup: {backup_path}")


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir
    csv_path = data_dir / args.csv_name
    xlsx_path = data_dir / args.xlsx_name
    records_dir = data_dir / args.records_name

    for required_path in (data_dir, csv_path, xlsx_path, records_dir):
        if not required_path.exists():
            raise SystemExit(f"Required path does not exist: {required_path}")
    validate_apply_safety(apply=args.apply, allow_source_mutation=args.allow_source_mutation)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mapping, excel_rows, mapping_problems = load_mapping(xlsx_path)

    report: dict[str, Any] = {
        "mode": "apply" if args.apply else "dry-run",
        "timestamp": timestamp,
        "paths": {
            "data_dir": str(data_dir),
            "csv": str(csv_path),
            "xlsx": str(xlsx_path),
            "records": str(records_dir),
        },
        "mapping": {
            "excel_rows": len(excel_rows),
            "valid_mappings": len(mapping),
            "problems": mapping_problems,
            "old_equals_new": sum(1 for old, new in mapping.items() if old == new),
        },
        "records": analyze_records(records_dir, mapping),
        "csv": analyze_csv(csv_path, mapping),
    }

    report_path = write_report(args.report_dir, report, timestamp)
    actions_path = write_actions_csv(args.report_dir, report, timestamp)

    apply_result: dict[str, Any] | None = None
    if args.apply:
        apply_result = {}
        if report["csv"]["actions"] and not args.no_csv_backup:
            apply_result["csv_backup"] = str(backup_csv(csv_path, args.report_dir, timestamp))
        elif not report["csv"]["actions"]:
            apply_result["csv_backup"] = ""
        else:
            apply_result["csv_backup"] = ""
        apply_result["records"] = apply_record_renames(report["records"])
        apply_result["csv"] = apply_csv_updates(csv_path, mapping) if report["csv"]["actions"] else {
            "updated_rows": 0,
            "untouched_rows": report["csv"]["csv_rows"],
            "bad_rows": [],
        }

        apply_result_path = args.report_dir / f"rename_sync_apply_result_{timestamp}.json"
        with apply_result_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(apply_result, handle, ensure_ascii=False, indent=2)
        print(f"Apply result: {apply_result_path}")

    print_summary(report, apply_result)
    print(f"Report: {report_path}")
    print(f"Actions CSV: {actions_path}")
    if not args.apply:
        print("Dry run only. Re-run with --apply --allow-source-mutation to modify files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
