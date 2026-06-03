"""Inventory H5 records with window and signal availability inconsistencies."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.h5_reader import read_all_available_signals


OUTPUT_DIR = "outputs/25_hito_3e1_h5_inconsistency_inventory"
DEFAULT_MASTER = "data/index/master_record_index.csv"
COMPONENTS = ("N", "E", "Z")
WINDOW_FIELDS = ("NoiseStart_h5", "tP_rec_h5", "tS_rec_h5", "S_end_h5", "CodaStart_h5", "CodaEnd_h5")
SIGNAL_TYPES = ("raw_acc", "processed_acc", "processed_vel", "processed_dis")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventaria inconsistencys H5 of windows and signals.")
    parser.add_argument("--master-index", default=DEFAULT_MASTER)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--max-records", type=int, default=None)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(args.master_index, low_memory=False)
    records = _h5_records(master)
    if args.max_records is not None:
        records = records.head(args.max_records).copy()

    component_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    for index, (_, record) in enumerate(records.iterrows(), start=1):
        record_id = str(record.get("RecordID", ""))
        if index == 1 or index % 50 == 0 or index == len(records):
            print(f"[{index}/{len(records)}] {record_id}", flush=True)
        try:
            signals = read_all_available_signals(Path(str(record["h5_path"])), h5_config=_h5_config(config))
            read_status = "OK"
            read_error = ""
        except Exception as exc:  # noqa: BLE001 - inventory should continue after bad H5.
            signals = {}
            read_status = "FAILED_H5_READ"
            read_error = str(exc)

        for component in COMPONENTS:
            row, issues = _component_inventory_row(record, component, signals, read_status, read_error)
            component_rows.append(row)
            issue_rows.extend(issues)

    component_inventory = pd.DataFrame(component_rows)
    issue_inventory = pd.DataFrame(issue_rows)
    record_summary = _record_summary(component_inventory, issue_inventory)
    status_summary = _status_summary(component_inventory, issue_inventory)
    missing_by_component = _missing_items_by_component(component_inventory, issue_inventory)
    critical_missing_by_component = _missing_items_by_component(component_inventory, issue_inventory, critical_only=True)
    missing_by_record = _missing_items_by_record(missing_by_component)
    cutoff_blocking_cases = _cutoff_blocking_cases(component_inventory)

    component_inventory.to_csv(out_dir / "h5_component_inconsistency_inventory.csv", index=False)
    issue_inventory.to_csv(out_dir / "h5_inconsistency_issues_long.csv", index=False)
    record_summary.to_csv(out_dir / "h5_record_inconsistency_summary.csv", index=False)
    status_summary.to_csv(out_dir / "h5_inconsistency_status_summary.csv", index=False)
    missing_by_component.to_csv(out_dir / "h5_cases_missing_items_by_component.csv", index=False)
    critical_missing_by_component.to_csv(out_dir / "h5_critical_cases_missing_items.csv", index=False)
    missing_by_record.to_csv(out_dir / "h5_records_missing_items_summary.csv", index=False)
    cutoff_blocking_cases.to_csv(out_dir / "h5_cutoff_blocking_cases.csv", index=False)
    _write_readme(out_dir, component_inventory, issue_inventory, record_summary)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(records),
        input_paths=[Path(args.master_index)],
    )
    print(f"Done. Inventory written to: {out_dir}")


def _h5_records(master: pd.DataFrame) -> pd.DataFrame:
    if "h5_path" not in master.columns:
        raise ValueError("master index must contain h5_path")
    records = master[master["h5_path"].notna()].copy()
    records = records[records["h5_path"].astype(str).map(lambda value: Path(value).exists())].copy()
    return records.sort_values("RecordID").reset_index(drop=True)


def _component_inventory_row(
    record: pd.Series,
    component: str,
    signals: dict[str, dict[str, Any]],
    read_status: str,
    read_error: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base = _base_fields(record, component)
    issues: list[dict[str, Any]] = []
    row: dict[str, Any] = {**base, "h5_read_status": read_status, "h5_read_error": read_error}
    if read_status != "OK":
        issues.append(_issue(base, "h5_read", "critical", read_status, read_error, "H5 file readable"))
        _fill_missing_signal_statuses(row)
        row.update(_window_diagnostics(record, component, np.array([]), math.nan, issues, base))
        row["has_inconsistency_boolean"] = True
        row["issue_count"] = len(issues)
        row["issue_categories"] = ";".join(sorted({issue["issue_category"] for issue in issues}))
        row["missing_or_invalid_items"] = ";".join(issue["missing_or_invalid_item"] for issue in issues)
        return row, issues

    signal_summaries = {
        signal_type: _signal_summary(signals.get(_signal_key(signal_type, component), {}), _safe_float(record.get("dt_h5")))
        for signal_type in SIGNAL_TYPES
    }
    for signal_type, summary in signal_summaries.items():
        prefix = signal_type
        row[f"{prefix}_status"] = summary["status"]
        row[f"{prefix}_n_samples"] = summary["n_samples"]
        row[f"{prefix}_time_n_samples"] = summary["time_n_samples"]
        row[f"{prefix}_absmax"] = summary["absmax"]
        row[f"{prefix}_nonzero_count"] = summary["nonzero_count"]
        row[f"{prefix}_time_start_s"] = summary["time_start_s"]
        row[f"{prefix}_time_end_s"] = summary["time_end_s"]
        row[f"{prefix}_detail"] = summary["detail"]
        if summary["status"] != "OK":
            issues.append(
                _issue(
                    base,
                    signal_type,
                    _signal_severity(signal_type, summary["status"]),
                    summary["status"],
                    summary["detail"],
                    _expected_signal(signal_type),
                )
            )

    raw_summary = signal_summaries["raw_acc"]
    processed_summary = signal_summaries["processed_acc"]
    consistency = _acc_consistency(raw_summary, processed_summary)
    row["acc_raw_processed_consistency"] = consistency["status"]
    row["acc_raw_processed_consistency_detail"] = consistency["detail"]
    if consistency["status"] != "OK":
        issues.append(
            _issue(
                base,
                "raw_processed_acc_consistency",
                consistency["severity"],
                consistency["status"],
                consistency["detail"],
                "raw and processed acceleration should both be usable or absence should be explicit",
            )
        )

    raw_time = raw_summary["time"]
    dt = _safe_float(record.get("dt_h5"))
    row.update(_window_diagnostics(record, component, raw_time, dt, issues, base))
    row["has_inconsistency_boolean"] = bool(issues)
    row["issue_count"] = len(issues)
    row["issue_categories"] = ";".join(sorted({issue["issue_category"] for issue in issues}))
    row["missing_or_invalid_items"] = ";".join(issue["missing_or_invalid_item"] for issue in issues)
    return row, issues


def _window_diagnostics(
    record: pd.Series,
    component: str,
    raw_time: np.ndarray,
    dt: float,
    issues: list[dict[str, Any]],
    base: dict[str, Any],
) -> dict[str, Any]:
    values = {field: _safe_float(record.get(field)) for field in WINDOW_FIELDS}
    missing = [field for field, value in values.items() if not np.isfinite(value)]
    diagnostics: dict[str, Any] = {
        "window_metadata_status": "OK",
        "missing_window_fields": ";".join(missing),
        "nonpositive_windows": "",
        "window_order_issue": "",
        "window_outside_raw_range": "",
        "window_endpoint_overshoot_within_one_dt": "",
        **values,
    }
    if missing:
        diagnostics["window_metadata_status"] = "MISSING_WINDOW_METADATA"
        issues.append(_issue(base, "window_metadata", "critical", "MISSING_WINDOW_METADATA", ";".join(missing), "Noise/P/S/Coda H5 windows"))
        return diagnostics

    windows = {
        "noise": (values["NoiseStart_h5"], values["tP_rec_h5"]),
        "p_wave": (values["tP_rec_h5"], values["tS_rec_h5"]),
        "s_wave": (values["tS_rec_h5"], values["S_end_h5"]),
        "coda": (values["CodaStart_h5"], values["CodaEnd_h5"]),
    }
    nonpositive = [name for name, (start, end) in windows.items() if end <= start]
    if nonpositive:
        diagnostics["window_metadata_status"] = "NONPOSITIVE_WINDOW_DURATION"
        diagnostics["nonpositive_windows"] = ";".join(nonpositive)
        issues.append(
            _issue(
                base,
                "window_metadata",
                "critical",
                "NONPOSITIVE_WINDOW_DURATION",
                diagnostics["nonpositive_windows"],
                "positive-duration Noise/P/S/Coda windows",
            )
        )
        return diagnostics

    ordered = values["NoiseStart_h5"] <= values["tP_rec_h5"] <= values["tS_rec_h5"] <= values["S_end_h5"]
    coda_ordered = values["CodaStart_h5"] <= values["CodaEnd_h5"]
    if not ordered or not coda_ordered:
        diagnostics["window_metadata_status"] = "OUT_OF_ORDER_WINDOWS"
        diagnostics["window_order_issue"] = "NoiseStart<=tP<=tS<=S_end and CodaStart<=CodaEnd violated"
        issues.append(
            _issue(
                base,
                "window_metadata",
                "critical",
                "OUT_OF_ORDER_WINDOWS",
                diagnostics["window_order_issue"],
                "monotonic H5 windows",
            )
        )
        return diagnostics

    if raw_time.size >= 2:
        raw_min = float(np.nanmin(raw_time))
        raw_max = float(np.nanmax(raw_time))
        tolerance = _endpoint_tolerance(dt)
        outside = []
        overshoot = []
        for name, (start, end) in windows.items():
            if start < raw_min - tolerance or end > raw_max + tolerance:
                outside.append(f"{name}[{start:g},{end:g}] outside [{raw_min:g},{raw_max:g}]")
            elif start < raw_min or end > raw_max:
                overshoot.append(f"{name}[{start:g},{end:g}] within one dt of [{raw_min:g},{raw_max:g}]")
        diagnostics["window_outside_raw_range"] = ";".join(outside)
        diagnostics["window_endpoint_overshoot_within_one_dt"] = ";".join(overshoot)
        if outside:
            diagnostics["window_metadata_status"] = "WINDOW_OUTSIDE_RAW_RANGE"
            issues.append(
                _issue(
                    base,
                    "window_metadata",
                    "critical",
                    "WINDOW_OUTSIDE_RAW_RANGE",
                    diagnostics["window_outside_raw_range"],
                    "windows inside raw acceleration time range",
                )
            )
        elif overshoot:
            diagnostics["window_metadata_status"] = "OK_WITH_ONE_SAMPLE_ENDPOINT_OVERSHOOT"
            issues.append(
                _issue(
                    base,
                    "window_metadata",
                    "warning",
                    "OK_WITH_ONE_SAMPLE_ENDPOINT_OVERSHOOT",
                    diagnostics["window_endpoint_overshoot_within_one_dt"],
                    "windows exactly inside raw acceleration time range",
                )
            )
    return diagnostics


def _signal_summary(signal: dict[str, Any], dt_h5: float) -> dict[str, Any]:
    values = _array(signal.get("values"))
    time = _time_seconds(_array(signal.get("time")), dt_h5)
    n = int(values.size)
    time_n = int(time.size)
    summary: dict[str, Any] = {
        "values": values,
        "time": time,
        "n_samples": n,
        "time_n_samples": time_n,
        "time_start_s": _endpoint(time, 0),
        "time_end_s": _endpoint(time, -1),
        "absmax": math.nan,
        "nonzero_count": 0,
        "status": "OK",
        "detail": "",
    }
    if n == 0:
        summary.update({"status": "MISSING", "detail": "signal dataset not found"})
        return summary
    if n < 2 or time_n < 2:
        summary.update({"status": "PLACEHOLDER_OR_TOO_SHORT", "detail": f"values_n={n}; time_n={time_n}"})
        return summary
    if n != time_n:
        summary.update({"status": "TIME_VALUE_LENGTH_MISMATCH", "detail": f"values_n={n}; time_n={time_n}"})
        return summary
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        summary.update({"status": "ALL_NONFINITE", "detail": "non-finite values"})
        return summary
    absmax = float(np.nanmax(np.abs(finite)))
    nonzero = int(np.sum(np.abs(finite) > 1.0e-15))
    summary["absmax"] = absmax
    summary["nonzero_count"] = nonzero
    if nonzero == 0:
        summary.update({"status": "ALL_ZERO", "detail": "all finite values are zero"})
    return summary


def _acc_consistency(raw_summary: dict[str, Any], processed_summary: dict[str, Any]) -> dict[str, str]:
    raw_zero = raw_summary["status"] == "ALL_ZERO"
    processed_zero = processed_summary["status"] == "ALL_ZERO"
    raw_ok = raw_summary["status"] == "OK"
    processed_ok = processed_summary["status"] == "OK"
    if raw_zero and processed_ok:
        return {
            "status": "RAW_ZERO_PROCESSED_NONZERO",
            "severity": "critical",
            "detail": "raw acceleration is all-zero but processed acceleration has usable nonzero signal",
        }
    if raw_zero and processed_zero:
        return {
            "status": "RAW_ZERO_PROCESSED_ZERO",
            "severity": "critical",
            "detail": "raw and processed acceleration are all-zero",
        }
    if raw_ok and processed_zero:
        return {
            "status": "RAW_NONZERO_PROCESSED_ZERO",
            "severity": "critical",
            "detail": "raw acceleration is usable but processed acceleration is all-zero",
        }
    if raw_summary["status"] != "OK" or processed_summary["status"] != "OK":
        return {
            "status": "ACC_SIGNAL_NOT_USABLE",
            "severity": "critical",
            "detail": f"raw={raw_summary['status']}; processed={processed_summary['status']}",
        }
    return {"status": "OK", "severity": "info", "detail": ""}


def _record_summary(component_inventory: pd.DataFrame, issue_inventory: pd.DataFrame) -> pd.DataFrame:
    if component_inventory.empty:
        return pd.DataFrame()
    grouped = component_inventory.groupby(["RecordID", "StationID", "EventDate", "Mw", "TectonicType"], dropna=False)
    rows = []
    for keys, group in grouped:
        record_id, station, event_date, mw, tectonic_type = keys
        issues = issue_inventory[issue_inventory["RecordID"].astype(str).eq(str(record_id))] if not issue_inventory.empty else pd.DataFrame()
        rows.append(
            {
                "RecordID": record_id,
                "StationID": station,
                "EventDate": event_date,
                "Mw": mw,
                "TectonicType": tectonic_type,
                "components_with_inconsistency": int(group["has_inconsistency_boolean"].sum()),
                "critical_issue_count": int((issues["severity"] == "critical").sum()) if not issues.empty else 0,
                "warning_issue_count": int((issues["severity"] == "warning").sum()) if not issues.empty else 0,
                "issue_categories": ";".join(sorted(set(issues["issue_category"]))) if not issues.empty else "",
                "missing_or_invalid_items": ";".join(sorted(set(issues["missing_or_invalid_item"]))) if not issues.empty else "",
                "window_statuses": ";".join(sorted(set(group["window_metadata_status"].astype(str)))),
                "raw_acc_statuses": ";".join(sorted(set(group["raw_acc_status"].astype(str)))),
                "processed_acc_statuses": ";".join(sorted(set(group["processed_acc_status"].astype(str)))),
                "processed_vel_statuses": ";".join(sorted(set(group["processed_vel_status"].astype(str)))),
                "processed_dis_statuses": ";".join(sorted(set(group["processed_dis_status"].astype(str)))),
                "acc_consistency_statuses": ";".join(sorted(set(group["acc_raw_processed_consistency"].astype(str)))),
            }
        )
    return pd.DataFrame(rows).sort_values(["critical_issue_count", "warning_issue_count", "RecordID"], ascending=[False, False, True])


def _status_summary(component_inventory: pd.DataFrame, issue_inventory: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in [
        "window_metadata_status",
        "raw_acc_status",
        "processed_acc_status",
        "processed_vel_status",
        "processed_dis_status",
        "acc_raw_processed_consistency",
    ]:
        if column in component_inventory.columns:
            for status, count in component_inventory[column].value_counts(dropna=False).items():
                rows.append({"summary_type": column, "status": status, "n_components": int(count)})
    if not issue_inventory.empty:
        for keys, group in issue_inventory.groupby(["issue_category", "issue_status", "severity"], dropna=False):
            category, status, severity = keys
            rows.append(
                {
                    "summary_type": f"issue:{category}",
                    "status": status,
                    "severity": severity,
                    "n_components": int(len(group)),
                    "n_records": int(group["RecordID"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def _missing_items_by_component(
    component_inventory: pd.DataFrame,
    issue_inventory: pd.DataFrame,
    *,
    critical_only: bool = False,
) -> pd.DataFrame:
    columns = [
        "RecordID",
        "StationID",
        "EventDate",
        "Mw",
        "TectonicType",
        "component",
        "severity_max",
        "issue_count",
        "critical_issue_count",
        "warning_issue_count",
        "que_falta_o_failure",
        "raw_acc_status",
        "processed_acc_status",
        "processed_vel_status",
        "processed_dis_status",
        "window_metadata_status",
        "acc_raw_processed_consistency",
        "h5_path",
    ]
    if component_inventory.empty or issue_inventory.empty:
        return pd.DataFrame(columns=columns)

    relevant_issues = issue_inventory.copy()
    if critical_only:
        relevant_issues = relevant_issues[relevant_issues["severity"].eq("critical")].copy()
    if relevant_issues.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for (record_id, component), issues in relevant_issues.groupby(["RecordID", "component"], dropna=False):
        component_match = component_inventory[
            component_inventory["RecordID"].astype(str).eq(str(record_id))
            & component_inventory["component"].astype(str).eq(str(component))
        ]
        if component_match.empty:
            continue
        component_row = component_match.iloc[0]
        rows.append(
            {
                "RecordID": record_id,
                "StationID": component_row.get("StationID", ""),
                "EventDate": component_row.get("EventDate", ""),
                "Mw": component_row.get("Mw", math.nan),
                "TectonicType": component_row.get("TectonicType", ""),
                "component": component,
                "severity_max": _max_severity(issues["severity"]),
                "issue_count": int(len(issues)),
                "critical_issue_count": int(issues["severity"].eq("critical").sum()),
                "warning_issue_count": int(issues["severity"].eq("warning").sum()),
                "que_falta_o_failure": "; ".join(_unique_preserve_order(_human_issue(issue) for _, issue in issues.iterrows())),
                "raw_acc_status": component_row.get("raw_acc_status", ""),
                "processed_acc_status": component_row.get("processed_acc_status", ""),
                "processed_vel_status": component_row.get("processed_vel_status", ""),
                "processed_dis_status": component_row.get("processed_dis_status", ""),
                "window_metadata_status": component_row.get("window_metadata_status", ""),
                "acc_raw_processed_consistency": component_row.get("acc_raw_processed_consistency", ""),
                "h5_path": component_row.get("h5_path", ""),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["severity_max", "critical_issue_count", "warning_issue_count", "RecordID", "component"],
        ascending=[True, False, False, True, True],
    )


def _missing_items_by_record(missing_by_component: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "RecordID",
        "StationID",
        "EventDate",
        "Mw",
        "TectonicType",
        "severity_max",
        "components_with_issues",
        "components_with_critical",
        "components_with_warning",
        "issue_count",
        "critical_issue_count",
        "warning_issue_count",
        "que_falta_o_failure_por_component",
        "h5_path",
    ]
    if missing_by_component.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for record_id, group in missing_by_component.groupby("RecordID", dropna=False):
        first = group.iloc[0]
        critical_components = group.loc[group["critical_issue_count"] > 0, "component"].astype(str)
        warning_components = group.loc[group["warning_issue_count"] > 0, "component"].astype(str)
        component_details = [
            f"{row.component}: {row.que_falta_o_failure}"
            for row in group.sort_values("component").itertuples(index=False)
        ]
        rows.append(
            {
                "RecordID": record_id,
                "StationID": first.get("StationID", ""),
                "EventDate": first.get("EventDate", ""),
                "Mw": first.get("Mw", math.nan),
                "TectonicType": first.get("TectonicType", ""),
                "severity_max": _max_severity(group["severity_max"]),
                "components_with_issues": ";".join(sorted(group["component"].astype(str).unique())),
                "components_with_critical": ";".join(sorted(critical_components.unique())),
                "components_with_warning": ";".join(sorted(warning_components.unique())),
                "issue_count": int(group["issue_count"].sum()),
                "critical_issue_count": int(group["critical_issue_count"].sum()),
                "warning_issue_count": int(group["warning_issue_count"].sum()),
                "que_falta_o_failure_por_component": " | ".join(component_details),
                "h5_path": first.get("h5_path", ""),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["severity_max", "critical_issue_count", "warning_issue_count", "RecordID"],
        ascending=[True, False, False, True],
    )


def _cutoff_blocking_cases(component_inventory: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "RecordID",
        "StationID",
        "EventDate",
        "Mw",
        "TectonicType",
        "component",
        "que_falta_o_failure",
        "window_metadata_status",
        "nonpositive_windows",
        "missing_window_fields",
        "window_order_issue",
        "window_outside_raw_range",
        "raw_acc_status",
        "raw_acc_n_samples",
        "raw_acc_nonzero_count",
        "raw_acc_absmax",
        "acc_raw_processed_consistency",
        "h5_path",
    ]
    if component_inventory.empty:
        return pd.DataFrame(columns=columns)

    blocking_window_statuses = {
        "MISSING_WINDOW_METADATA",
        "NONPOSITIVE_WINDOW_DURATION",
        "OUT_OF_ORDER_WINDOWS",
        "WINDOW_OUTSIDE_RAW_RANGE",
    }
    window_blocks = component_inventory["window_metadata_status"].isin(blocking_window_statuses)
    raw_blocks = component_inventory["raw_acc_status"].ne("OK")
    blockers = component_inventory[window_blocks | raw_blocks].copy()
    if blockers.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for row in blockers.itertuples(index=False):
        reasons: list[str] = []
        window_status = str(getattr(row, "window_metadata_status"))
        raw_status = str(getattr(row, "raw_acc_status"))
        if window_status in blocking_window_statuses:
            reasons.append(_window_blocker_reason(row))
        if raw_status != "OK":
            reasons.append(_raw_blocker_reason(row))
        rows.append(
            {
                "RecordID": getattr(row, "RecordID"),
                "StationID": getattr(row, "StationID"),
                "EventDate": getattr(row, "EventDate"),
                "Mw": getattr(row, "Mw"),
                "TectonicType": getattr(row, "TectonicType"),
                "component": getattr(row, "component"),
                "que_falta_o_failure": "; ".join(_unique_preserve_order(reasons)),
                "window_metadata_status": window_status,
                "nonpositive_windows": getattr(row, "nonpositive_windows"),
                "missing_window_fields": getattr(row, "missing_window_fields"),
                "window_order_issue": getattr(row, "window_order_issue"),
                "window_outside_raw_range": getattr(row, "window_outside_raw_range"),
                "raw_acc_status": raw_status,
                "raw_acc_n_samples": getattr(row, "raw_acc_n_samples"),
                "raw_acc_nonzero_count": getattr(row, "raw_acc_nonzero_count"),
                "raw_acc_absmax": getattr(row, "raw_acc_absmax"),
                "acc_raw_processed_consistency": getattr(row, "acc_raw_processed_consistency"),
                "h5_path": getattr(row, "h5_path"),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(["RecordID", "component"])


def _window_blocker_reason(row: Any) -> str:
    status = str(getattr(row, "window_metadata_status"))
    if status == "MISSING_WINDOW_METADATA":
        return f"missing metadata H5 of windows: {getattr(row, 'missing_window_fields')}"
    if status == "NONPOSITIVE_WINDOW_DURATION":
        return f"windows H5 no usables for FAS/SNR: duration no positiva in {getattr(row, 'nonpositive_windows')}"
    if status == "OUT_OF_ORDER_WINDOWS":
        return f"windows H5 no usables for FAS/SNR: {getattr(row, 'window_order_issue')}"
    if status == "WINDOW_OUTSIDE_RAW_RANGE":
        return f"windows H5 no usables for FAS/SNR: {getattr(row, 'window_outside_raw_range')}"
    return f"windows H5 no usables for FAS/SNR: {status}"


def _raw_blocker_reason(row: Any) -> str:
    status = str(getattr(row, "raw_acc_status"))
    detail = str(getattr(row, "raw_acc_detail"))
    if status == "ALL_ZERO":
        return "acceleration raw H5 no usable for FAS/SNR: dataset todo-cero"
    if status == "MISSING":
        return "falta acceleration raw H5 for FAS/SNR"
    if status == "PLACEHOLDER_OR_TOO_SHORT":
        return f"acceleration raw H5 no usable for FAS/SNR: placeholder/serie corta ({detail})"
    return f"acceleration raw H5 no usable for FAS/SNR: {status}{f' ({detail})' if detail else ''}"


def _write_readme(
    out_dir: Path,
    component_inventory: pd.DataFrame,
    issue_inventory: pd.DataFrame,
    record_summary: pd.DataFrame,
) -> None:
    n_records = int(component_inventory["RecordID"].nunique()) if not component_inventory.empty else 0
    n_components = int(len(component_inventory))
    n_records_with_critical = int((record_summary["critical_issue_count"] > 0).sum()) if not record_summary.empty else 0
    n_components_with_any_issue = int(component_inventory["has_inconsistency_boolean"].sum()) if "has_inconsistency_boolean" in component_inventory else 0
    n_components_with_critical = _unique_issue_components(issue_inventory, severity="critical")
    lines = [
        "# Output 25 — Inventory of inconsistencys H5",
        "",
        "Audit of all H5 files available in `data/index/master_record_index.csv`.",
        "",
        "## Files",
        "",
        "- `h5_component_inconsistency_inventory.csv`: una fila by record-component.",
        "- `h5_inconsistency_issues_long.csv`: una fila by inconsistency detectada.",
        "- `h5_record_inconsistency_summary.csv`: summary by record.",
        "- `h5_inconsistency_status_summary.csv`: counts by status.",
        "- `h5_cases_missing_items_by_component.csv`: listado legible of what falta or failure by record-component.",
        "- `h5_critical_cases_missing_items.csv`: subconjunto critical of the listado by record-component.",
        "- `h5_records_missing_items_summary.csv`: listado legible aggregated by record.",
        "- `h5_cutoff_blocking_cases.csv`: subconjunto that blocks calculation own of FAS/SNR/cutoffs by windows or raw H5 no usable.",
        "",
        "## Summary",
        "",
        f"- Records H5 audited: `{n_records}`.",
        f"- Components audited: `{n_components}`.",
        f"- Records with to least one issue critical: `{n_records_with_critical}`.",
        f"- Components with to least one issue critical: `{n_components_with_critical}`.",
        f"- Components with to least one inconsistency or warning: `{n_components_with_any_issue}`.",
        "",
        "## Criteria",
        "",
        "- Windows H5: missingtes, duration no positiva, orden invalid or outside of the range raw.",
        "- Acceleration raw/processed: dataset missingte, placeholder, longitud inconsistent, todo-cero or no finite.",
        "- Velocity/displacement processed: is reportan como no usables if son placeholders or missingtes.",
        "- Consistency raw/processed: marca raw todo-cero vs processed no-cero, both cero or processed cero with raw usable.",
    ]
    if not issue_inventory.empty:
        lines.extend(["", "## Top issues", "", "| category | status | severidad | n_components |", "|---|---|---|---:|"])
        top = (
            issue_inventory.groupby(["issue_category", "issue_status", "severity"], dropna=False)
            .size()
            .reset_index(name="n")
            .sort_values("n", ascending=False)
            .head(15)
        )
        for row in top.itertuples(index=False):
            lines.append(f"| {row.issue_category} | {row.issue_status} | {row.severity} | {row.n} |")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _base_fields(record: pd.Series, component: str) -> dict[str, Any]:
    return {
        "RecordID": record.get("RecordID", ""),
        "component": component,
        "EventID": record.get("EventID", ""),
        "EventDate": record.get("EventDate", ""),
        "StationID": record.get("StationID", ""),
        "Mw": _safe_float(record.get("Mw")),
        "TectonicType": record.get("TectonicType", ""),
        "h5_path": record.get("h5_path", ""),
        "dt_h5": _safe_float(record.get("dt_h5")),
        "f_lc_h5_hz": _safe_float(record.get(f"f_lc_{component}_h5")),
        "f_hc_h5_hz": _safe_float(record.get(f"f_hc_{component}_h5")),
    }


def _issue(
    base: dict[str, Any],
    category: str,
    severity: str,
    status: str,
    detail: str,
    expected: str,
) -> dict[str, Any]:
    return {
        **base,
        "issue_category": category,
        "severity": severity,
        "issue_status": status,
        "issue_detail": detail,
        "expected": expected,
        "missing_or_invalid_item": f"{category}:{status}",
    }


def _human_issue(issue: pd.Series) -> str:
    category = str(issue.get("issue_category", ""))
    status = str(issue.get("issue_status", ""))
    detail = str(issue.get("issue_detail", ""))
    if category == "window_metadata" and status == "MISSING_WINDOW_METADATA":
        return f"missing metadata H5 of windows: {detail}"
    if category == "window_metadata" and status == "NONPOSITIVE_WINDOW_DURATION":
        return f"windows H5 with duration no positiva: {detail}"
    if category == "window_metadata" and status == "OUT_OF_ORDER_WINDOWS":
        return "windows H5 outside of orden"
    if category == "window_metadata" and status == "WINDOW_OUTSIDE_RAW_RANGE":
        return f"windows H5 outside of the range raw: {detail}"
    if category == "window_metadata" and status == "OK_WITH_ONE_SAMPLE_ENDPOINT_OVERSHOOT":
        return f"CodaEnd excede the range raw by menos of un dt: {detail}"
    if category == "raw_acc" and status == "MISSING":
        return "falta acceleration raw H5"
    if category == "raw_acc" and status == "PLACEHOLDER_OR_TOO_SHORT":
        return f"acceleration raw H5 no usable: placeholder/serie corta ({detail})"
    if category == "raw_acc" and status == "ALL_ZERO":
        return "acceleration raw H5 no usable: dataset todo-cero"
    if category == "processed_acc" and status == "MISSING":
        return "falta acceleration processed H5"
    if category == "processed_acc" and status == "PLACEHOLDER_OR_TOO_SHORT":
        return f"acceleration processed H5 no usable: placeholder/serie corta ({detail})"
    if category == "processed_acc" and status == "ALL_ZERO":
        return "acceleration processed H5 no usable: dataset todo-cero"
    if category == "processed_vel" and status in {"MISSING", "PLACEHOLDER_OR_TOO_SHORT"}:
        return f"velocity processed H5 no usable: {detail or status}"
    if category == "processed_dis" and status in {"MISSING", "PLACEHOLDER_OR_TOO_SHORT"}:
        return f"displacement processed H5 no usable: {detail or status}"
    if category == "raw_processed_acc_consistency" and status == "RAW_ZERO_PROCESSED_NONZERO":
        return "inconsistency raw/processed: raw todo-cero pero processed no-cero"
    if category == "raw_processed_acc_consistency" and status == "RAW_ZERO_PROCESSED_ZERO":
        return "inconsistency raw/processed: raw and processed todo-cero"
    if category == "raw_processed_acc_consistency" and status == "RAW_NONZERO_PROCESSED_ZERO":
        return "inconsistency raw/processed: raw no-cero pero processed todo-cero"
    if category == "raw_processed_acc_consistency" and status == "ACC_SIGNAL_NOT_USABLE":
        return f"inconsistency raw/processed: acceleration no usable ({detail})"
    if category == "h5_read":
        return f"H5 no legible: {detail}"
    return f"{category}:{status}{f' ({detail})' if detail else ''}"


def _max_severity(values: pd.Series | list[str]) -> str:
    severity_order = {"critical": 0, "warning": 1, "info": 2}
    labels = [str(value) for value in values if str(value)]
    if not labels:
        return ""
    return min(labels, key=lambda value: severity_order.get(value, 99))


def _unique_preserve_order(values: Any) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        text = str(value)
        if text and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def _unique_issue_components(issue_inventory: pd.DataFrame, *, severity: str) -> int:
    if issue_inventory.empty:
        return 0
    issues = issue_inventory[issue_inventory["severity"].eq(severity)].copy()
    if issues.empty:
        return 0
    return int(issues[["RecordID", "component"]].drop_duplicates().shape[0])


def _fill_missing_signal_statuses(row: dict[str, Any]) -> None:
    for signal_type in SIGNAL_TYPES:
        row[f"{signal_type}_status"] = "NOT_EVALUATED_H5_READ_FAILED"
        row[f"{signal_type}_n_samples"] = 0
        row[f"{signal_type}_time_n_samples"] = 0
        row[f"{signal_type}_absmax"] = math.nan
        row[f"{signal_type}_nonzero_count"] = 0
        row[f"{signal_type}_time_start_s"] = math.nan
        row[f"{signal_type}_time_end_s"] = math.nan
        row[f"{signal_type}_detail"] = ""
    row["acc_raw_processed_consistency"] = "NOT_EVALUATED_H5_READ_FAILED"
    row["acc_raw_processed_consistency_detail"] = ""


def _signal_key(signal_type: str, component: str) -> str:
    if signal_type == "raw_acc":
        return f"raw_{component}_acc"
    if signal_type.startswith("processed_"):
        suffix = signal_type.removeprefix("processed_")
        return f"processed_{component}_{suffix}"
    raise ValueError(f"Unsupported signal type: {signal_type}")


def _expected_signal(signal_type: str) -> str:
    if signal_type == "raw_acc":
        return "usable raw acceleration time series"
    if signal_type == "processed_acc":
        return "usable processed acceleration time series"
    if signal_type == "processed_vel":
        return "usable processed velocity time series"
    if signal_type == "processed_dis":
        return "usable processed displacement time series"
    return signal_type


def _signal_severity(signal_type: str, status: str) -> str:
    if signal_type in {"raw_acc", "processed_acc"}:
        return "critical"
    if status in {"MISSING", "PLACEHOLDER_OR_TOO_SHORT"}:
        return "warning"
    return "critical"


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config.get("defaults", {})
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", ["N", "E", "Z"])
    return h5_config


def _time_seconds(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    if time_values.size < 2:
        return time_values
    median_dt = float(np.nanmedian(np.diff(time_values)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_values * dt_h5
    return time_values


def _endpoint_tolerance(dt: float) -> float:
    if not np.isfinite(dt) or dt <= 0:
        return 1.0e-9
    return max(dt * (1.0 + 1.0e-9), 1.0e-9)


def _endpoint(values: np.ndarray, index: int) -> float:
    if values.size == 0:
        return math.nan
    value = _safe_float(values[index])
    return value if np.isfinite(value) else math.nan


def _array(values: Any) -> np.ndarray:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


if __name__ == "__main__":
    main()
