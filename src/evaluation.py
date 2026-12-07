"""Deterministic evaluation harness for routing and analytics evidence.

This intentionally evaluates the no-LLM specialist path. It does not score provider
response style, semantic correctness of generated prose, or autonomous SQL generation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.demo_agent import run_demo_analysis


def _preferred_column(columns: list[str], preferred: str, fallback: str | None = None) -> str | None:
    return next((name for name in columns if name.lower() == preferred), fallback or (columns[0] if columns else None))


def build_default_cases(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Create a small, deterministic benchmark from the dataframe's available fields."""
    numeric = [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    date_like = [
        str(c) for c in df.columns
        if any(token in str(c).lower() for token in ("date", "time", "month"))
    ]
    categorical = [
        str(c) for c in df.columns
        if c not in numeric and c not in date_like
    ]

    cases: list[dict[str, Any]] = [
        {
            "case_id": "profile_quality",
            "question": "Profile dataset quality and missing values",
            "expected_specialists": ["profiler"],
            "evidence_check": "profile",
        }
    ]

    metric = _preferred_column(numeric, "revenue")
    if metric is None:
        metric = _preferred_column(numeric, "sales")
    if metric is None and numeric:
        metric = numeric[0]

    group = _preferred_column(categorical, "region")
    if group is None:
        group = categorical[0] if categorical else None

    if metric and group:
        cases.append(
            {
                "case_id": "grouped_metric",
                "question": f"Compare {metric} by {group}",
                "expected_specialists": ["metrics"],
                "evidence_check": "grouped_sum",
                "metric": metric,
                "group": group,
            }
        )

    if metric and date_like:
        question = f"Show monthly trend for {metric}"
        expected = ["metrics", "trends"] if any(k in question.lower() for k in ("revenue", "sales")) else ["trends"]
        cases.append(
            {
                "case_id": "monthly_trend",
                "question": question,
                "expected_specialists": expected,
                "evidence_check": "monthly_sum",
                "metric": metric,
                "date_column": date_like[0],
            }
        )

    if metric:
        question = f"Find unusual values in {metric}"
        expected = ["metrics", "anomalies"] if any(k in question.lower() for k in ("revenue", "sales")) else ["anomalies"]
        cases.append(
            {
                "case_id": "anomaly_scan",
                "question": question,
                "expected_specialists": expected,
                "evidence_check": "anomaly",
                "metric": metric,
            }
        )

    return cases


def _close(left: Any, right: Any) -> bool:
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-8, abs_tol=1e-8)
    except (TypeError, ValueError):
        return False


def _check_evidence(df: pd.DataFrame, case: dict[str, Any], findings: list[dict[str, Any]]) -> tuple[bool, str]:
    """Validate the shape and simple numerical invariants of deterministic evidence."""
    check = case.get("evidence_check")
    specialist = {
        "profile": "profiler",
        "grouped_sum": "metrics",
        "monthly_sum": "trends",
        "anomaly": "anomalies",
    }.get(check)
    item = next((f for f in findings if f.get("specialist") == specialist), None)
    if item is None:
        return False, f"Missing {specialist} evidence"

    evidence = item.get("evidence", {})
    if check == "profile":
        expected_missing = df.isna().sum().to_dict()
        valid = (
            evidence.get("rows") == len(df)
            and evidence.get("columns") == list(df.columns)
            and evidence.get("missing_values") == expected_missing
        )
        return valid, "Profile row/column/missing-value counts match dataframe" if valid else "Profile counts differ from dataframe"

    metric = case.get("metric")
    if metric not in df.columns:
        return False, f"Metric column {metric!r} is missing"

    if check == "grouped_sum":
        results = evidence.get("results")
        valid = (
            evidence.get("metric") == metric
            and evidence.get("group_by") == case.get("group")
            and isinstance(results, dict)
            and bool(results)
            and _close(sum(float(v) for v in results.values()), df[metric].sum(skipna=True))
        )
        return valid, "Grouped totals reconcile to source metric sum" if valid else "Grouped totals do not reconcile"

    if check == "monthly_sum":
        trend = evidence.get("trend")
        parsed_dates = pd.to_datetime(df[case.get("date_column")], errors="coerce")
        valid_rows = parsed_dates.notna()
        expected_total = df.loc[valid_rows, metric].sum(skipna=True)
        valid = isinstance(trend, dict) and bool(trend) and _close(sum(float(v) for v in trend.values()), expected_total)
        return valid, "Monthly trend reconciles to rows with valid dates" if valid else "Monthly trend total does not reconcile"

    if check == "anomaly":
        bounds = evidence.get("bounds")
        valid = (
            evidence.get("method") == "IQR"
            and isinstance(bounds, dict)
            and "lower" in bounds
            and "upper" in bounds
            and isinstance(evidence.get("anomalies"), list)
        )
        return valid, "IQR evidence has bounds and a bounded anomaly list" if valid else "IQR evidence shape is incomplete"

    return False, f"Unknown evidence check: {check!r}"


def run_evaluation(df: pd.DataFrame, cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run fixed benchmark questions and report routing/evidence quality metrics."""
    selected_cases = cases if cases is not None else build_default_cases(df)
    results: list[dict[str, Any]] = []
    true_positive = false_positive = false_negative = 0

    for case in selected_cases:
        output = run_demo_analysis(df, case["question"])
        expected = set(case.get("expected_specialists", []))
        actual = set(output.get("specialists", []))
        exact_route = actual == expected
        true_positive += len(expected & actual)
        false_positive += len(actual - expected)
        false_negative += len(expected - actual)
        evidence_ok, evidence_message = _check_evidence(df, case, output.get("findings", []))
        results.append(
            {
                "case_id": case.get("case_id", "custom"),
                "question": case["question"],
                "expected_specialists": sorted(expected),
                "actual_specialists": sorted(actual),
                "routing_exact_match": exact_route,
                "evidence_valid": evidence_ok,
                "evidence_message": evidence_message,
                "passed": exact_route and evidence_ok,
            }
        )

    total = len(results)
    passed = sum(1 for item in results if item["passed"])
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "evaluation_scope": "Deterministic routing and evidence invariants; no LLM answer-quality or provider-cost scoring.",
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "exact_route_rate": round(sum(r["routing_exact_match"] for r in results) / total, 4) if total else 0.0,
        "evidence_valid_rate": round(sum(r["evidence_valid"] for r in results) / total, 4) if total else 0.0,
        "specialist_precision": round(precision, 4),
        "specialist_recall": round(recall, 4),
        "specialist_f1": round(f1, 4),
        "cases": results,
    }


def main() -> None:
    """Run the benchmark against the repository's public sample dataset."""
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
    df = pd.read_csv(sample_path)
    report = run_evaluation(df)
    print(json.dumps(report, indent=2, default=str))
    if report["failed_cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
