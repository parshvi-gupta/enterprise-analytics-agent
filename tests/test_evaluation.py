import pandas as pd

from src.evaluation import build_default_cases, run_evaluation


def sample_df():
    return pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-15", "2025-02-01", "2025-03-01"],
            "region": ["East", "East", "West", "West"],
            "revenue": [10, 20, 100, 50],
            "units": [1, 2, 10, 5],
        }
    )


def test_default_benchmark_covers_profile_metrics_trend_and_anomaly():
    cases = build_default_cases(sample_df())
    assert [case["case_id"] for case in cases] == [
        "profile_quality",
        "grouped_metric",
        "monthly_trend",
        "anomaly_scan",
    ]


def test_benchmark_prefers_sales_when_revenue_is_not_present():
    df = pd.DataFrame({"margin": [1, 2], "sales": [10, 20], "date": ["2025-01-01", "2025-02-01"], "channel": ["A", "B"]})

    cases = build_default_cases(df)

    assert cases[1]["metric"] == "sales"
    assert cases[1]["group"] == "channel"


def test_sample_benchmark_passes_routing_and_evidence_invariants():
    report = run_evaluation(sample_df())

    assert report["total_cases"] == 4
    assert report["passed_cases"] == 4
    assert report["failed_cases"] == 0
    assert report["pass_rate"] == 1.0
    assert report["exact_route_rate"] == 1.0
    assert report["evidence_valid_rate"] == 1.0
    assert report["specialist_precision"] == 1.0
    assert report["specialist_recall"] == 1.0
    assert all(case["passed"] for case in report["cases"])


def test_evaluator_reports_expected_routing_regression():
    case = {
        "case_id": "intentional_route_mismatch",
        "question": "Profile dataset quality and missing values",
        "expected_specialists": ["metrics"],
        "evidence_check": "profile",
    }

    report = run_evaluation(sample_df(), cases=[case])

    assert report["failed_cases"] == 1
    assert report["exact_route_rate"] == 0.0
    assert report["evidence_valid_rate"] == 1.0
    assert report["cases"][0]["routing_exact_match"] is False
    assert report["cases"][0]["passed"] is False


def test_profile_only_dataset_still_evaluates():
    df = pd.DataFrame({"customer": ["A", "B", None]})
    report = run_evaluation(df)

    assert report["total_cases"] == 1
    assert report["passed_cases"] == 1
    assert report["cases"][0]["evidence_valid"] is True


def test_evaluation_scope_explicitly_excludes_llm_quality():
    report = run_evaluation(sample_df())

    assert "no LLM answer-quality" in report["evaluation_scope"]
