from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from scripts.check_quality import (
    METRICS_END,
    METRICS_START,
    enforce_thresholds,
    metrics_from_payload,
    render_markdown,
    update_readme,
)


def sample_payload() -> dict:
    return {
        "reports": {
            "production": {
                "counts": {
                    "exact_intercept": 65,
                    "wrong_label_block": 18,
                    "evasion": 16,
                    "false_positive": 7,
                    "true_negative": 17,
                }
            }
        }
    }


def test_binary_metrics_match_production_report() -> None:
    metrics = metrics_from_payload(sample_payload())

    assert metrics.true_positive == 83
    assert metrics.false_negative == 16
    assert metrics.false_positive == 7
    assert metrics.true_negative == 17
    assert metrics.true_positive_rate == 83 / 99
    assert metrics.false_positive_rate == 7 / 24


def test_readme_metrics_section_is_replaced(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        f"before\n{METRICS_START}\nold\n{METRICS_END}\nafter\n",
        encoding="utf-8",
    )
    markdown = render_markdown(metrics_from_payload(sample_payload()), "abc123")

    update_readme(readme, markdown)

    updated = readme.read_text(encoding="utf-8")
    assert "83.84%" in updated
    assert "29.17%" in updated
    assert "abc123" in updated
    assert "old" not in updated


def test_quality_thresholds_detect_regression() -> None:
    metrics = metrics_from_payload(sample_payload())
    passing = Namespace(min_tpr=0.83, min_tnr=0.70, max_fpr=0.30, max_fnr=0.17)
    failing = Namespace(min_tpr=0.90, min_tnr=0.80, max_fpr=0.20, max_fnr=0.10)

    assert enforce_thresholds(metrics, passing) == []
    assert len(enforce_thresholds(metrics, failing)) == 4
