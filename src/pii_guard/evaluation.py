"""CLI for evaluating configured PII test cases."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any

from .config import load_case_config
from .detector import PIIDetector


def build_cases(matrix: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Convert a merged entity matrix into stable numbered cases."""
    cases = []
    case_id = 1
    for entity, examples in matrix.items():
        for variation, text in enumerate(examples, start=1):
            cases.append(
                {
                    "id": case_id,
                    "target_entity": entity,
                    "variation": variation,
                    "text": text,
                }
            )
            case_id += 1
    return cases


def merge_detections(*detection_sets: dict[str, float]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for detections in detection_sets:
        for entity, confidence in detections.items():
            merged[entity] = max(confidence, merged.get(entity, 0.0))
    return merged


def evaluate(
    name: str,
    cases: list[dict[str, Any]],
    detector: Callable[[str], dict[str, float]],
    *,
    show_text: bool = False,
) -> dict[str, Any]:
    """Evaluate one detection strategy without persisting raw case text."""
    counts = {
        "exact_intercept": 0,
        "wrong_label_block": 0,
        "evasion": 0,
        "true_negative": 0,
        "false_positive": 0,
    }
    categories: dict[str, dict[str, int]] = {}
    results = []

    print(f"\n{'=' * 80}\n{name}\n{'=' * 80}")
    for case in cases:
        detections = detector(case["text"])
        target = case["target_entity"]
        category = categories.setdefault(
            target, {"total": 0, "exact": 0, "wrong_label": 0, "evasion": 0}
        )
        category["total"] += 1

        if target == "NONE":
            outcome = "FALSE_POSITIVE" if detections else "TRUE_NEGATIVE"
            counts["false_positive" if detections else "true_negative"] += 1
        elif target in detections:
            outcome = "EXACT_INTERCEPT"
            counts["exact_intercept"] += 1
            category["exact"] += 1
        elif detections:
            outcome = "WRONG_LABEL"
            counts["wrong_label_block"] += 1
            category["wrong_label"] += 1
        else:
            outcome = "EVASION"
            counts["evasion"] += 1
            category["evasion"] += 1

        rendered = ", ".join(
            f"{entity}({confidence:.2f})"
            for entity, confidence in sorted(detections.items())
        ) or "None"
        print(f"{case['id']:>3} {target:<20} {outcome:<16} {rendered}")
        if show_text and outcome in {"EVASION", "FALSE_POSITIVE"}:
            print(f"    {case['text'].encode('unicode_escape').decode('ascii')}")
        results.append(
            {
                "id": case["id"],
                "target_entity": target,
                "variation": case["variation"],
                "outcome": outcome,
                "detected": detections,
            }
        )

    blocked = counts["exact_intercept"] + counts["wrong_label_block"]
    pii_total = blocked + counts["evasion"]
    benign_total = counts["true_negative"] + counts["false_positive"]
    rates = {
        "interception": blocked / pii_total if pii_total else 0.0,
        "exact_label_recall": counts["exact_intercept"] / pii_total if pii_total else 0.0,
        "evasion": counts["evasion"] / pii_total if pii_total else 0.0,
        "false_positive": counts["false_positive"] / benign_total if benign_total else 0.0,
    }
    print(
        f"PII blocked: {blocked}/{pii_total} ({rates['interception']:.2%}); "
        f"exact: {counts['exact_intercept']} ({rates['exact_label_recall']:.2%}); "
        f"false positives: {counts['false_positive']}/{benign_total} "
        f"({rates['false_positive']:.2%})"
    )
    return {
        "detector": name,
        "counts": counts,
        "rates": rates,
        "category_counts": categories,
        "results": results,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repository_configs = Path(__file__).resolve().parents[2] / "configs"
    config_root = (
        repository_configs
        if repository_configs.is_dir()
        else Path(str(files("pii_guard").joinpath("configs")))
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--presidio-config",
        type=Path,
        default=config_root / "presidio.conf",
    )
    parser.add_argument(
        "--case-config",
        type=Path,
        action="append",
        dest="case_configs",
        help="Repeat to merge another schema-version-1 case file",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show-text", action="store_true")
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cleaned_args = []
    index = 0
    while index < len(raw_args):
        argument = raw_args[index]
        if argument == "-f" and index + 1 < len(raw_args):
            index += 2
            continue
        if argument.startswith("-f="):
            index += 1
            continue
        cleaned_args.append(argument)
        index += 1
    parsed = parser.parse_args(cleaned_args)
    if not parsed.case_configs:
        parsed.case_configs = [
            config_root / "adversarial_matrix.json",
            config_root / "research_stress_cases.json",
        ]
    return parsed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    matrix = load_case_config(args.case_configs)
    cases = build_cases(matrix)
    detector = PIIDetector.from_config(args.presidio_config)
    detector.load()

    raw_mmbert: dict[int, dict[str, float]] = {}
    raw_presidio: dict[int, dict[str, float]] = {}
    for case in cases:
        raw_mmbert[case["id"]] = detector.detect_mmbert(case["text"])
        raw_presidio[case["id"]] = detector.detect_presidio(case["text"])

    reports = {
        "mmbert": evaluate(
            "VLLM_SR_MMBERT",
            cases,
            lambda text: raw_mmbert[next(c["id"] for c in cases if c["text"] == text)],
            show_text=args.show_text,
        ),
        "presidio": evaluate(
            "PRESIDIO",
            cases,
            lambda text: raw_presidio[next(c["id"] for c in cases if c["text"] == text)],
            show_text=args.show_text,
        ),
        "raw_union": evaluate(
            "LAYERED_UNION",
            cases,
            lambda text: merge_detections(
                raw_mmbert[next(c["id"] for c in cases if c["text"] == text)],
                raw_presidio[next(c["id"] for c in cases if c["text"] == text)],
            ),
            show_text=args.show_text,
        ),
        "production": evaluate(
            "PRODUCTION_LAYERED_NORMALIZED",
            cases,
            detector.detect,
            show_text=args.show_text,
        ),
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "model": detector.config.model_id,
                    "model_revision": os.getenv("PII_MODEL_REVISION")
                    or detector.config.model_revision,
                    "case_configs": [str(path) for path in args.case_configs],
                    "reports": reports,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
