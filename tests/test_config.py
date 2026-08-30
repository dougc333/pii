from __future__ import annotations

import json
from pathlib import Path

import pytest

from pii_guard.config import ConfigError, load_case_config, load_presidio_config

ROOT = Path(__file__).resolve().parents[1]


def test_presidio_config_contains_externalized_normalization_settings() -> None:
    config = load_presidio_config(ROOT / "configs" / "presidio.conf")

    assert config.entity_map["LOCATION"] == "GPE"
    assert "\u200b" in config.invisible_characters
    assert {rule.name for rule in config.replacements} == {"bracketed-at", "bracketed-dot"}
    assert any(recognizer.entity == "AGE" for recognizer in config.recognizers)


def test_case_configs_merge_to_expected_matrix() -> None:
    matrix = load_case_config(
        [
            ROOT / "configs" / "adversarial_matrix.json",
            ROOT / "configs" / "research_stress_cases.json",
        ]
    )

    assert len(matrix["EMAIL_ADDRESS"]) == 6
    assert len(matrix["NONE"]) == 24
    assert sum(map(len, matrix.values())) == 123


def test_case_config_can_be_extended_without_duplicates(tmp_path: Path) -> None:
    extension = tmp_path / "extension.json"
    extension.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "cases": {
                    "EMAIL_ADDRESS": ["New synthetic mailbox: user@example.test"],
                    "CUSTOM_ENTITY": ["Synthetic extension example"],
                },
            }
        ),
        encoding="utf-8",
    )

    matrix = load_case_config(
        [ROOT / "configs" / "adversarial_matrix.json", extension, extension]
    )

    assert matrix["EMAIL_ADDRESS"].count("New synthetic mailbox: user@example.test") == 1
    assert matrix["CUSTOM_ENTITY"] == ["Synthetic extension example"]


def test_invalid_case_schema_is_rejected(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"schema_version": 2, "cases": {}}', encoding="utf-8")

    with pytest.raises(ConfigError):
        load_case_config([invalid])
