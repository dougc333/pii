"""Configuration loading and validation."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a repository configuration file is invalid."""


@dataclass(frozen=True)
class ReplacementRule:
    name: str
    pattern: str
    replacement: str

    def compile(self) -> re.Pattern[str]:
        try:
            return re.compile(self.pattern)
        except re.error as exc:
            raise ConfigError(f"invalid regex for replacement {self.name!r}: {exc}") from exc


@dataclass(frozen=True)
class RecognizerConfig:
    name: str
    entity: str
    pattern_name: str
    regex: str
    score: float


@dataclass(frozen=True)
class PresidioConfig:
    language: str
    score_threshold: float
    mmbert_threshold: float
    model_id: str
    model_revision: str | None
    max_chars: int
    chunk_tokens: int
    chunk_overlap: int
    entity_map: dict[str, str]
    invisible_characters: frozenset[str]
    character_spaced_pattern: str
    domain_context_pattern: str
    replacements: tuple[ReplacementRule, ...]
    recognizers: tuple[RecognizerConfig, ...]


def _require(mapping: dict[str, Any], key: str, expected_type: type, source: Path) -> Any:
    value = mapping.get(key)
    if not isinstance(value, expected_type):
        raise ConfigError(f"{source}: {key!r} must be {expected_type.__name__}")
    return value


def load_presidio_config(path: str | Path) -> PresidioConfig:
    """Load the TOML-compatible ``presidio.conf`` file."""
    source = Path(path)
    try:
        raw = tomllib.loads(source.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"unable to load {source}: {exc}") from exc

    detector = _require(raw, "detector", dict, source)
    normalization = _require(raw, "normalization", dict, source)
    entity_map = _require(raw, "entity_map", dict, source)
    codepoints = _require(normalization, "invisible_codepoints", list, source)

    invisible_characters: set[str] = set()
    for codepoint in codepoints:
        if not isinstance(codepoint, str):
            raise ConfigError(f"{source}: invisible codepoints must be strings")
        try:
            invisible_characters.add(chr(int(codepoint, 16)))
        except (ValueError, OverflowError) as exc:
            raise ConfigError(f"{source}: invalid Unicode codepoint {codepoint!r}") from exc

    replacements = tuple(
        ReplacementRule(
            name=_require(item, "name", str, source),
            pattern=_require(item, "pattern", str, source),
            replacement=_require(item, "replacement", str, source),
        )
        for item in raw.get("replacement", [])
    )
    for replacement in replacements:
        replacement.compile()

    recognizers = tuple(
        RecognizerConfig(
            name=_require(item, "name", str, source),
            entity=_require(item, "entity", str, source),
            pattern_name=_require(item, "pattern_name", str, source),
            regex=_require(item, "regex", str, source),
            score=float(item.get("score", 0.0)),
        )
        for item in raw.get("recognizer", [])
    )
    for recognizer in recognizers:
        if not 0.0 <= recognizer.score <= 1.0:
            raise ConfigError(f"{source}: score for {recognizer.name!r} must be in [0, 1]")
        try:
            re.compile(recognizer.regex)
        except re.error as exc:
            raise ConfigError(f"{source}: invalid regex for {recognizer.name!r}: {exc}") from exc

    config = PresidioConfig(
        language=_require(detector, "language", str, source),
        score_threshold=float(detector.get("presidio_threshold", 0.5)),
        mmbert_threshold=float(detector.get("mmbert_threshold", 0.7)),
        model_id=_require(detector, "model_id", str, source),
        model_revision=detector.get("model_revision") or None,
        max_chars=int(detector.get("max_chars", 1_000_000)),
        chunk_tokens=int(detector.get("chunk_tokens", 1024)),
        chunk_overlap=int(detector.get("chunk_overlap", 128)),
        entity_map={str(key): str(value) for key, value in entity_map.items()},
        invisible_characters=frozenset(invisible_characters),
        character_spaced_pattern=_require(
            normalization, "character_spaced_pattern", str, source
        ),
        domain_context_pattern=_require(
            normalization, "domain_context_pattern", str, source
        ),
        replacements=replacements,
        recognizers=recognizers,
    )
    if not 0.0 <= config.score_threshold <= 1.0:
        raise ConfigError(f"{source}: presidio_threshold must be in [0, 1]")
    if not 0.0 <= config.mmbert_threshold <= 1.0:
        raise ConfigError(f"{source}: mmbert_threshold must be in [0, 1]")
    if config.max_chars < 1 or config.chunk_tokens < 32:
        raise ConfigError(f"{source}: invalid max_chars or chunk_tokens")
    if not 0 <= config.chunk_overlap < config.chunk_tokens:
        raise ConfigError(f"{source}: chunk_overlap must be smaller than chunk_tokens")
    for name, pattern in (
        ("character_spaced_pattern", config.character_spaced_pattern),
        ("domain_context_pattern", config.domain_context_pattern),
    ):
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"{source}: invalid {name}: {exc}") from exc
    return config


def load_case_config(paths: list[str | Path] | tuple[str | Path, ...]) -> dict[str, list[str]]:
    """Merge one or more versioned case files without overwriting earlier cases."""
    merged: dict[str, list[str]] = {}
    for path in paths:
        source = Path(path)
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"unable to load {source}: {exc}") from exc
        if raw.get("schema_version") != 1 or not isinstance(raw.get("cases"), dict):
            raise ConfigError(f"{source}: expected schema_version=1 and a cases object")
        for entity, examples in raw["cases"].items():
            if not isinstance(entity, str) or not isinstance(examples, list):
                raise ConfigError(f"{source}: each entity must map to a list")
            if not all(isinstance(example, str) and example for example in examples):
                raise ConfigError(f"{source}: cases for {entity!r} must be non-empty strings")
            destination = merged.setdefault(entity, [])
            for example in examples:
                if example not in destination:
                    destination.append(example)
    return merged
