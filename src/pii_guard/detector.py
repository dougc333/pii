"""Reusable production-oriented PII detector."""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PresidioConfig, load_presidio_config

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateDecision:
    """Fail-closed decision returned at an application boundary."""

    allowed: bool
    reason: str
    detections: dict[str, float]


class PIIDetector:
    """Layer mmBERT and Presidio over raw and normalized text views.

    The class returns document-level entity types and confidence scores. It is
    suitable for allow/block routing. Normalized offsets do not map directly
    to the source text, so span-preserving redaction needs a separate offset
    mapping layer.
    """

    def __init__(
        self,
        config: PresidioConfig,
        *,
        tokenizer: Any | None = None,
        model: Any | None = None,
        analyzer: Any | None = None,
        device: Any | None = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.model = model
        self.analyzer = analyzer
        self.device = device
        self._load_lock = threading.Lock()
        self._replacement_rules = tuple(
            (rule.compile(), rule.replacement) for rule in config.replacements
        )
        self._character_spaced = re.compile(config.character_spaced_pattern)
        self._domain_context = re.compile(config.domain_context_pattern)

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        **dependencies: Any,
    ) -> PIIDetector:
        """Build a detector from ``presidio.conf``."""
        return cls(load_presidio_config(path), **dependencies)

    def load(self) -> None:
        """Load missing runtime components exactly once."""
        if self.tokenizer is not None and self.model is not None and self.analyzer is not None:
            return
        with self._load_lock:
            if self.tokenizer is None or self.model is None:
                self._load_mmbert()
            if self.analyzer is None:
                self._load_presidio()

    def _load_mmbert(self) -> None:
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "mmBERT dependencies are missing; install pii-guard[runtime]"
            ) from exc

        if self.device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")

        revision = os.getenv("PII_MODEL_REVISION") or self.config.model_revision
        if not revision:
            LOGGER.warning(
                "model revision is not pinned; set PII_MODEL_REVISION before deployment"
            )
        options = {"revision": revision, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, **options)
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.config.model_id, **options
        ).to(self.device)
        self.model.eval()
        self._validate_context_window()

    def _validate_context_window(self) -> None:
        limits = []
        for limit in (
            getattr(getattr(self.model, "config", None), "max_position_embeddings", None),
            getattr(self.tokenizer, "model_max_length", None),
        ):
            if isinstance(limit, int) and 0 < limit < 10_000_000:
                limits.append(limit)
        supported = min(limits) if limits else None
        if supported and self.config.chunk_tokens > supported:
            raise RuntimeError(
                f"configured chunk_tokens={self.config.chunk_tokens} "
                f"exceeds model limit {supported}"
            )

    def _load_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        except ImportError as exc:
            raise RuntimeError(
                "Presidio dependencies are missing; install pii-guard[runtime]"
            ) from exc

        self.analyzer = AnalyzerEngine()
        for recognizer in self.config.recognizers:
            self.analyzer.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity=recognizer.entity,
                    name=recognizer.name,
                    patterns=[
                        Pattern(
                            recognizer.pattern_name,
                            recognizer.regex,
                            recognizer.score,
                        )
                    ],
                )
            )

    def normalize(self, text: str) -> str:
        """Create a conservative alternate view for detection only."""
        normalized = unicodedata.normalize("NFKC", text)
        normalized = "".join(
            character
            for character in normalized
            if character not in self.config.invisible_characters
            and unicodedata.category(character) != "Cf"
        )
        for pattern, replacement in self._replacement_rules:
            normalized = pattern.sub(replacement, normalized)
        normalized = self._character_spaced.sub(
            lambda match: re.sub(r"\s+", "", match.group(0)), normalized
        )

        if "@" in normalized:
            normalized = re.sub(r"(?<=\w)\s*@\s*(?=\w)", "@", normalized)
            normalized = re.sub(r"(?<=\w)\s*\.\s*(?=\w)", ".", normalized)
        if self._domain_context.search(normalized):
            normalized = re.sub(r"(?<=\w)\s*\.\s*(?=\w)", ".", normalized)
            normalized = re.sub(
                r"(?i)\b(https?)\s*:\s*/\s*/\s*", r"\1://", normalized
            )
        return normalized

    def detection_views(self, text: str) -> tuple[tuple[str, str], ...]:
        """Return de-duplicated raw and normalized detection views."""
        normalized = self.normalize(text)
        if normalized == text:
            return (("raw", text),)
        return (("raw", text), ("normalized", normalized))

    @staticmethod
    def _resolve_label(id2label: dict[Any, Any], label_id: int) -> str:
        return str(id2label.get(label_id, id2label.get(str(label_id), label_id)))

    @staticmethod
    def _entity_from_bio_label(label: str) -> str:
        normalized = label.upper()
        if normalized in {"O", "NONE"}:
            return "NONE"
        if normalized.startswith(("B-", "I-")):
            return normalized[2:]
        return normalized

    def detect_mmbert(self, text: str) -> dict[str, float]:
        """Detect entities in every overlapping token chunk."""
        import torch

        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.config.chunk_tokens,
            stride=self.config.chunk_overlap,
            return_overflowing_tokens=True,
            return_special_tokens_mask=True,
        )
        special_masks = encoded.pop("special_tokens_mask")
        encoded.pop("overflow_to_sample_mapping", None)
        detected: dict[str, float] = {}

        for chunk_index in range(len(encoded["input_ids"])):
            model_inputs = {
                key: torch.tensor([value[chunk_index]], device=self.device)
                for key, value in encoded.items()
            }
            with torch.inference_mode():
                logits = self.model(**model_inputs).logits[0]
                probabilities = torch.softmax(logits, dim=-1)
                confidences, prediction_ids = probabilities.max(dim=-1)

            for label_id, confidence, is_special in zip(
                prediction_ids.detach().cpu().tolist(),
                confidences.detach().cpu().tolist(),
                special_masks[chunk_index],
                strict=True,
            ):
                if is_special or confidence < self.config.mmbert_threshold:
                    continue
                label = self._resolve_label(self.model.config.id2label, label_id)
                entity = self._entity_from_bio_label(label)
                if entity != "NONE":
                    detected[entity] = max(confidence, detected.get(entity, 0.0))
        return detected

    def detect_presidio(self, text: str) -> dict[str, float]:
        """Run Presidio and normalize labels to the configured taxonomy."""
        findings = self.analyzer.analyze(
            text=text,
            language=self.config.language,
            score_threshold=self.config.score_threshold,
        )
        detected: dict[str, float] = {}
        for finding in findings:
            entity = self.config.entity_map.get(finding.entity_type, finding.entity_type)
            detected[entity] = max(float(finding.score), detected.get(entity, 0.0))
        return detected

    @staticmethod
    def _merge(*detection_sets: dict[str, float]) -> dict[str, float]:
        merged: dict[str, float] = {}
        for detections in detection_sets:
            for entity, confidence in detections.items():
                merged[entity] = max(confidence, merged.get(entity, 0.0))
        return merged

    def detect(self, text: str) -> dict[str, float]:
        """Detect PII across both engines and both text views."""
        if not isinstance(text, str):
            raise TypeError("PII detector input must be a string")
        if len(text) > self.config.max_chars:
            raise ValueError(
                f"input exceeds configured {self.config.max_chars:,}-character limit"
            )
        self.load()
        combined: dict[str, float] = {}
        for _, view in self.detection_views(text):
            combined = self._merge(
                combined,
                self.detect_mmbert(view),
                self.detect_presidio(view),
            )
        return combined

    def gate(
        self,
        text: str,
        *,
        detector: Callable[[str], dict[str, float]] | None = None,
    ) -> GateDecision:
        """Return a fail-closed decision without logging input text."""
        detection_function = detector or self.detect
        try:
            detections = detection_function(text)
        except Exception as exc:  # Application boundary intentionally fails closed.
            LOGGER.error("PII detector failed (%s); blocking input", type(exc).__name__)
            return GateDecision(False, "detector_error", {})
        return GateDecision(
            allowed=not bool(detections),
            reason="pii_detected" if detections else "no_pii_detected",
            detections=detections,
        )
