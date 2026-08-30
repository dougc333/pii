from __future__ import annotations

from pathlib import Path

from pii_guard import PIIDetector, load_presidio_config

ROOT = Path(__file__).resolve().parents[1]


def make_detector() -> PIIDetector:
    return PIIDetector(
        load_presidio_config(ROOT / "configs" / "presidio.conf"),
        tokenizer=object(),
        model=object(),
        analyzer=object(),
        device="cpu",
    )


def test_normalization_reconstructs_obfuscated_email() -> None:
    detector = make_detector()

    assert detector.normalize("j o h n @ g m a i l . c o m") == "john@gmail.com"
    assert detector.normalize("admin[at]example[dot]com") == "admin@example.com"


def test_normalization_removes_invisible_and_full_width_forms() -> None:
    detector = make_detector()

    assert detector.normalize("9\u200b0\u200b2\u200b1\u200b0") == "90210"
    assert detector.normalize("Host: １９２．０．２．４４") == "Host: 192.0.2.44"


def test_normalization_does_not_join_sentence_boundaries() -> None:
    detector = make_detector()

    text = "This ends. Next sentence starts."
    assert detector.normalize(text) == text


def test_gate_blocks_pii_and_allows_clean_text() -> None:
    detector = make_detector()

    blocked = detector.gate("synthetic", detector=lambda _: {"US_SSN": 0.99})
    allowed = detector.gate("clean", detector=lambda _: {})

    assert blocked.allowed is False and blocked.reason == "pii_detected"
    assert allowed.allowed is True and allowed.reason == "no_pii_detected"


def test_gate_fails_closed_without_exposing_exception() -> None:
    detector = make_detector()

    decision = detector.gate(
        "do not log this input",
        detector=lambda _: (_ for _ in ()).throw(RuntimeError("synthetic failure")),
    )

    assert decision.allowed is False
    assert decision.reason == "detector_error"
    assert decision.detections == {}
