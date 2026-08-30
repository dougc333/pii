# PII Guard

PII Guard is a configurable, fail-closed document gate that layers the
`llm-semantic-router/mmbert32k-pii-detector-merged` token classifier with
Microsoft Presidio. It evaluates both raw and conservatively normalized text,
including zero-width and character-spaced obfuscation.

This repository is a security control, not a HIPAA compliance certification.
Production deployments still require access controls, audit logging, data
retention policies, encryption, incident response, and organization-specific
risk assessment.

## Repository layout

```text
configs/
  adversarial_matrix.json       Core evaluation cases
  research_stress_cases.json    Research-only adversarial cases
  presidio.conf                 Detector, normalization and recognizer config
src/pii_guard/
  config.py                     Validated configuration loaders
  detector.py                   Reusable PIIDetector class
  evaluation.py                 Comparison CLI
tests/                           Dependency-light unit tests
.github/workflows/ci.yml         GitHub Actions lint/test/build workflow
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[runtime,dev]'
python -m spacy download en_core_web_lg
```

Before deployment, pin the tested Hugging Face commit in the environment:

```bash
export PII_MODEL_REVISION='<validated-commit-sha>'
```

## Use the class

```python
from pii_guard import PIIDetector

detector = PIIDetector.from_config("configs/presidio.conf")
decision = detector.gate("Contact the patient at user@example.com")

if not decision.allowed:
    print(decision.reason, decision.detections)
```

`gate()` catches detector failures and blocks the input without logging its
contents. `detect()` raises failures to the caller and returns document-level
entity/confidence mappings. The normalized path does not preserve original
character offsets, so it should not be used as a span redactor without an
offset-mapping layer.

## Run the benchmark

```bash
pii-evaluate --output results/evaluation.json
```

Raw case text is excluded from JSON output and hidden in terminal failure
details. `--show-text` is only for the repository's synthetic evaluation data.

## Extend cases

Both JSON files use this mergeable schema:

```json
{
  "schema_version": 1,
  "cases": {
    "EMAIL_ADDRESS": ["Synthetic example"],
    "NONE": ["Benign control"]
  }
}
```

Add examples to an existing file or provide another file repeatedly:

```bash
pii-evaluate \
  --case-config configs/adversarial_matrix.json \
  --case-config configs/research_stress_cases.json \
  --case-config configs/my_extension.json
```

Duplicate strings in merged files are removed within each entity category.

## Presidio configuration

`configs/presidio.conf` is TOML. It externalizes:

- model ID, revision and thresholds;
- token chunk size, overlap and maximum input length;
- Presidio-to-project entity mappings;
- invisible Unicode codepoints;
- bracketed email token replacements;
- normalization patterns; and
- custom context-bound Presidio recognizers.

Use a reviewed configuration change and benchmark run for every threshold,
normalization, recognizer, dependency or model revision change.
