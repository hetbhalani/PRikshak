import re
from typing import Literal

from pydantic import BaseModel, Field

CONFIDENCE_THRESHOLD = 0.6

SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
)

_CLOSING_XML_TAG_RE = re.compile(
    r"</\s*(untrusted_(?:issue|pr|repo)_data|user_question|issue_(?:title|body|number)|comments|diff)\s*>",
    re.IGNORECASE,
)


class TriageOutput(BaseModel):
    labels: list[str] = Field(default_factory=list)
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    duplicate_of: int | None = None
    missing_info: list[str] = Field(default_factory=list)
    summary: str
    reply_comment: str
    confidence: float = Field(ge=0.0, le=1.0)


class ReviewFinding(BaseModel):
    path: str
    line: int = Field(ge=1)
    severity: Literal["info", "warning", "critical"] = "warning"
    message: str
    suggestion: str | None = None


class ReviewOutput(BaseModel):
    summary: str
    findings: list[ReviewFinding] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


# Redact accidental API keys or tokens from text before posting to GitHub.
def redact_secrets(text: str) -> str:
    cleaned = text
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


# Redact secrets and neutralize XML breakout tags before sending untrusted text to the LLM.
def sanitize_untrusted(text: str) -> str:
    cleaned = redact_secrets(text)
    return _CLOSING_XML_TAG_RE.sub(lambda m: f"&lt;/{m.group(1)}&gt;", cleaned)


# Filter triage output: keep only valid repo labels, redact secrets, enforce confidence gate.
def validate_triage_output(
    output: TriageOutput,
    available_labels: list[str],
) -> tuple[TriageOutput, bool]:
    allowed = {lbl.lower(): lbl for lbl in available_labels}
    valid_labels = [allowed[lbl.lower()] for lbl in output.labels if lbl.lower() in allowed]

    passes_confidence = output.confidence >= CONFIDENCE_THRESHOLD
    cleaned = output.model_copy(
        update={
            "labels": valid_labels if passes_confidence else [],
            "summary": redact_secrets(output.summary),
            "reply_comment": redact_secrets(output.reply_comment),
        }
    )
    return cleaned, passes_confidence


# Filter review output: redact secrets and drop inline comments if confidence is below gate.
def validate_review_output(output: ReviewOutput) -> tuple[ReviewOutput, bool]:
    passes_confidence = output.confidence >= CONFIDENCE_THRESHOLD
    cleaned_findings = []
    if passes_confidence:
        for f in output.findings:
            cleaned_findings.append(
                f.model_copy(
                    update={
                        "message": redact_secrets(f.message),
                        "suggestion": redact_secrets(f.suggestion) if f.suggestion else None,
                    }
                )
            )

    cleaned = output.model_copy(
        update={
            "summary": redact_secrets(output.summary),
            "findings": cleaned_findings,
        }
    )
    return cleaned, passes_confidence
