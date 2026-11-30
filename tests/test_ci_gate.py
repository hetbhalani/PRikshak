import hashlib
import hmac
import json
from pathlib import Path

from app.agents.guardrails import (
    ReviewFinding,
    ReviewOutput,
    TriageOutput,
    redact_secrets,
    validate_review_output,
    validate_triage_output,
)
from app.agents.review_agent import _extract_valid_diff_lines
from app.indexing.chunker import chunk_python_file
from app.indexing.search import _reciprocal_rank_fusion
from app.main import classify_event
from app.security import verify_github_signature


# Verify constant-time HMAC-SHA256 webhook signature checks.
def test_webhook_signature_verification():
    secret = "test-webhook-secret"
    body = b'{"action":"opened"}'
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()

    assert verify_github_signature(body, f"sha256={digest}", secret) is True
    assert verify_github_signature(body, "sha256=wrong", secret) is False
    assert verify_github_signature(body, None, secret) is False
    assert verify_github_signature(body, f"sha1={digest}", secret) is False


# Verify deterministic event routing for supported and ignored GitHub events.
def test_event_classification():
    assert classify_event("issues", {"action": "opened"}) == "triage"
    assert classify_event("pull_request", {"action": "synchronize"}) == "review"
    assert classify_event("push", {"ref": "refs/heads/main"}) == "index"
    assert classify_event("installation", {"action": "created"}) == "install"
    assert classify_event("star", {"action": "created"}) is None


# Verify secret redaction strips tokens and API keys across common formats.
def test_secret_redaction():
    text = (
        "gh=ghp_123456789012345678901234567890 "
        "gem=AIzaSyDummyKey1234567890123456789012345 "
        "oai=sk-1234567890123456789012345 "
        "auth=Bearer supersecrettoken123"
    )
    redacted = redact_secrets(text)
    assert "ghp_" not in redacted
    assert "AIza" not in redacted
    assert "sk-" not in redacted
    assert "supersecrettoken123" not in redacted
    assert redacted.count("[REDACTED]") == 4


# Verify triage guardrails reject hallucinated labels and gate low-confidence outputs.
def test_triage_guardrails():
    raw = TriageOutput(
        labels=["bug", "admin-approved", "pwned"],
        severity="high",
        duplicate_of=None,
        missing_info=["Python version"],
        summary="Crash on empty input",
        reply_comment="Token ghp_123456789012345678901234567890 leaked",
        confidence=0.88,
    )
    cleaned, passes = validate_triage_output(raw, ["bug", "enhancement"])
    assert passes is True
    assert cleaned.labels == ["bug"]
    assert "ghp_" not in cleaned.reply_comment

    low_conf, passes_low = validate_triage_output(
        raw.model_copy(update={"confidence": 0.45}),
        ["bug"],
    )
    assert passes_low is False
    assert low_conf.labels == []


# Verify review guardrails redact secrets and withhold low-confidence inline findings.
def test_review_guardrails():
    finding = ReviewFinding(
        path="app/main.py",
        line=10,
        severity="critical",
        message="Leaked key sk-1234567890123456789012345",
        suggestion="Use os.getenv('API_KEY')",
    )
    review = ReviewOutput(summary="Found secret", findings=[finding], confidence=0.9)
    cleaned, passes = validate_review_output(review)
    assert passes is True
    assert len(cleaned.findings) == 1
    assert "sk-" not in cleaned.findings[0].message

    low_cleaned, low_passes = validate_review_output(
        review.model_copy(update={"confidence": 0.3})
    )
    assert low_passes is False
    assert low_cleaned.findings == []


# Verify tree-sitter AST chunker extracts functions, classes, and module fallback.
def test_ast_chunker():
    code = (
        "@decorator\n"
        "def alpha():\n"
        "    return 1\n\n"
        "class Beta:\n"
        "    def method(self):\n"
        "        return 2\n"
    )
    chunks = chunk_python_file("sample.py", code)
    assert len(chunks) == 2
    assert chunks[0]["symbol_name"] == "alpha"
    assert chunks[0]["chunk_type"] == "function"
    assert chunks[0]["start_line"] == 1
    assert chunks[1]["symbol_name"] == "Beta"
    assert chunks[1]["chunk_type"] == "class"

    module_chunks = chunk_python_file("const.py", "TIMEOUT = 30\n")
    assert len(module_chunks) == 1
    assert module_chunks[0]["chunk_type"] == "module"


# Verify Reciprocal Rank Fusion ranks chunks appearing in both lists highest.
def test_reciprocal_rank_fusion():
    bm25 = [(10, 5.0), (20, 3.0), (30, 1.0)]
    vec = [(20, 0.9), (40, 0.8), (10, 0.7)]
    fused = _reciprocal_rank_fusion(bm25, vec, k=60)
    assert set(fused[:2]) == {10, 20}


# Verify diff line parser maps commentable new-file line numbers accurately.
def test_diff_line_mapper():
    diff = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -10,2 +10,4 @@\n"
        " def div(a, b):\n"
        "+    if b == 0:\n"
        "+        return 0\n"
        "     return a / b\n"
    )
    valid = _extract_valid_diff_lines(diff)
    assert "calc.py" in valid
    assert {11, 12}.issubset(valid["calc.py"])


# Verify the 40-case eval dataset stays well-formed.
def test_eval_dataset_schema():
    dataset_path = Path(__file__).resolve().parent.parent / "evals" / "dataset.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(data["issues"]) == 20
    assert len(data["prs"]) == 20
    assert all("title" in item and "expected_labels" in item for item in data["issues"])
    assert all("diff" in item and "expect_findings" in item for item in data["prs"])
