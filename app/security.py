import hashlib
import hmac


# Verify GitHub's X-Hub-Signature-256 HMAC header in constant time.
def verify_github_signature(body: bytes, signature_header: str | None, secret: str) -> bool:
    if not secret or not signature_header:
        return False

    if not signature_header.startswith("sha256="):
        return False

    expected_digest = hmac.new(
        key=secret.encode("utf-8"),
        msg=body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    expected_signature = f"sha256={expected_digest}"

    return hmac.compare_digest(expected_signature, signature_header)
