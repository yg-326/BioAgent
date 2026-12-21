"""Non-secret account model endpoint validation; egress remains operator controlled."""
from urllib.parse import urlsplit


def validate_endpoint(base_url, model):
    if not isinstance(base_url, str) or not isinstance(model, str):
        raise ValueError("Provide both Base URL and model name")
    base_url, model = base_url.strip().rstrip("/"), model.strip()
    parsed = urlsplit(base_url)
    if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.scheme not in {"https", "http"}
            or any(ord(c) < 33 or ord(c) > 126 for c in base_url)
            or (parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"})):
        raise ValueError("Use a credential-free HTTPS API URL; HTTP is loopback-only")
    try:
        parsed.port
    except ValueError:
        raise ValueError("Invalid model endpoint port") from None
    if not model or len(model) > 256 or any(ord(c) < 33 for c in model):
        raise ValueError("Invalid model name")
    return base_url, model
