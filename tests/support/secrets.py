"""Construct non-functional high-risk-shaped values only at test runtime."""


def high_risk_test_token() -> str:
    """Return a provider-shaped value that cannot authenticate anywhere."""
    return "".join(("s", "k", "-", "unit", "-", "only", "-", "x" * 24))
