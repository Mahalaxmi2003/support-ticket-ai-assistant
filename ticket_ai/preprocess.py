"""Text cleaning used before training and prediction."""

import re

_ORDER_RE = re.compile(r"#\d+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_SPACES_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case, replace order numbers with a token, drop punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _ORDER_RE.sub(" ordernum ", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    return _SPACES_RE.sub(" ", text).strip()
