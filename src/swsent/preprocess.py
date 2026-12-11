"""Text normalisation for noisy, code-mixed Swahili/Sheng/English tweets."""
from __future__ import annotations

import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+")
_USER = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_NUM = re.compile(r"\d+([.,]\d+)?")
_REPEAT = re.compile(r"(\w)\1{2,}")          # "sanaaaa" -> "sanaa"
_HTML_ARTIFACT = re.compile(r"\b(gt|lt|amp)+\b")  # "gtgt" left over from "&gt;&gt;"
_SPACE = re.compile(r"\s+")

# Common SMS-style spellings in Swahili Twitter -> standard forms.
_SLANG = {
    "cjawahi": "sijawahi",
    "cjui": "sijui",
    "cna": "sina",
    "c": "si",
    "xaxa": "sasa",
    "hv": "hivi",
    "hz": "hizi",
    "ww": "wewe",
    "mm": "mimi",
    "bt": "but",
    "nkt": "nkt",
}


def normalize(text: str) -> str:
    """Lowercase, mask URLs/users/numbers, squash repeats and expand common slang.

    Emoji are kept: they carry a lot of sentiment signal and the character
    n-gram features pick them up directly.
    """
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _URL.sub(" <url> ", text)
    text = _USER.sub(" <user> ", text)
    text = _HASHTAG.sub(r" \1 ", text)
    text = _HTML_ARTIFACT.sub(" ", text)
    text = _NUM.sub(" <num> ", text)
    text = _REPEAT.sub(r"\1\1", text)
    tokens = [_SLANG.get(tok, tok) for tok in text.split()]
    return _SPACE.sub(" ", " ".join(tokens)).strip()
