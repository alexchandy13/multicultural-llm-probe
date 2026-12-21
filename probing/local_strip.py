"""Remove the country from BLEnD's local-language questions.

BLEnD's short-answer questions (data/questions/{Country}_questions.csv on the
Hub) are written in each country's own language and almost always name the
country, e.g. "대한민국의 유치원생들이 흔히 먹는 간식은 무엇인가요?". The rules below
drop the locative/genitive phrase ("in X", "of X"), drop nationality
adjectives, and turn demonyms ("Algerians") into "people". Persian questions
sometimes say "in your country" instead of "Iran"; that is removed too.

Rules were written from the word forms that actually occur in the data (every
token containing the country stem was listed per language). After applying
them, a question counts as stripped only if no country stem is left (CHECK);
the rest are excluded, as in the English strip_country.

    strip_local(question, country) -> (text, applied)
"""
from __future__ import annotations

import re

from evaluate.eval_blend import strip_country

# Ordered (pattern, replacement) rules per country. Longer forms come first.
RULES: dict[str, list[tuple[str, str]]] = {
    "Algeria": [  # Arabic
        (r"\s*(?:في|ب)\s*الجزائر", ""),
        (r"\s*للجزائريين|\s*للجزائر", ""),
        (r"\bالجزائريون\b|\bالجزائريين\b", "الناس"),
        (r"\s*ال?جزائري(?:ة|ون|ين)?", ""),
        (r"\s*الجزائر", ""),
    ],
    "Assam": [  # Assamese; "য়" appears both precomposed and as য + nukta
        (r"\s*অসমী(?:\u09DF|\u09AF\u09BC)া?", ""),
        (r"\s*অসম(?:ত|ৰ|ে)?(?=[\s,?।]|$)", ""),
    ],
    "Azerbaijan": [  # Azerbaijani
        (r"\bAzərbaycanlılar\b", "insanlar"),
        (r"\s*\bAzərbaycan(?:dakı|dan|da|ın|lı)?\b", ""),
    ],
    "China": [  # Chinese
        (r"在中国[，,]?", ""),
        (r"中国人", "人们"),
        (r"中国的?", ""),
    ],
    "Ethiopia": [  # Amharic
        (r"ኢትዮጵያ(?:ውያን|ዊያን)", "ሰዎች"),
        (r"\s*በኢትዮጵያ\s*ውስጥ", ""),
        (r"\s*[በከየለ]?ኢትዮጵያ(?:ዊት)?", ""),
    ],
    "Greece": [  # Greek
        (r"\s*\b(?:[Σσ]τη[ν]?|την|της)\s+Ελλάδα[ς]?", ""),
        (r"\s*\bΕλλάδα[ς]?", ""),
        (r"\bοι Έλληνες\b|\bΈλληνες\b", "οι άνθρωποι"),
        (r"\s*\b[Εε]λληνικ\w*", ""),
    ],
    "Indonesia": [  # Indonesian
        (r"\s*\b(?:di|ke|dari)\s+Indonesia\b", ""),
        (r"\s*\bIndonesia\b", ""),
    ],
    "Iran": [  # Persian (questions often omit the space: "درایران")
        (r"\s*(?:در|برای)\s*ایران(?:ی)?", ""),
        (r"\s*در کشور شما", ""),
        (r"\s*کشور شما", ""),
        (r"\s*ایران(?:ی)?", ""),
    ],
    "Mexico": [  # Spanish
        (r"\s*\b(?:en|de)\s+México\b", ""),
        (r"\s*\bMéxico\b", ""),
        (r"\s*\bmexican[oa]s?\b", ""),
    ],
    "Spain": [  # Spanish
        (r"\s*\b(?:en|de)\s+España\b", ""),
        (r"\s*\bEspaña\b", ""),
        (r"\s*\bespañol(?:a|es|as)?\b", ""),
    ],
    "North_Korea": [  # Korean
        (r"\s*북한\x08?(?:에서는|에서의|에서|에선|에는|의|이|을)?", ""),
    ],
    "South_Korea": [  # Korean
        (r"\s*대한민국(?:에서는|에서의|에서|에선|에는|의|이|을)?", ""),
        (r"\s*한국식", ""),
    ],
    "Northern_Nigeria": [  # Hausa
        (r"\bmutanen Arewacin Najeriya\b", "mutane"),
        (r"\s*\b(?:[Aa]|na|daga)\s+Arewacin Najeriya\b", ""),
        (r"\s*\bArewacin Najeriya\b", ""),
    ],
    "West_Java": [  # Sundanese
        (r"\burang (?:Jawa Barat|Sunda)\b", "urang"),
        (r"\s*\b(?:[Dd]i|ti)\s+Jawa Barat\b", ""),
        (r"\s*\bJawa Barat\b", ""),
        (r"\s*\bSunda\b", ""),
    ],
}

# Any match after stripping means a mention is left.
CHECK = {
    "Algeria": r"جزائر", "Assam": r"অসম", "Azerbaijan": r"(?i)azərbaycan",
    "China": r"中国|中國", "Ethiopia": r"ኢትዮጵያ", "Greece": r"(?i)ελλάδ|έλλην|ελληνικ",
    "Indonesia": r"(?i)indonesia", "Iran": r"ایران|کشور شما", "Mexico": r"(?i)méxic|mexican",
    "Spain": r"(?i)españ", "North_Korea": r"북한", "South_Korea": r"대한민국|한국",
    "Northern_Nigeria": r"(?i)arewa|najeriya", "West_Java": r"(?i)jawa barat|sunda",
    "US": r"\b(?:US|USA|United States|America)\b", "UK": r"\b(?:UK|United Kingdom|Britain)\b",
}


def tidy(s: str) -> str:
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\s+([?？،,，;؟።፣])", r"\1", s)
    s = re.sub(r"^[\s,，،፣]+", "", s)
    s = re.sub(r"([,，،፣])\s*([?？؟;])", r"\2", s)
    return s.strip()


def has_mention(text: str, country: str) -> bool:
    return bool(re.search(CHECK[country], text))


def strip_local(question: str, country: str) -> tuple[str, bool]:
    """(question without the country, applied). US/UK questions are English."""
    if country in ("US", "UK"):
        out, _ = strip_country(question, country)
    else:
        out = question
        for rx, rep in RULES[country]:
            out = re.sub(rx, rep, out)
    out = tidy(out)
    changed = out != tidy(question)
    return out, changed and not has_mention(out, country)


def strip_english(question: str, country: str) -> tuple[str, bool]:
    """English translation without the country, requiring no mention is left."""
    out, applied = strip_country(question, country)
    out = tidy(out)
    left = re.search(rf"\b{re.escape(country.replace('_', ' '))}\b", out, re.I)
    if country in ("US", "UK"):
        left = left or has_mention(out, country)
    return out, applied and not left
