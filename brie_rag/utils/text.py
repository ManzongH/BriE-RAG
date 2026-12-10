from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable, List, TYPE_CHECKING

if TYPE_CHECKING:
    from brie_rag.schemas import DocType


WORD_PATTERN = re.compile(r"[^\W_]+(?:[._'’-][^\W_]+)*", re.UNICODE)
CANONICAL_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
POSSESSIVE_PATTERN = re.compile(r"(?i)\b([^\W_]+)(?:['’]s|s['’])\b", re.UNICODE)
PHRASE_JOINERS = {
    "a", "an", "and", "de", "del", "der", "di", "du", "el", "la", "le", "of", "the", "van", "von",
}
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "their", "there", "which", "where",
    "when", "have", "has", "been", "were", "will", "would", "could", "should", "about", "over", "under",
    "through", "while", "using", "used", "than", "then", "also", "such", "each", "many", "more", "less",
    "very", "into", "onto", "after", "before", "between", "because", "during", "across", "toward",
    "of", "in", "on", "at", "to", "by",
}
PERSON_QUERY_HINTS = {
    "father", "mother", "husband", "wife", "brother", "sister", "son", "daughter", "stepmother", "stepfather",
    "grandfather", "grandmother", "director", "composer", "performer", "actor", "actress", "author", "producer",
    "singer", "writer", "coach", "president", "king", "queen",
}
NON_PERSON_TITLE_HINTS = {
    "film", "album", "song", "episode", "season", "river", "county", "church", "party", "battle", "university",
    "school", "stadium", "company", "records", "magazine", "airport", "station", "municipality",
}
LOW_SIGNAL_TITLE_TERMS = {
    "place", "date", "birth", "death", "burial", "nationality", "occupation", "profession", "education",
    "alma", "mater", "country", "origin", "residence", "employer", "work", "works", "member", "position",
    "spouse", "husband", "wife", "father", "mother", "parent", "parents", "grandfather", "grandmother",
    "son", "daughter", "director", "composer", "performer", "actor", "actress", "author", "producer",
    "singer", "writer", "coach", "president", "king", "queen", "genre", "language",
}
QUESTION_WORDS = {
    "who", "what", "where", "when", "which", "how", "whom", "whose",
}
LOCATION_HINTS = {
    "river", "county", "city", "town", "village", "state", "country", "nation", "province", "region",
    "mountain", "lake", "ocean", "sea", "island", "continent", "district", "municipality", "territory",
}
ORGANIZATION_HINTS = {
    "company", "corporation", "university", "school", "college", "institute", "organization", "association",
    "party", "government", "agency", "department", "ministry", "committee", "council", "foundation",
    "records", "magazine", "newspaper", "journal", "studio", "network", "channel",
}
CREATIVE_WORK_HINTS = {
    "film", "movie", "album", "song", "book", "novel", "play", "opera", "symphony", "painting",
    "episode", "season", "series", "show", "documentary", "poem", "story", "article",
}
EVENT_HINTS = {
    "battle", "war", "conference", "summit", "festival", "ceremony", "election", "revolution",
    "championship", "tournament", "competition", "campaign", "expedition", "mission",
}
TARGET_QUERY_HINTS = {
    "person": PERSON_QUERY_HINTS,
    "location": {"where", "place", "located", "city", "country", "region"},
    "organization": {"company", "university", "organization", "institution", "founded"},
    "creative_work": {"film", "album", "song", "book", "written", "directed", "composed"},
    "event": {"battle", "war", "when", "occurred", "happened", "took place"},
}


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _normalize_possessives(text: str) -> str:
    normalized = _normalize_unicode(text)
    return POSSESSIVE_PATTERN.sub(r"\1", normalized)


def _is_title_token(token: str) -> bool:
    cleaned = token.strip("._'’-")
    if not cleaned:
        return False
    first_char = next((char for char in cleaned if char.isalnum()), "")
    if not first_char:
        return False
    return first_char.isupper() or cleaned.isupper()


def _extract_phrase_hits(text: str) -> List[str]:
    tokens = tokenize_words(text)
    phrases: List[str] = []
    current: List[str] = []

    def flush() -> None:
        title_like = sum(1 for token in current if _is_title_token(token))
        if title_like >= 2:
            phrases.append(" ".join(current))

    for idx, token in enumerate(tokens):
        if _is_title_token(token):
            current.append(token)
            continue

        token_norm = canonicalize_for_match(token)
        next_is_title = idx + 1 < len(tokens) and _is_title_token(tokens[idx + 1])
        if current and token_norm in PHRASE_JOINERS and next_is_title:
            current.append(token)
            continue

        flush()
        current = []

    flush()
    return phrases


def normalize_text(text: str) -> str:
    return " ".join(_normalize_possessives(text).casefold().split())


def canonicalize_for_match(text: str) -> str:
    folded = _strip_accents(_normalize_possessives(text)).casefold()
    tokens = CANONICAL_PATTERN.findall(folded)
    return " ".join(tokens)


def tokenize_words(text: str) -> List[str]:
    return WORD_PATTERN.findall(_normalize_unicode(text))


def tokenize_lexical_words(text: str) -> List[str]:
    return WORD_PATTERN.findall(_normalize_unicode(text))


def query_requests_person_doc(text: str) -> bool:
    norm = canonicalize_for_match(text)
    tokens = set(norm.split())
    return any(token in tokens for token in PERSON_QUERY_HINTS)


def looks_like_person_title(title: str) -> bool:
    norm = canonicalize_for_match(title)
    if not norm:
        return False
    tokens = norm.split()
    if not 1 <= len(tokens) <= 6:
        return False
    if any(token in NON_PERSON_TITLE_HINTS for token in tokens):
        return False
    if len(tokens) == 1 and len(tokens[0]) < 7:
        return False
    return True


def looks_like_person_document(title: str, text: str) -> bool:
    if not looks_like_person_title(title):
        return False
    head = canonicalize_for_match((text or "")[:400])
    if not head:
        return False
    if " born " in f" {head} ":
        return True
    biography_markers = (" was a ", " was an ", " is a ", " is an ")
    media_markers = (" film ", " album ", " song ", " episode ", " band ", " television ", " series ")
    if any(marker in f" {head} " for marker in biography_markers):
        return not any(marker in f" {head} " for marker in media_markers)
    return False


def is_low_signal_title(title: str) -> bool:
    tokens = canonicalize_for_match(title).split()
    if not tokens:
        return True
    informative_tokens = [token for token in tokens if token not in STOPWORDS]
    if not informative_tokens:
        return True
    return all(token in LOW_SIGNAL_TITLE_TERMS for token in informative_tokens)


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def extract_lexical_terms(text: str, min_token_length: int = 2) -> List[str]:
    terms: List[str] = []
    for token in tokenize_lexical_words(text or ""):
        norm = _strip_accents(normalize_text(token))
        if len(norm) < min_token_length:
            continue
        if norm in STOPWORDS:
            continue
        terms.append(norm)
    return terms


def extract_candidate_terms(text: str, min_token_length: int, max_terms: int) -> List[str]:
    phrase_hits = _extract_phrase_hits(text or "")
    token_counts = Counter(tokenize_words(text))
    tokens = []
    for token, _ in token_counts.most_common():
        norm = normalize_text(token)
        if len(norm) < min_token_length:
            continue
        if norm in STOPWORDS:
            continue
        if canonicalize_for_match(token) in QUESTION_WORDS:
            continue
        if not any(char.isupper() for char in token):
            continue
        tokens.append(token)
    merged = unique_preserve_order([*phrase_hits, *tokens])
    return merged[:max_terms]


def classify_document_type(title: str, text_head: str = "") -> "DocType":
    from brie_rag.schemas import DocType

    title_lower = title.lower()
    text_lower = text_head[:500].lower()
    combined = f"{title_lower} {text_lower}"

    if looks_like_person_title(title) or looks_like_person_document(title, text_head):
        return DocType.PERSON

    for hint in CREATIVE_WORK_HINTS:
        if hint in title_lower:
            return DocType.CREATIVE_WORK

    for hint in LOCATION_HINTS:
        if hint in title_lower:
            return DocType.LOCATION

    for hint in ORGANIZATION_HINTS:
        if hint in title_lower:
            return DocType.ORGANIZATION

    for hint in EVENT_HINTS:
        if hint in title_lower:
            return DocType.EVENT

    biography_markers = (" was a ", " was an ", " is a ", " is an ")
    if any(marker in combined for marker in biography_markers):
        return DocType.PERSON

    return DocType.GENERIC


def detect_query_target_types(query: str) -> List["DocType"]:
    from brie_rag.schemas import DocType

    query_lower = query.lower()
    detected = []

    for type_name, hints in TARGET_QUERY_HINTS.items():
        if any(hint in query_lower for hint in hints):
            if type_name == "person":
                detected.append(DocType.PERSON)
            elif type_name == "location":
                detected.append(DocType.LOCATION)
            elif type_name == "organization":
                detected.append(DocType.ORGANIZATION)
            elif type_name == "creative_work":
                detected.append(DocType.CREATIVE_WORK)
            elif type_name == "event":
                detected.append(DocType.EVENT)

    if not detected:
        detected.append(DocType.GENERIC)

    return detected
