"""Tokenisation shared by indexing and querying.

Identifiers are kept whole and also split into their parts so that a
question can match either a verbatim identifier or a paraphrase.
"""

import re
from functools import lru_cache
from typing import List, Tuple

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had
    has have how i if in into is it its of on or such than that the their
    then there these they this those to was were what when where which who
    whom why will with would you your about also any each other some used
    use using""".split()
)


def stem(word: str) -> str:
    """Strip common English suffixes and a final e, lightly.

    Args:
        word: Lower-case alphabetic word.

    Returns:
        The stemmed word, or the word itself when nothing applies.
    """
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("xes"):
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("s"):
        word = word[:-1]
    if word.endswith("ing") and len(word) - 3 >= 4:
        word = word[:-3]
    elif word.endswith("ed") and len(word) - 2 >= 3:
        word = word[:-2]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


@lru_cache(maxsize=1 << 19)
def split_word(word: str) -> Tuple[str, ...]:
    """Turn one identifier-like word into index terms.

    Args:
        word: A word matched by WORD_RE.

    Returns:
        The whole lower-cased identifier when it is compound, followed by
        its stemmed parts; stop words are dropped, and so are parts under
        three letters unless the identifier uses underscores.
    """
    core = word.strip("_")
    if not core:
        return ()
    parts: List[str] = []
    for piece in core.split("_"):
        if piece:
            parts.extend(CAMEL_RE.findall(piece))
    lowered = core.lower()
    if len(parts) <= 1:
        too_short = len(lowered) < 2 and not lowered.isdigit()
        if lowered in STOPWORDS or too_short:
            return ()
        return (stem(lowered),)
    terms: List[str] = [lowered]
    shortest = 2 if "_" in core else 3
    for part in parts:
        low = part.lower()
        if len(low) < shortest or low in STOPWORDS:
            continue
        terms.append(stem(low))
    return tuple(terms)


def tokenize(text: str) -> List[str]:
    """Split free text or source code into index terms.

    Args:
        text: Text to tokenise.

    Returns:
        The list of terms, in order of appearance, with repetitions.
    """
    terms: List[str] = []
    for match in WORD_RE.findall(text):
        terms.extend(split_word(match))
    return terms


def tokenize_path(path: str) -> List[str]:
    """Tokenise a file path, ignoring purely numeric segments.

    Args:
        path: Path relative to the corpus root.

    Returns:
        The terms found in the path.
    """
    return [term for term in tokenize(path) if not term.isdigit()]


def query_terms(query: str) -> List[str]:
    """Tokenise a question, removing duplicate terms.

    Args:
        query: User question.

    Returns:
        Unique terms in order of first appearance.
    """
    seen = set()
    unique: List[str] = []
    for term in tokenize(query):
        if term not in seen:
            seen.add(term)
            unique.append(term)
    return unique
