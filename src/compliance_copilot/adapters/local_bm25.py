"""Pure-Python deterministic bilingual (EN/FR) sparse encoder using MurmurHash3_x86_32."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SPARSE_INDEX_MASK = 0x7FFFFFFF  # [0, 2**31 - 1)

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "shall",
        "she",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
    }
)

_FR_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ai",
        "ainsi",
        "alors",
        "apres",
        "au",
        "aucun",
        "aussi",
        "autre",
        "aux",
        "avec",
        "avoir",
        "car",
        "ce",
        "ceci",
        "cela",
        "ces",
        "cet",
        "cette",
        "ceux",
        "chaque",
        "comme",
        "comment",
        "d",
        "dans",
        "de",
        "des",
        "doit",
        "donc",
        "dont",
        "du",
        "elle",
        "elles",
        "en",
        "encore",
        "entre",
        "est",
        "et",
        "etaient",
        "etait",
        "ete",
        "etre",
        "eux",
        "fait",
        "faut",
        "il",
        "ils",
        "je",
        "l",
        "la",
        "le",
        "les",
        "leur",
        "leurs",
        "lors",
        "lui",
        "ma",
        "mais",
        "me",
        "meme",
        "mes",
        "moi",
        "mon",
        "ne",
        "ni",
        "nos",
        "notre",
        "nous",
        "on",
        "ont",
        "ou",
        "par",
        "parce",
        "pas",
        "peut",
        "plus",
        "pour",
        "pourquoi",
        "qu",
        "quand",
        "que",
        "quel",
        "quelle",
        "quelles",
        "quels",
        "qui",
        "quoi",
        "sa",
        "sans",
        "se",
        "sera",
        "ses",
        "si",
        "sien",
        "son",
        "sont",
        "sous",
        "sur",
        "ta",
        "tandis",
        "te",
        "tes",
        "toi",
        "ton",
        "tous",
        "tout",
        "toute",
        "toutes",
        "tres",
        "tu",
        "un",
        "une",
        "vos",
        "votre",
        "vous",
        "y",
    }
)

DEFAULT_STOPWORDS: frozenset[str] = _EN_STOPWORDS | _FR_STOPWORDS


def murmurhash3_x86_32(key: bytes, seed: int = 0) -> int:
    """Pure-Python deterministic MurmurHash3_x86_32."""
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    length = len(key)
    h1 = seed & 0xFFFFFFFF
    nblocks = length // 4

    for block_idx in range(nblocks):
        offset = block_idx * 4
        k1 = (
            key[offset]
            | (key[offset + 1] << 8)
            | (key[offset + 2] << 16)
            | (key[offset + 3] << 24)
        )
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF

        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF

    tail_index = nblocks * 4
    k1 = 0
    tail_size = length & 3
    if tail_size >= 3:
        k1 ^= key[tail_index + 2] << 16
    if tail_size >= 2:
        k1 ^= key[tail_index + 1] << 8
    if tail_size >= 1:
        k1 ^= key[tail_index]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1

    h1 ^= length
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & 0xFFFFFFFF
    h1 ^= h1 >> 16
    return h1


def fold_and_tokenize(text: str, stopwords: frozenset[str] = DEFAULT_STOPWORDS) -> list[str]:
    """Fold Unicode accents, lowercase, tokenize, and filter EN/FR stopwords."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    raw_tokens = _TOKEN_RE.findall(ascii_folded)
    return [tok for tok in raw_tokens if tok not in stopwords and len(tok) > 1]


class MurmurSparseEncoder:
    """Deterministic sublinear-TF sparse encoder mapping tokens to [0, 2**31 - 1)."""

    def __init__(
        self,
        seed: int = 0,
        stopwords: frozenset[str] = DEFAULT_STOPWORDS,
    ) -> None:
        self._seed = seed
        self._stopwords = stopwords

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        tokens = fold_and_tokenize(text, stopwords=self._stopwords)
        if not tokens:
            return [], []

        index_tf: Counter[int] = Counter()
        for token in tokens:
            bucket = murmurhash3_x86_32(token.encode("utf-8"), seed=self._seed) & _SPARSE_INDEX_MASK
            index_tf[bucket] += 1

        sorted_items = sorted(index_tf.items(), key=lambda kv: kv[0])
        indices = [idx for idx, _ in sorted_items]
        values = [1.0 + math.log(tf) for _, tf in sorted_items]
        return indices, values

    def encode_batch(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        return [self.encode(t) for t in texts]
