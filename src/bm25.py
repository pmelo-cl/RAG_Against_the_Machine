"""BM25 inverted index stored as flat numpy arrays."""

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int32]
FloatArray = npt.NDArray[np.float32]


class BM25Index:
    """Static BM25 index with precomputed per-posting weights."""

    def __init__(
        self,
        vocab: Dict[str, int],
        indptr: npt.NDArray[np.int64],
        doc_ids: IntArray,
        weights: FloatArray,
        num_docs: int,
    ) -> None:
        """Wrap already built index arrays.

        Args:
            vocab: Term to term id mapping.
            indptr: Start of each term's postings, length vocab + 1.
            doc_ids: Document ids of all postings, grouped by term.
            weights: BM25 weight of each posting.
            num_docs: Number of indexed documents.
        """
        self.vocab = vocab
        self.indptr = indptr
        self.doc_ids = doc_ids
        self.weights = weights
        self.num_docs = num_docs

    @classmethod
    def build(
        cls,
        documents: Sequence[Sequence[str]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> "BM25Index":
        """Build an index from tokenised documents.

        Args:
            documents: One list of terms per document.
            k1: Term frequency saturation parameter.
            b: Length normalisation parameter.

        Returns:
            The built index.
        """
        vocab: Dict[str, int] = {}
        term_ids: List[int] = []
        posting_docs: List[int] = []
        freqs: List[int] = []
        lengths = np.zeros(len(documents), dtype=np.float64)
        for doc_id, terms in enumerate(documents):
            lengths[doc_id] = len(terms)
            for term, freq in Counter(terms).items():
                term_id = vocab.setdefault(term, len(vocab))
                term_ids.append(term_id)
                posting_docs.append(doc_id)
                freqs.append(freq)
        term_arr = np.asarray(term_ids, dtype=np.int64)
        doc_arr = np.asarray(posting_docs, dtype=np.int32)
        freq_arr = np.asarray(freqs, dtype=np.float64)
        order = np.argsort(term_arr, kind="stable")
        term_arr, doc_arr, freq_arr = (
            term_arr[order], doc_arr[order], freq_arr[order],
        )
        doc_freq = np.bincount(term_arr, minlength=len(vocab))
        indptr = np.zeros(len(vocab) + 1, dtype=np.int64)
        np.cumsum(doc_freq, out=indptr[1:])
        num_docs = len(documents)
        average = float(lengths.mean()) if num_docs else 1.0
        idf = np.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        norm = k1 * (1.0 - b + b * lengths[doc_arr] / max(average, 1e-9))
        weights = idf[term_arr] * freq_arr * (k1 + 1.0) / (freq_arr + norm)
        weights32 = weights.astype(np.float32)
        return cls(vocab, indptr, doc_arr, weights32, num_docs)

    def scores(self, terms: Sequence[str]) -> FloatArray:
        """Compute the BM25 score of every document for a query.

        Args:
            terms: Query terms.

        Returns:
            An array with one score per document.
        """
        total = np.zeros(self.num_docs, dtype=np.float32)
        for term in terms:
            term_id = self.vocab.get(term)
            if term_id is None:
                continue
            begin = int(self.indptr[term_id])
            end = int(self.indptr[term_id + 1])
            total[self.doc_ids[begin:end]] += self.weights[begin:end]
        return total

    def search(
        self, terms: Sequence[str], k: int
    ) -> List[Tuple[int, float]]:
        """Return the k best documents for a query.

        Args:
            terms: Query terms.
            k: Number of documents wanted.

        Returns:
            Pairs of document id and score, best first; documents with a
            zero score are never returned.
        """
        if k <= 0 or self.num_docs == 0:
            return []
        scores = self.scores(terms)
        count = min(k, self.num_docs)
        if count < self.num_docs:
            candidates = np.argpartition(-scores, count - 1)[:count]
        else:
            candidates = np.arange(self.num_docs)
        order = np.lexsort((candidates, -scores[candidates]))
        ranked = candidates[order]
        return [
            (int(doc), float(scores[doc])) for doc in ranked if scores[doc] > 0
        ]

    @staticmethod
    def idf_of(num_docs: int, doc_freq: int) -> float:
        """Return the BM25 inverse document frequency of a term.

        Args:
            num_docs: Number of documents.
            doc_freq: Number of documents containing the term.

        Returns:
            The idf value.
        """
        return math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
