"""Query-time search over a persisted index."""

from pathlib import Path
from typing import List, Sequence

from .bm25 import BM25Index
from .models import MinimalSource
from .store import ChunkTable, IndexMeta, load_index
from .tokenizer import query_terms


class Retriever:
    """Return the most relevant corpus locations for a question."""

    def __init__(
        self, meta: IndexMeta, table: ChunkTable, index: BM25Index
    ) -> None:
        """Wrap a loaded index.

        Args:
            meta: Index description.
            table: Chunk locations.
            index: BM25 index.
        """
        self.meta = meta
        self.table = table
        self.index = index

    @classmethod
    def load(cls, index_dir: Path) -> "Retriever":
        """Load a retriever from an index directory.

        Args:
            index_dir: Directory written by the index command.

        Returns:
            The retriever.
        """
        meta, table, index = load_index(index_dir)
        return cls(meta, table, index)

    def source_of(self, doc_id: int) -> MinimalSource:
        """Return the corpus location of an indexed chunk.

        Args:
            doc_id: Chunk identifier inside the index.

        Returns:
            The file path and character range of the chunk.
        """
        return MinimalSource(
            file_path=self.table.files[int(self.table.file_ids[doc_id])],
            first_character_index=int(self.table.starts[doc_id]),
            last_character_index=int(self.table.ends[doc_id]),
        )

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Return the top-k sources for one question.

        Args:
            query: Question text.
            k: Number of sources wanted.

        Returns:
            Up to k sources, best first; empty when nothing matches.
        """
        terms = query_terms(query)
        if not terms:
            return []
        return [
            self.source_of(doc_id) for doc_id, _ in self.index.search(terms, k)
        ]

    def search_many(
        self, queries: Sequence[str], k: int
    ) -> List[List[MinimalSource]]:
        """Run search for several questions.

        Args:
            queries: Question texts.
            k: Number of sources wanted per question.

        Returns:
            One ranked list of sources per question.
        """
        return [self.search(query, k) for query in queries]
