"""Persistence of the index under data/processed/."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ValidationError

from .bm25 import BM25Index
from .errors import RagError

INDEX_VERSION = 1
META_FILE = "meta.json"
VOCAB_FILE = "vocab.json"
ARRAYS_FILE = "index.npz"


class IndexMeta(BaseModel):
    """Description of a persisted index."""

    version: int
    max_chunk_size: int
    pack_size: int
    k1: float
    b: float
    num_files: int
    num_chunks: int
    files: List[str]


class ChunkTable(BaseModel, arbitrary_types_allowed=True):
    """Locations of the indexed chunks, aligned with index documents."""

    files: List[str]
    file_ids: npt.NDArray[np.int32]
    starts: npt.NDArray[np.int64]
    ends: npt.NDArray[np.int64]


def save_index(
    index_dir: Path,
    meta: IndexMeta,
    table: ChunkTable,
    index: BM25Index,
) -> None:
    """Write an index to disk.

    Args:
        index_dir: Destination directory, created when missing.
        meta: Index description.
        table: Chunk locations.
        index: BM25 index.

    Raises:
        RagError: If the files cannot be written.
    """
    try:
        index_dir.mkdir(parents=True, exist_ok=True)
        with open(index_dir / META_FILE, "w", encoding="utf-8") as handle:
            handle.write(meta.model_dump_json(indent=2))
        with open(index_dir / VOCAB_FILE, "w", encoding="utf-8") as handle:
            json.dump(index.vocab, handle, ensure_ascii=False)
        with open(index_dir / ARRAYS_FILE, "wb") as binary:
            np.savez(
                binary,
                file_ids=table.file_ids,
                starts=table.starts,
                ends=table.ends,
                indptr=index.indptr,
                doc_ids=index.doc_ids,
                weights=index.weights,
            )
    except OSError as error:
        raise RagError(
            f"cannot write index in '{index_dir}': {error.strerror}"
        ) from error


def load_index(index_dir: Path) -> "tuple[IndexMeta, ChunkTable, BM25Index]":
    """Read an index from disk.

    Args:
        index_dir: Directory written by save_index.

    Returns:
        The index description, the chunk table and the BM25 index.

    Raises:
        RagError: If the index is missing, corrupt or outdated.
    """
    meta_path = index_dir / META_FILE
    if not meta_path.is_file():
        raise RagError(
            f"no index found in '{index_dir}'; run the 'index' command first"
        )
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = IndexMeta.model_validate_json(handle.read())
        if meta.version != INDEX_VERSION:
            raise RagError("index format is outdated; run 'index' again")
        with open(index_dir / VOCAB_FILE, "r", encoding="utf-8") as handle:
            vocab: Dict[str, int] = json.load(handle)
        with np.load(index_dir / ARRAYS_FILE, allow_pickle=False) as arrays:
            table = ChunkTable(
                files=meta.files,
                file_ids=arrays["file_ids"],
                starts=arrays["starts"],
                ends=arrays["ends"],
            )
            index = BM25Index(
                vocab,
                arrays["indptr"],
                arrays["doc_ids"],
                arrays["weights"],
                meta.num_chunks,
            )
    except (OSError, ValueError, KeyError, ValidationError) as error:
        raise RagError(
            f"index in '{index_dir}' is corrupt ({error}); run 'index' again"
        ) from error
    return meta, table, index
