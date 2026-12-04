"""Corpus ingestion: chunk every file and persist the BM25 index."""

import os
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np
from pydantic import BaseModel
from tqdm import tqdm

from .bm25 import BM25Index
from .chunking import SUPPORTED_EXTENSIONS, chunk_file
from .errors import RagError
from .models import Chunk
from .store import INDEX_VERSION, ChunkTable, IndexMeta, save_index
from .textio import read_text
from .tokenizer import tokenize, tokenize_path

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75
PATH_WEIGHT = 2
CONTEXT_WEIGHT = 2


class IndexStats(BaseModel):
    """Summary of an indexing run."""

    files: int
    chunks: int
    terms: int
    seconds: float


def collect_files(raw_dir: Path) -> List[Path]:
    """List the indexable files below a directory.

    Hidden directories are skipped.

    Args:
        raw_dir: Corpus root.

    Returns:
        Sorted paths of the Python, Markdown and text files.

    Raises:
        RagError: If the directory does not exist.
    """
    if not raw_dir.is_dir():
        raise RagError(f"corpus directory not found: '{raw_dir}'")
    found: List[Path] = []
    for root, dirs, names in os.walk(raw_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                found.append(Path(root) / name)
    return found


def corpus_path(path: Path, project_root: Path) -> str:
    """Express a corpus file as a path relative to the project root.

    Args:
        path: File below the corpus root.
        project_root: Directory the stored paths are relative to.

    Returns:
        The path with forward slashes, e.g. data/raw/vllm-0.10.1/...
    """
    relative = os.path.relpath(path.resolve(), project_root.resolve())
    return Path(relative).as_posix()


def indexed_terms(
    chunk: Chunk, text: str, path_terms: List[str]
) -> List[str]:
    """Build the list of index terms of one chunk.

    Args:
        chunk: The chunk.
        text: Full text of the file the chunk belongs to.
        path_terms: Terms of the file path.

    Returns:
        Terms of the chunk text, plus weighted path and context terms.
    """
    body = text[chunk.first_character_index:chunk.last_character_index]
    terms = tokenize(body)
    terms.extend(path_terms * PATH_WEIGHT)
    if chunk.context:
        terms.extend(tokenize(chunk.context) * CONTEXT_WEIGHT)
    return terms


def build_corpus_index(
    raw_dir: Path,
    index_dir: Path,
    project_root: Path,
    max_chunk_size: int,
    pack_size: Optional[int] = None,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
    progress: Callable[..., Any] = tqdm,
) -> IndexStats:
    """Chunk the corpus, build a BM25 index and save it.

    Args:
        raw_dir: Corpus root.
        index_dir: Where the index is written.
        project_root: Directory stored file paths are relative to.
        max_chunk_size: Maximum chunk length in characters.
        pack_size: Length up to which small units are merged.
        k1: BM25 term frequency saturation.
        b: BM25 length normalisation.
        progress: Progress bar factory, tqdm by default.

    Returns:
        Statistics about the run.

    Raises:
        RagError: If the corpus has no indexable file or I/O fails.
    """
    started = time.time()
    files = collect_files(raw_dir)
    if not files:
        raise RagError(f"no .py, .md or .txt file found in '{raw_dir}'")
    effective_pack = max_chunk_size if pack_size is None else pack_size
    names: List[str] = []
    documents: List[List[str]] = []
    file_ids: List[int] = []
    starts: List[int] = []
    ends: List[int] = []
    for path in progress(files, desc="Chunking", unit="file"):
        name = corpus_path(path, project_root)
        text = read_text(path)
        chunks = chunk_file(name, text, max_chunk_size, effective_pack)
        if not chunks:
            continue
        file_id = len(names)
        names.append(name)
        path_terms = tokenize_path(os.path.relpath(path, raw_dir))
        for chunk in chunks:
            documents.append(indexed_terms(chunk, text, path_terms))
            file_ids.append(file_id)
            starts.append(chunk.first_character_index)
            ends.append(chunk.last_character_index)
    index = BM25Index.build(documents, k1=k1, b=b)
    table = ChunkTable(
        files=names,
        file_ids=np.asarray(file_ids, dtype=np.int32),
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
    )
    meta = IndexMeta(
        version=INDEX_VERSION,
        max_chunk_size=max_chunk_size,
        pack_size=effective_pack,
        k1=k1,
        b=b,
        num_files=len(names),
        num_chunks=len(documents),
        files=names,
    )
    save_index(index_dir, meta, table, index)
    return IndexStats(
        files=len(names),
        chunks=len(documents),
        terms=len(index.vocab),
        seconds=round(time.time() - started, 2),
    )
