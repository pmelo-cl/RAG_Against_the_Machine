"""Answer generation for retrieved sources."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

from tqdm import tqdm

from .errors import RagError
from .generator import Passage, TextGenerator
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .textio import read_text


def load_passages(
    sources: Sequence[MinimalSource],
    project_root: Path,
    cache: Dict[str, str],
) -> List[Passage]:
    """Read the text covered by each source.

    Sources whose file cannot be read are skipped.

    Args:
        sources: Retrieved sources, best first.
        project_root: Directory the source paths are relative to.
        cache: File contents already read, updated in place.

    Returns:
        Pairs of file path and passage text.
    """
    passages: List[Passage] = []
    for source in sources:
        if source.file_path not in cache:
            try:
                cache[source.file_path] = read_text(
                    project_root / source.file_path
                )
            except RagError:
                cache[source.file_path] = ""
        text = cache[source.file_path][
            source.first_character_index:source.last_character_index
        ]
        if text.strip():
            passages.append((source.file_path, text))
    return passages


def answer_question(
    result: MinimalSearchResults,
    generator: TextGenerator,
    project_root: Path,
    context_chunks: int,
    cache: Dict[str, str],
) -> MinimalAnswer:
    """Generate the answer of one question.

    Args:
        result: Question with its retrieved sources.
        generator: Model used to write the answer.
        project_root: Directory the source paths are relative to.
        context_chunks: Number of top sources given to the model.
        cache: File contents already read, updated in place.

    Returns:
        The question, its sources and the answer.
    """
    passages = load_passages(
        result.retrieved_sources[:context_chunks], project_root, cache
    )
    answer = generator.generate(result.question, passages)
    return MinimalAnswer(
        question_id=result.question_id,
        question=result.question,
        retrieved_sources=result.retrieved_sources,
        answer=answer,
    )


def answer_results(
    results: StudentSearchResults,
    generator: TextGenerator,
    project_root: Path,
    context_chunks: int,
    progress: Callable[..., Any] = tqdm,
) -> StudentSearchResultsAndAnswer:
    """Generate answers for every question of a search result file.

    Args:
        results: Search results of a dataset.
        generator: Model used to write the answers.
        project_root: Directory the source paths are relative to.
        context_chunks: Number of top sources given to the model.
        progress: Progress bar factory, tqdm by default.

    Returns:
        Search results enriched with answers.
    """
    cache: Dict[str, str] = {}
    answers = [
        answer_question(item, generator, project_root, context_chunks, cache)
        for item in progress(
            results.search_results, desc="Answering", unit="question"
        )
    ]
    return StudentSearchResultsAndAnswer(search_results=answers, k=results.k)
