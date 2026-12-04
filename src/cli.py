"""Command-line interface of the RAG system, built with Python Fire."""

import functools
import sys
from pathlib import Path
from typing import Callable, List, Sequence, Tuple, TypeVar

from tqdm import tqdm

from .answering import answer_question, answer_results
from .errors import RagError
from .evaluation import DEFAULT_KS, compute_recall
from .generator import DEFAULT_MODEL, QwenGenerator
from .indexer import build_corpus_index
from .models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from .retriever import Retriever
from .textio import load_model, save_model

MAX_CHUNK_SIZE = 2000
MIN_CHUNK_SIZE = 100

ReturnT = TypeVar("ReturnT")


def report(rows: Sequence[Tuple[str, str]]) -> None:
    """Print label and value pairs as two aligned columns.

    Args:
        rows: Pairs of label and value.
    """
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        print(f"{label.ljust(width)}  {value}")


def guarded(function: Callable[..., None]) -> Callable[..., None]:
    """Turn any failure of a command into a one-line message.

    Args:
        function: A CLI command.

    Returns:
        The command, exiting with status 1 instead of a traceback.
    """

    @functools.wraps(function)
    def wrapper(*args: object, **kwargs: object) -> None:
        """Run the command and report errors without a traceback."""
        try:
            function(*args, **kwargs)
        except RagError as error:
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            print("Interrupted", file=sys.stderr)
            sys.exit(130)
        except Exception as error:
            print(
                f"Unexpected error ({type(error).__name__}): {error}",
                file=sys.stderr,
            )
            sys.exit(1)

    return wrapper


def parse_positive(value: object, name: str) -> int:
    """Validate a strictly positive integer argument.

    Args:
        value: Raw value received from the command line.
        name: Argument name used in error messages.

    Returns:
        The value as an int.

    Raises:
        RagError: If the value is not a positive integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RagError(f"{name} must be an integer, got '{value}'")
    if value < 1:
        raise RagError(f"{name} must be a positive integer, got {value}")
    return value


def parse_query(words: Sequence[object]) -> str:
    """Join the words of a query and reject blank queries.

    Args:
        words: Positional arguments given after the command name.

    Returns:
        The query text.

    Raises:
        RagError: If the query is empty.
    """
    query = " ".join(str(word) for word in words).strip()
    if not query:
        raise RagError("the query is empty")
    return query


def print_sources(sources: Sequence[MinimalSource]) -> None:
    """Print ranked sources as aligned columns.

    Args:
        sources: Sources, best first.
    """
    if not sources:
        print("No results found")
        return
    width = max(len(source.file_path) for source in sources)
    for rank, source in enumerate(sources, start=1):
        span = (
            f"[{source.first_character_index}:"
            f"{source.last_character_index}]"
        )
        print(f"{rank:>2}  {source.file_path.ljust(width)}  {span}")


class RagCli:
    """Retrieval-Augmented Generation over a code and docs corpus."""

    @guarded
    def index(
        self,
        max_chunk_size: object = MAX_CHUNK_SIZE,
        raw_dir: str = "data/raw",
        index_dir: str = "data/processed",
        project_root: str = ".",
    ) -> None:
        """Ingest the corpus and build the index.

        Args:
            max_chunk_size: Maximum chunk length in characters (<= 2000).
            raw_dir: Corpus directory.
            index_dir: Directory the index is written to.
            project_root: Directory stored file paths are relative to.
        """
        size = parse_positive(max_chunk_size, "max_chunk_size")
        if size > MAX_CHUNK_SIZE:
            print(
                f"Warning: max_chunk_size lowered to {MAX_CHUNK_SIZE}",
                file=sys.stderr,
            )
            size = MAX_CHUNK_SIZE
        if size < MIN_CHUNK_SIZE:
            raise RagError(
                f"max_chunk_size must be at least {MIN_CHUNK_SIZE}"
            )
        stats = build_corpus_index(
            Path(raw_dir), Path(index_dir), Path(project_root), size
        )
        report(
            [
                ("Files", str(stats.files)),
                ("Chunks", str(stats.chunks)),
                ("Terms", str(stats.terms)),
                ("Chunk size", str(size)),
                ("Time", f"{stats.seconds:.1f}s"),
            ]
        )
        print(
            f"Ingestion complete! Indexed {stats.chunks} chunks "
            f"under {index_dir}/"
        )

    @guarded
    def search(
        self,
        *query: object,
        k: object = 3,
        index_dir: str = "data/processed",
    ) -> None:
        """Print the top-k sources for a single query.

        Args:
            query: Question text.
            k: Number of sources to return.
            index_dir: Directory holding the index.
        """
        text = parse_query(query)
        count = parse_positive(k, "k")
        sources = Retriever.load(Path(index_dir)).search(text, count)
        print_sources(sources)

    @guarded
    def search_dataset(
        self,
        dataset_path: str,
        k: object = 10,
        save_directory: str = "data/output/search_results",
        index_dir: str = "data/processed",
    ) -> None:
        """Run the search over every question of a dataset.

        Args:
            dataset_path: JSON file with the questions.
            k: Number of sources per question.
            save_directory: Directory receiving the StudentSearchResults.
            index_dir: Directory holding the index.
        """
        count = parse_positive(k, "k")
        dataset = load_model(Path(dataset_path), RagDataset)
        retriever = Retriever.load(Path(index_dir))
        results: List[MinimalSearchResults] = []
        for item in tqdm(
            dataset.rag_questions, desc="Searching", unit="question"
        ):
            results.append(
                MinimalSearchResults(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=retriever.search(item.question, count),
                )
            )
        target = Path(save_directory) / Path(dataset_path).name
        output = StudentSearchResults(search_results=results, k=count)
        save_model(target, output)
        print(f"Saved student_search_results to {target}")

    @guarded
    def answer(
        self,
        *query: object,
        k: object = 5,
        index_dir: str = "data/processed",
        project_root: str = ".",
        model_name: str = DEFAULT_MODEL,
        context_chunks: object = 3,
        max_new_tokens: object = 200,
    ) -> None:
        """Answer a single query using the retrieved context.

        Args:
            query: Question text.
            k: Number of sources to retrieve.
            index_dir: Directory holding the index.
            project_root: Directory the source paths are relative to.
            model_name: Model used to write the answer.
            context_chunks: Number of top sources given to the model.
            max_new_tokens: Maximum number of generated tokens.
        """
        text = parse_query(query)
        count = parse_positive(k, "k")
        chunks = parse_positive(context_chunks, "context_chunks")
        tokens = parse_positive(max_new_tokens, "max_new_tokens")
        retriever = Retriever.load(Path(index_dir))
        sources = retriever.search(text, count)
        generator = QwenGenerator(model_name, max_new_tokens=tokens)
        result = MinimalSearchResults(
            question_id="query", question=text, retrieved_sources=sources
        )
        answered = answer_question(
            result, generator, Path(project_root), chunks, {}
        )
        print("Sources")
        print_sources(sources)
        print("\nAnswer")
        print(answered.answer)

    @guarded
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        project_root: str = ".",
        model_name: str = DEFAULT_MODEL,
        context_chunks: object = 10,
        max_new_tokens: object = 200,
    ) -> None:
        """Generate answers for a file of search results.

        Args:
            student_search_results_path: StudentSearchResults JSON file.
            save_directory: Directory receiving the answers file.
            project_root: Directory the source paths are relative to.
            model_name: Model used to write the answers.
            context_chunks: Number of top sources given to the model.
            max_new_tokens: Maximum number of generated tokens.
        """
        chunks = parse_positive(context_chunks, "context_chunks")
        tokens = parse_positive(max_new_tokens, "max_new_tokens")
        path = Path(student_search_results_path)
        results = load_model(path, StudentSearchResults)
        print(f"Loaded {len(results.search_results)} questions")
        generator = QwenGenerator(model_name, max_new_tokens=tokens)
        answered = answer_results(
            results, generator, Path(project_root), chunks
        )
        target = Path(save_directory) / path.name
        save_model(target, answered)
        print(f"Saved student_search_results_and_answer to {target}")

    @guarded
    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Report recall@k of search results against a ground truth.

        Args:
            student_search_results_path: StudentSearchResults JSON file.
            dataset_path: Dataset JSON file holding the correct sources.
        """
        results = load_model(
            Path(student_search_results_path), StudentSearchResults
        )
        dataset = load_model(Path(dataset_path), RagDataset)
        recall = compute_recall(results, dataset, DEFAULT_KS)
        report(
            [("Questions", str(len(results.search_results)))]
            + [
                (f"Recall@{k}", f"{value:.3f} ({value * 100:.1f}%)")
                for k, value in recall.items()
            ]
        )
