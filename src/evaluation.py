"""Recall@k computation against a ground-truth dataset."""

from typing import Dict, List, Sequence

from .errors import RagError
from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05
DEFAULT_KS = (1, 3, 5, 10)


def span_iou(first: MinimalSource, second: MinimalSource) -> float:
    """Compute the intersection over union of two character ranges.

    Args:
        first: First source.
        second: Second source.

    Returns:
        The ratio in [0, 1]; 0 when the files differ.
    """
    if first.file_path != second.file_path:
        return 0.0
    inter = min(first.last_character_index, second.last_character_index) - max(
        first.first_character_index, second.first_character_index
    )
    if inter <= 0:
        return 0.0
    union = max(first.last_character_index, second.last_character_index) - min(
        first.first_character_index, second.first_character_index
    )
    return inter / union


def question_recall(
    retrieved: Sequence[MinimalSource],
    truth: Sequence[MinimalSource],
    k: int,
) -> float:
    """Share of the correct sources found in the first k results.

    Args:
        retrieved: Ranked retrieved sources.
        truth: Correct sources.
        k: Number of results taken into account.

    Returns:
        A value in [0, 1].
    """
    if not truth:
        return 0.0
    top = list(retrieved[:k])
    found = sum(
        1
        for source in truth
        if any(span_iou(hit, source) >= IOU_THRESHOLD for hit in top)
    )
    return found / len(truth)


def compute_recall(
    results: StudentSearchResults,
    dataset: RagDataset,
    ks: Sequence[int] = DEFAULT_KS,
) -> Dict[int, float]:
    """Average recall@k over the questions of a dataset.

    Args:
        results: Retrieved sources for the dataset questions.
        dataset: Ground-truth dataset with sources.
        ks: Values of k to report.

    Returns:
        A mapping from k to the mean recall.

    Raises:
        RagError: If the dataset holds no ground truth or no question
            matches the results.
    """
    truths: Dict[str, List[MinimalSource]] = {
        item.question_id: item.sources
        for item in dataset.rag_questions
        if isinstance(item, AnsweredQuestion)
    }
    if not truths:
        raise RagError("the dataset has no ground-truth sources")
    matched = [r for r in results.search_results if r.question_id in truths]
    if not matched:
        raise RagError("no question of the results is in the dataset")
    return {
        k: sum(
            question_recall(r.retrieved_sources, truths[r.question_id], k)
            for r in matched
        )
        / len(truths)
        for k in ks
    }
