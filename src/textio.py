"""Safe file helpers that turn I/O problems into RagError."""

import json
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from .errors import RagError

ModelT = TypeVar("ModelT", bound=BaseModel)


def read_text(path: Path) -> str:
    """Read a text file with universal newlines.

    Args:
        path: File to read.

    Returns:
        The decoded content; undecodable bytes are replaced.

    Raises:
        RagError: If the file cannot be read.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError as error:
        raise RagError(f"cannot read '{path}': {error.strerror}") from error


def load_model(path: Path, model: Type[ModelT]) -> ModelT:
    """Load and validate a JSON file against a pydantic model.

    Args:
        path: JSON file to load.
        model: Pydantic model class the content must satisfy.

    Returns:
        The validated model instance.

    Raises:
        RagError: If the file is missing, malformed or invalid.
    """
    if not path.is_file():
        raise RagError(f"file not found: '{path}'")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError) as error:
        raise RagError(f"cannot read '{path}': {error}") from error
    except json.JSONDecodeError as error:
        raise RagError(f"malformed JSON in '{path}': {error}") from error
    try:
        return model.model_validate(payload)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise RagError(
            f"invalid content in '{path}' at '{where}': {first['msg']}"
        ) from error


def save_model(path: Path, content: BaseModel) -> None:
    """Write a pydantic model as JSON, creating parent directories.

    Args:
        path: Destination file.
        content: Model to serialise.

    Raises:
        RagError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content.model_dump_json(indent=2))
    except OSError as error:
        raise RagError(f"cannot write '{path}': {error.strerror}") from error
