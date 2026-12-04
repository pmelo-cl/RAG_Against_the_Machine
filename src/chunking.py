"""Chunking strategies for Python sources and Markdown or plain text.

Every strategy returns pieces that tile the file: consecutive, without
gaps or overlaps, so any character of the file belongs to one chunk.
"""

import ast
import os
import re
import warnings
from typing import List, NamedTuple, Optional, Tuple

from .models import Chunk

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
PYTHON_EXTENSIONS = frozenset({".py"})
TEXT_EXTENSIONS = frozenset({".md", ".txt"})
SUPPORTED_EXTENSIONS = PYTHON_EXTENSIONS | TEXT_EXTENSIONS


class Piece(NamedTuple):
    """A half-open character range with the context it belongs to."""

    start: int
    end: int
    context: str


def line_starts(text: str) -> List[int]:
    """Return the character offset of the start of every line.

    Args:
        text: Text whose lines are separated by newline characters.

    Returns:
        Offsets in increasing order; empty for an empty text.
    """
    if not text:
        return []
    starts = [0]
    position = text.find("\n")
    while position != -1:
        starts.append(position + 1)
        position = text.find("\n", position + 1)
    if starts[-1] >= len(text):
        starts.pop()
    return starts


def window_split(
    text: str, start: int, end: int, max_size: int, context: str
) -> List[Piece]:
    """Cut a range into windows of at most max_size characters.

    Cuts prefer a blank line, then a line break, then a space.

    Args:
        text: Full file text.
        start: First character of the range.
        end: One past the last character of the range.
        max_size: Maximum window length.
        context: Context attached to every window.

    Returns:
        Consecutive windows covering the whole range.
    """
    pieces: List[Piece] = []
    position = start
    while position < end:
        limit = min(position + max_size, end)
        if limit < end:
            blank = text.rfind("\n\n", position + max_size // 2, limit - 1)
            newline = text.rfind("\n", position + 1, limit)
            space = text.rfind(" ", position + 1, limit)
            if blank != -1:
                limit = blank + 2
            elif newline != -1:
                limit = newline + 1
            elif space != -1:
                limit = space + 1
        pieces.append(Piece(position, limit, context))
        position = limit
    return pieces


def pack_pieces(pieces: List[Piece], pack_size: int) -> List[Piece]:
    """Merge neighbouring pieces while they fit in pack_size characters.

    Args:
        pieces: Consecutive pieces of one file.
        pack_size: Maximum length of a merged piece.

    Returns:
        The merged pieces, still consecutive.
    """
    packed: List[Piece] = []
    for piece in pieces:
        if packed and piece.end - packed[-1].start <= pack_size:
            last = packed[-1]
            context = last.context
            if piece.context and piece.context not in context:
                context = f"{context} {piece.context}".strip()
            packed[-1] = Piece(last.start, piece.end, context)
        else:
            packed.append(piece)
    return packed


def node_line(node: ast.AST) -> int:
    """Return the first line of a node, decorators included.

    Args:
        node: Any AST node carrying a line number.

    Returns:
        The 1-based line number.
    """
    if isinstance(node, ast.match_case):
        return int(node.pattern.lineno)
    line = int(getattr(node, "lineno", 1))
    for decorator in getattr(node, "decorator_list", []):
        line = min(line, int(decorator.lineno))
    return line


def child_statements(node: ast.AST) -> List[ast.AST]:
    """Return the statements nested directly inside a node.

    Args:
        node: A module, class, function or compound statement.

    Returns:
        Child statements sorted by position.
    """
    children: List[ast.AST] = []
    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
        value = getattr(node, field, None)
        if isinstance(value, list):
            children.extend(
                item for item in value if isinstance(item, ast.AST)
            )
    children.sort(key=lambda item: (node_line(item), getattr(
        item, "col_offset", 0)))
    return children


def tile_children(
    text: str,
    starts: List[int],
    region_start: int,
    region_end: int,
    nodes: List[ast.AST],
) -> List[Tuple[int, int, Optional[ast.AST]]]:
    """Split a region into a header and one unit per child statement.

    Comment lines right above a statement stay attached to it.

    Args:
        text: Full file text.
        starts: Line start offsets of the text.
        region_start: First character of the region.
        region_end: One past the last character of the region.
        nodes: Child statements located inside the region.

    Returns:
        Consecutive units; the node is None for the leading header.
    """
    bounds: List[int] = []
    previous = region_start
    for node in nodes:
        index = min(node_line(node) - 1, len(starts) - 1)
        indent = int(getattr(node, "col_offset", 0))
        while index > 0 and starts[index - 1] >= previous:
            line = text[starts[index - 1]:starts[index]]
            stripped = line.lstrip()
            if not stripped.startswith("#"):
                break
            if len(line) - len(stripped) != indent:
                break
            index -= 1
        position = min(max(starts[index], previous), region_end)
        bounds.append(position)
        previous = position
    units: List[Tuple[int, int, Optional[ast.AST]]] = []
    if bounds and bounds[0] > region_start:
        units.append((region_start, bounds[0], None))
    for index, node in enumerate(nodes):
        stop = bounds[index + 1] if index + 1 < len(bounds) else region_end
        if stop > bounds[index]:
            units.append((bounds[index], stop, node))
    if not nodes:
        units.append((region_start, region_end, None))
    return units


def split_unit(
    text: str,
    starts: List[int],
    start: int,
    end: int,
    node: Optional[ast.AST],
    context: str,
    max_size: int,
) -> List[Piece]:
    """Recursively split a unit until every piece fits in max_size.

    Args:
        text: Full file text.
        starts: Line start offsets of the text.
        start: First character of the unit.
        end: One past the last character of the unit.
        node: AST node of the unit, if any.
        context: Names of the enclosing classes and functions.
        max_size: Maximum piece length.

    Returns:
        Consecutive pieces covering the unit.
    """
    if end - start <= max_size:
        return [Piece(start, end, context)]
    children = child_statements(node) if node is not None else []
    if not children:
        return window_split(text, start, end, max_size, context)
    pieces: List[Piece] = []
    for sub_start, sub_end, sub_node in tile_children(
        text, starts, start, end, children
    ):
        sub_context = context
        name = getattr(sub_node, "name", None)
        if isinstance(name, str):
            sub_context = f"{context} {name}".strip()
        if sub_node is None:
            pieces.extend(
                window_split(text, sub_start, sub_end, max_size, context)
            )
        else:
            pieces.extend(
                split_unit(
                    text, starts, sub_start, sub_end, sub_node,
                    sub_context, max_size,
                )
            )
    return pieces


def chunk_python(text: str, max_size: int, pack_size: int) -> List[Piece]:
    """Chunk Python code along its syntactic structure.

    Top-level definitions become units; oversized classes and functions
    are split into their methods and statements; small neighbours are
    packed together. Files that do not parse fall back to line windows.

    Args:
        text: Python source code.
        max_size: Maximum chunk length in characters.
        pack_size: Target length when packing small units together.

    Returns:
        Consecutive pieces covering the file.
    """
    if not text.strip():
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return pack_pieces(
            window_split(text, 0, len(text), max_size, ""), pack_size
        )
    starts = line_starts(text)
    pieces: List[Piece] = []
    for start, end, node in tile_children(
        text, starts, 0, len(text), child_statements(tree)
    ):
        context = ""
        name = getattr(node, "name", None)
        if isinstance(name, str):
            context = name
        pieces.extend(
            split_unit(text, starts, start, end, node, context, max_size)
        )
    return pack_pieces(pieces, pack_size)


def markdown_sections(text: str) -> List[Piece]:
    """Cut a Markdown text into sections at its headings.

    Headings inside fenced code blocks are ignored. The context of a
    section is the chain of headings leading to it.

    Args:
        text: Markdown or plain text.

    Returns:
        Consecutive sections covering the text.
    """
    starts = line_starts(text)
    sections: List[Piece] = []
    stack: List[Tuple[int, str]] = []
    fence = ""
    section_start = 0
    context = ""
    for index, start in enumerate(starts):
        stop = starts[index + 1] if index + 1 < len(starts) else len(text)
        line = text[start:stop].rstrip("\n")
        opening = FENCE_RE.match(line)
        if fence:
            stripped = line.strip()
            if stripped and set(stripped) == {fence[0]} and (
                len(stripped) >= len(fence)
            ):
                fence = ""
            continue
        if opening:
            fence = opening.group(1)
            continue
        heading = HEADING_RE.match(line)
        if heading:
            if start > section_start:
                sections.append(Piece(section_start, start, context))
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2)))
            section_start = start
            context = " ".join(title for _, title in stack)
    sections.append(Piece(section_start, len(text), context))
    return sections


def paragraph_blocks(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    """Cut a range into paragraphs, keeping fenced code blocks whole.

    Args:
        text: Full text.
        start: First character of the range.
        end: One past the last character of the range.

    Returns:
        Consecutive blocks; each carries its trailing blank lines.
    """
    blocks: List[Tuple[int, int]] = []
    block_start = start
    fence = ""
    after_blank = False
    position = start
    while position < end:
        newline = text.find("\n", position, end)
        stop = end if newline == -1 else newline + 1
        line = text[position:stop].strip()
        if not fence and after_blank and line and position > block_start:
            blocks.append((block_start, position))
            block_start = position
        if fence:
            if line and set(line) == {fence[0]} and len(line) >= len(fence):
                fence = ""
        else:
            opening = FENCE_RE.match(line)
            if opening:
                fence = opening.group(1)
        after_blank = not line and not fence
        position = stop
    if end > block_start:
        blocks.append((block_start, end))
    return blocks


def chunk_markdown(text: str, max_size: int, pack_size: int) -> List[Piece]:
    """Chunk Markdown or plain text by headings, then by paragraphs.

    Args:
        text: Markdown or plain text.
        max_size: Maximum chunk length in characters.
        pack_size: Target length when packing small sections together.

    Returns:
        Consecutive pieces covering the text.
    """
    if not text.strip():
        return []
    pieces: List[Piece] = []
    for section in markdown_sections(text):
        if section.end - section.start <= max_size:
            pieces.append(section)
            continue
        current: Optional[Piece] = None
        for block_start, block_end in paragraph_blocks(
            text, section.start, section.end
        ):
            if block_end - block_start > max_size:
                if current is not None:
                    pieces.append(current)
                    current = None
                pieces.extend(
                    window_split(
                        text, block_start, block_end, max_size,
                        section.context,
                    )
                )
            elif current is None:
                current = Piece(block_start, block_end, section.context)
            elif block_end - current.start <= max_size:
                current = Piece(current.start, block_end, section.context)
            else:
                pieces.append(current)
                current = Piece(block_start, block_end, section.context)
        if current is not None:
            pieces.append(current)
    return pack_pieces(pieces, pack_size)


def chunk_file(
    file_path: str,
    text: str,
    max_size: int,
    pack_size: Optional[int] = None,
) -> List[Chunk]:
    """Chunk one file with the strategy matching its extension.

    Args:
        file_path: Path used in the resulting chunks.
        text: File content.
        max_size: Maximum chunk length in characters.
        pack_size: Length up to which small units are merged; defaults to
            max_size.

    Returns:
        The non-blank chunks of the file.
    """
    size = max_size if pack_size is None else min(pack_size, max_size)
    extension = os.path.splitext(file_path)[1].lower()
    if extension in PYTHON_EXTENSIONS:
        pieces = chunk_python(text, max_size, size)
    else:
        pieces = chunk_markdown(text, max_size, size)
    return [
        Chunk(
            file_path=file_path,
            first_character_index=piece.start,
            last_character_index=piece.end,
            context=piece.context,
        )
        for piece in pieces
        if text[piece.start:piece.end].strip()
    ]
