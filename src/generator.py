"""Answer generation with a small local language model."""

import re
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from .errors import RagError

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
SYSTEM_PROMPT = (
    "You are an expert assistant for the vLLM codebase and documentation. "
    "Answer the question using ONLY the numbered context passages. "
    "Be precise and concise: answer in one to three sentences and quote "
    "exact identifiers, flags, endpoints and default values when the "
    "context gives them. If the context does not contain the answer, say "
    "that the information was not found in the provided context."
)
NOT_FOUND = "No relevant information was found in the indexed corpus."

Passage = Tuple[str, str]


class TextGenerator(Protocol):
    """Anything able to answer a question from context passages."""

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        """Answer a question.

        Args:
            question: The question.
            passages: Pairs of file path and passage text.

        Returns:
            The answer text.
        """


def clean_answer(text: str) -> str:
    """Remove reasoning blocks and surrounding whitespace.

    Args:
        text: Raw model output.

    Returns:
        The answer without any <think> block.
    """
    text = THINK_RE.sub("", text)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.replace("</think>", "").strip()


def build_messages(
    question: str, passages: Sequence[Passage]
) -> List[Dict[str, str]]:
    """Build the chat messages sent to the model.

    Args:
        question: The question.
        passages: Pairs of file path and passage text.

    Returns:
        A system message and a user message holding context and question.
    """
    blocks = [
        f"[{number}] {path}\n{text}"
        for number, (path, text) in enumerate(passages, start=1)
    ]
    user = "Context:\n\n" + "\n\n".join(blocks)
    user += f"\n\nQuestion: {question}\nAnswer:"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class QwenGenerator:
    """Greedy answer generation with Qwen/Qwen3-0.6B on the CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_new_tokens: int = 200,
        max_context_tokens: int = 2400,
    ) -> None:
        """Configure the generator; the model loads on first use.

        Args:
            model_name: Hugging Face model identifier.
            max_new_tokens: Maximum number of generated tokens.
            max_context_tokens: Token budget for the context passages.
        """
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens
        self._tokenizer: Optional[Any] = None
        self._model: Optional[Any] = None

    def _load(self) -> Tuple[Any, Any]:
        """Load the tokenizer and the model once.

        Returns:
            The tokenizer and the model.

        Raises:
            RagError: If the libraries or the weights are unavailable.
        """
        if self._tokenizer is not None and self._model is not None:
            return self._tokenizer, self._model
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RagError(
                "the 'transformers' and 'torch' packages are required; "
                "run 'uv sync'"
            ) from error
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(self.model_name)
        except (OSError, ValueError) as error:
            raise RagError(
                f"cannot load model '{self.model_name}': {error}"
            ) from error
        model = model.float()
        model.eval()
        self._tokenizer, self._model = tokenizer, model
        return tokenizer, model

    def fit_passages(
        self, tokenizer: Any, passages: Sequence[Passage]
    ) -> List[Passage]:
        """Trim the passages so they fit in the context token budget.

        Args:
            tokenizer: The model tokenizer.
            passages: Pairs of file path and passage text, best first.

        Returns:
            The passages that fit, the last one truncated if needed.
        """
        remaining = self.max_context_tokens
        fitted: List[Passage] = []
        for path, text in passages:
            if remaining <= 0:
                break
            ids = list(tokenizer.encode(text, add_special_tokens=False))
            if len(ids) > remaining:
                text = str(tokenizer.decode(ids[:remaining]))
                ids = ids[:remaining]
            remaining -= len(ids)
            fitted.append((path, text))
        return fitted

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        """Answer a question from context passages.

        Args:
            question: The question.
            passages: Pairs of file path and passage text, best first.

        Returns:
            The answer text.

        Raises:
            RagError: If the model cannot be loaded or run.
        """
        if not passages:
            return NOT_FOUND
        tokenizer, model = self._load()
        import torch

        messages = build_messages(
            question, self.fit_passages(tokenizer, passages)
        )
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            produced = output[0][inputs["input_ids"].shape[1]:]
            text = str(tokenizer.decode(produced, skip_special_tokens=True))
        except (RuntimeError, ValueError) as error:
            raise RagError(f"generation failed: {error}") from error
        return clean_answer(text) or NOT_FOUND
