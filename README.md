*This project has been created as part of the 42 curriculum by pmelo-cl.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about
the **vLLM 0.10.1** repository (code and documentation). It ingests the
corpus into a lexical index, retrieves the most relevant source locations
for a question, and asks `Qwen/Qwen3-0.6B` to write an answer grounded in
them. Retrieval quality is measured with recall@k.

Pipeline: **index** -> **retrieve** -> **augment** -> **generate**.

## Instructions

Requirements: Python >= 3.10 and [uv](https://docs.astral.sh/uv/). The deep
learning stack and the model weights take several gigabytes of disk.

```bash
make install        # uv sync
```

The repository layout expected by the exam scripts:

```
src/                          the module, run as: uv run python -m src <cmd>
data/raw/vllm-0.10.1/         corpus (not versioned)
data/processed/               index written by `index` (not versioned)
data/datasets/{Unanswered,Answered}Questions/
data/output/search_results/<Scope>/
data/output/search_results_and_answer/<Scope>/
```

Makefile rules: `install`, `run` (`make run ARGS="search 'lora' --k 5"`),
`debug` (pdb), `clean`, `lint`, `lint-strict`, and `test`.

### Commands

| Command | Purpose |
|---------|---------|
| `index --max_chunk_size N` | chunk `data/raw/` and build `data/processed/` |
| `search <query> --k K` | top-k sources of one query |
| `search_dataset --dataset_path P --k K --save_directory D` | `StudentSearchResults` JSON for a dataset |
| `answer <query> --k K` | retrieve then answer one query |
| `answer_dataset --student_search_results_path P --save_directory D` | `StudentSearchResultsAndAnswer` JSON |
| `evaluate --student_search_results_path P --dataset_path P` | own recall@k (the official score is the moulinette's) |

Every input and output path is a CLI argument (`--index_dir`,
`--raw_dir`, `--project_root` are also available). Invalid input (empty
query, `k=0`, missing or malformed files, missing index) prints a one-line
`Error: ...` and exits with status 1, never a traceback.

### Example usage

```bash
uv run python -m src index --max_chunk_size 2000

uv run python -m src search "How to configure the OpenAI server?" --k 5

uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions

./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000

uv run python -m src answer_dataset \
    --student_search_results_path \
        data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## System architecture

| Module | Role |
|--------|------|
| `chunking.py` | two chunking strategies (Python / Markdown-text) |
| `tokenizer.py` | identifier-aware tokenisation shared by index and query |
| `bm25.py` | BM25 inverted index stored as flat numpy arrays |
| `indexer.py`, `store.py` | corpus walk, index build and persistence |
| `retriever.py` | query -> ranked `MinimalSource` list |
| `generator.py`, `answering.py` | context building and Qwen3-0.6B generation |
| `evaluation.py` | recall@k with the IoU >= 0.05 rule |
| `models.py` | pydantic models of the subject (+ `Chunk`) |
| `cli.py` | Python Fire commands, input validation, error handling |

`index` reads every `.py`, `.md` and `.txt` file (hidden directories are
skipped), chunks it, tokenises each chunk and writes `meta.json`,
`vocab.json` and `index.npz` under `data/processed/`. `search*` loads that
index, scores the query and returns `file_path` plus character range.
`answer*` re-reads the text of the top sources from `data/raw/`, fits it in
the model's token budget and generates a short grounded answer.

## Chunking strategy

Chunks tile each file (consecutive, no gap, no overlap) and never exceed
`--max_chunk_size` (default and hard cap 2000 characters, the moulinette's
`max_context_length`). Offsets are character offsets into the text read
with universal newlines.

- **Python**: the file is parsed with `ast`. Top-level statements are the
  units; comment lines right above a definition and decorators stay with it.
  A unit larger than the limit is split recursively into its child
  statements (a class into methods, a function into its statements);
  leaves that are still too big are cut on blank lines, then line breaks.
  Files that do not parse fall back to line windows. Small neighbouring
  units are packed together up to the limit.
- **Markdown / text**: split at headings (headings inside fenced code are
  ignored), then by paragraphs; fenced blocks stay whole when they fit;
  oversized paragraphs are cut on line breaks or spaces; small sections
  are packed together.

Every chunk also carries an *indexing-only context* (enclosing class and
function names, or the chain of Markdown headings) that is not part of the
returned character range.

## Retrieval method

Lexical **BM25** (k1 = 1.2, b = 0.75), implemented from scratch with
precomputed per-posting weights, so a query is a few array additions.

The tokenizer keeps both things a question may contain: a compound
identifier is indexed **whole** (`fused_batched_moe`) and **split** into
stemmed parts (`fus`, `batch`, `moe`), so a verbatim identifier and a
paraphrase can both match. A light suffix stemmer and a small stop-word
list are applied to index and query alike. Each chunk's terms are
extended with its file-path terms and its context terms (x2 weight).
Ties are broken by chunk id so results are deterministic.

## Performance analysis

Measured with the official moulinette on the public datasets
(k = 10, `--max_context_length 2000`), CPU only:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Threshold (R@5) |
|---------|---------:|---------:|---------:|----------:|----------------:|
| docs (100 q) | 0.710 | 0.870 | **0.910** | 0.950 | 80% |
| code (99 q)  | 0.616 | 0.838 | **0.899** | 0.960 | 50% |

- Indexing: ~5.5 s for 1,952 files processed (1,830 indexed, 12,965 chunks); limit 5 minutes.
- Retrieval: ~0.3 s for 100 questions including process start-up; limit
  90 s for 200 questions.

Effect of chunking and index features on recall@5 (docs / code):

| Variant | Chunks | docs | code |
|---------|-------:|-----:|-----:|
| max_chunk_size 2000 (default) | 12,965 | 0.910 | 0.899 |
| max_chunk_size 1000 | 25,219 | 0.890 | 0.889 |
| max_chunk_size 500 | 50,822 | 0.860 | 0.899 |
| 2000, packing up to 1000 | 22,338 | 0.900 | 0.919 |
| no file-path terms | 12,965 | 0.910 | 0.838 |
| no context terms | 12,965 | 0.900 | 0.859 |
| no path and no context terms | 12,965 | 0.880 | 0.727 |

Path and context terms matter most for code, where questions name modules
and functions. Differences of one or two points are one or two questions
and are within noise on 100-question datasets; BM25 k1/b changes inside
0.9-2.0 / 0.5-0.9 moved recall@5 by at most one question.

## Design decisions

- Lexical BM25 only: it already clears both thresholds with large margins,
  is fast, deterministic and easy to explain.
- Tiling chunks aligned with syntax: any ground-truth span falls inside one
  or two chunks, and the IoU >= 0.05 rule is easy to meet.
- Index stores locations, not text; text is re-read from `data/raw/` when
  an answer is generated, which keeps the index small and fast to load.
- `Chunk`, `IndexMeta` and the dataset models are pydantic models; service
  classes are plain classes.
- The generator is injected behind a small protocol, so answer generation is
  unit-tested without downloading the model.
- Qwen is run greedy, with thinking disabled, a 2,400-token context budget
  (top 3 sources by default) and at most 200 new tokens, to stay usable on
  a CPU. The prompt asks for 1-3 sentences, exact identifiers and values,
  and an explicit "not found" when the context lacks the answer.

## Challenges faced

- **Identifier vs. paraphrase matching**: solved by indexing identifiers
  whole and split.
- **Short, tokenizer-hostile names** (`LoRA`, `FP8_MIN`): parts under
  three letters are dropped from CamelCase words but kept for snake_case.
- **Huge functions and files that do not parse**: recursive AST splitting
  with a line-window fallback.
- **Headings inside code fences** in Markdown: fences are tracked.
- **Path fidelity**: stored paths are made relative to the project root
  and written with forward slashes (`data/raw/vllm-0.10.1/...`) because
  the grader compares them verbatim.
- **Robustness**: all commands validate arguments and turn I/O, JSON and
  index errors into a one-line message.

## Resources

- BM25: Robertson and Zaragoza, *The Probabilistic Relevance Framework:
  BM25 and Beyond*, 2009.
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks*, 2020.
- vLLM documentation: https://docs.vllm.ai
- Qwen3: https://huggingface.co/Qwen/Qwen3-0.6B
- Python `ast`: https://docs.python.org/3/library/ast.html
- pydantic: https://docs.pydantic.dev, Python Fire:
  https://github.com/google/python-fire, uv: https://docs.astral.sh/uv/

**Use of AI.** Claude (Anthropic) was used to draft the implementation of
all modules, the pytest suite and this README, and to run the chunking and
ranking experiments reported above. Retrieval quality was verified with the
official moulinette, not with AI judgement. Answer generation uses
`Qwen/Qwen3-0.6B` as required by the subject.
