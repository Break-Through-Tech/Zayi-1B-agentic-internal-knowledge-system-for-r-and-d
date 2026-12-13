# Zayi R&D Knowledge Assistant: Cited Answers and Triage Memos from Research Papers

**Break Through Tech AI Studio, Fall 2026 · Challenge project built for and with [Zayi](#project-overview)**

A local research assistant for Zayi's R&D engineers. It turns 10 curated ArXiv
ML papers into a searchable knowledge base. From that base it answers
questions and drafts structured triage memos. Answers are prompted to cite claims to the
paper and page they came from, and a reviewing engineer can edit, revise or
approve each memo before it is used.

### 👥 Team Members

| Name | GitHub Handle | Contribution |
|---|---|---|
| Deyon Wijewardana | @Ranidnu-W | Built the end-to-end pipeline: text cleaning, token-aware chunking, embeddings and the ChromaDB knowledge base, the retriever with FlashRank reranking, and the Gemini RAG pipeline with page-level citations. Built the Gradio browser app and the triage-memo drafting and review workflow. Designed and ran the page-level retrieval, final end-to-end and memo evaluations. Wrote most of the test suite and this README. |
| MatthewZ1 | @MatthewZ1 | Corrected corrupted figure text, fixed ReAct paper OCR issues, updated data-source handling, and contributed to the corrected dataset workflow |
| Brayden Uglione | @BrantisIsHacking | Updated text-cleaning and chunking notebooks, consolidated data-cleaning files, supported testing, and developed task delegation and progress tracking |
| Tharun Kumar Malla Dinakaran | @Thxrunn | | Tharun Kumar Malla Dinakaran | @Thxrunn | Contributed across the end-to-end development of the RAG system, from exploratory data analysis and text preprocessing to system reliability, evaluation, and final project delivery. Developed data exploration and preprocessing notebooks to improve dataset quality and readiness for the retrieval pipeline. Implemented citation validation, API retry testing, and a sentence-level claim verification framework to assess the factual grounding of generated answers against cited research evidence. Integrated optional claim verification into the Python CLI and developed 36 additional automated tests covering claim verification and CLI functionality. Conducted the final 40-question end-to-end RAG evaluation, documenting an improvement in weighted answer quality from 78.75% to 87.5% and page-level retrieval accuracy from 77.5% to 92.5%. Performed detailed failure analysis, identified system limitations and optimization opportunities, and prepared comprehensive technical documentation, comparative evaluation reports, and final project handoff artifacts |
| Atai Kydyrov | @atai20 | Findings formatting, markdown cleanup, notebook updates, and research-paper analysis documentation |
| Claire Moon | @cmoon07 | Tested reference-page filtering against the retrieval eval set |
| joseambrosioo | @joseambrosioo | Challenge project overview updates and project coordination documentation |
| hari-bttai | @hari-bttai | Initial repository commit and project scaffolding |

---

## 🎯 Project Highlights

- Built an end-to-end local RAG pipeline (cleaned paper text → token-aware
  chunks → `bge-small` embeddings in ChromaDB → FlashRank reranking → Gemini)
  whose answers cite the specific paper page behind each claim.
- Raised fully correct answers on Zayi's 40 ground-truth questions from 27 to
  32 against our October baseline, with the same model; the page holding the
  answer now reaches the top 5 for 37 of 40 questions (was 31).
- Delivered the triage memos the brief asked for, with a human-in-the-loop
  review step: 10/10 drafts passed the automatic checks and 8/10 needed only
  small edits or none.
- Shipped a Gradio browser app and a command-line tool on the same pipeline,
  plus optional claim-level verification of answers against their cited passages.
- Validated system reliability through a comprehensive automated regression suite, achieving **230 passed tests, zero failures, and one skipped test**, without requiring an LLM API key or consuming API quota.

## Contents

- [Project overview](#project-overview)
- [Quickstart](#quickstart)
- [How it works](#how-it-works) and [why these tools](#why-these-tools)
- [Module map](#module-map)
- [Usage](#usage): [command line](#command-line), [browser app](#browser-app), [Python](#python)
- [Configuration](#configuration)
- [Data and exploration](#data-and-exploration), [Notebooks](#notebooks)
- [Results and key findings](#results-and-key-findings)
- [Evaluation and reproducing the numbers](#evaluation-and-reproducing-the-numbers)
- [Discussion and reflection](#discussion-and-reflection)
- [Next steps](#next-steps)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Repository structure](#repository-structure)
- [Project context and status](#project-context-and-status)
- [License](#license)

## Project overview

**Objective.** Zayi's R&D engineers read dense research PDFs to find
architectural patterns they can use. Each useful claim has to be found,
checked against the paper and written up by hand, which is slow. The brief
asked for an internal knowledge system that drafts a structured, cited
"triage memo" that the reviewing engineer barely has to correct.

**Scope.** 10 curated ArXiv machine learning papers (218 pages, from the
original RAG paper to LoRA and FlashAttention) and 40 ground-truth questions
from Zayi, four per paper, with reference answers to measure against. The
system runs locally on a laptop; only the answer-writing step calls an LLM API.

**Goals.**
1. Find the right passage and page, not just the right paper, for each question.
2. Answer only from retrieved excerpts, with every claim cited to a page.
3. Draft triage memos in a fixed structure, and keep a person in charge of
   approving them.
4. Measure all of this against Zayi's ground truth instead of judging by eye.

**Motivation and business relevance.** For an R&D team, a wrong but
confident summary is worse than none: it can steer an architecture decision.
That is why the system is built around verifiable citations (every claim
links to the page it came from) and a human approval step, rather than
free-form chat. The time saved is in finding and drafting; the engineer keeps
the final say. The same pipeline can take in Zayi's own internal documents
in place of public papers: they enter as plain page-level text, so the
pipeline could index internal documents the same way, which is where an
internal knowledge system earns its keep.

## Quickstart

Python 3.12 is recommended and was used for the latest integration tests. From a terminal:

```bash
git clone https://github.com/Break-Through-Tech/Zayi-1B-agentic-internal-knowledge-system-for-r-and-d.git
cd Zayi-1B-agentic-internal-knowledge-system-for-r-and-d
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then paste a Gemini key from https://aistudio.google.com/apikey
python scripts/app.py             # opens http://127.0.0.1:7860
```

On Windows PowerShell, after cloning and entering the repository, use:

```powershell
py -3.12 -m venv "$env:USERPROFILE\zayi-test-venv"
& "$env:USERPROFILE\zayi-test-venv\Scripts\python.exe" -m pip install -r requirements.txt
# Copy only if .env does not already exist
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Fill in the API key locally before launching
& "$env:USERPROFILE\zayi-test-venv\Scripts\python.exe" scripts/app.py
```

A short virtual environment path outside OneDrive is recommended on Windows if package imports fail or are unusually slow. Never commit API keys.

The first run downloads the embedding and reranking models (about 150 MB) and
builds the vector store in `chroma/` (about a minute). Later runs start in
a few seconds.

No key yet? Retrieval works without one:

```bash
python scripts/ask.py "How does LoRA reduce trainable parameters?" --retrieve-only
```

## How it works

```mermaid
flowchart TD
    A["Paper text: 10 papers, page by page"] --> B["Clean (cleaning.py)"]
    B --> C["Chunk: 512 tokens, 64 overlap (chunking.py)"]
    C --> D["Embed with bge-small-en-v1.5 (embedding.py)"]
    D --> E[("ChromaDB vector store (chroma/)")]
    Q["Question or memo topic"] --> R
    E --> R["Retrieve the 40 closest chunks (retriever.py)"]
    R --> K["Rerank with FlashRank, keep the best 5"]
    K --> G["Answer with [S#] citations (rag.py)"]
    G --> V["Validate citation labels and presence"]
    V --> W["Optional claim verification against cited passages"]
    K --> M["Five-section memo + automatic checks (memo.py)"]
    M --> H["Reviewer in the app: edit, revise, approve"]
    H -.->|revise with notes| M
    H -->|approve| O["Stamped Markdown memo"]
```

1. **Clean.** `src/cleaning.py` fixes the PDF-extraction artifacts measured
   in the dataset: ligatures, control characters left by failed math
   glyphs, stray Windows-1252 bytes, and words hyphenated across lines.
2. **Chunk.** `src/chunking.py` implements token-aware chunking using the
   embedding model's own tokenizer. Each chunk has a maximum sequence
   length of 512 tokens, comprising up to 510 content tokens and two
   reserved special tokens, with a 64-token overlap to preserve context.
   The final indexed knowledge base contains 553 chunks, all compliant
   with the recorded token budget. By default, chunks never cross page
   boundaries, preserving precise page-level citations and source traceability.
3. **Embed and store.** `src/embedding.py` turns each chunk into a 384-number
   vector with `BAAI/bge-small-en-v1.5`, and `src/knowledge_base.py` stores
   them in a ChromaDB collection (cosine distance). The collection records a
   hash of the corpus and the model. If the data or the chunking changes,
   the store is rebuilt instead of serving stale results.
4. **Retrieve.** `src/retriever.py` embeds the question and fetches the 40
   most similar chunks. That fast first pass isn't precise.
5. **Rerank.** A local cross-encoder (FlashRank,
   `ms-marco-MiniLM-L-12-v2`) reads the question and each candidate together
   and re-scores them. The best 5 go to the model. This step moved the right
   page into first place for 0.28 → 0.58 of questions
   ([details](data/eval/retrieval_tuning_report.md)).
6. **Generate.** `src/rag.py` numbers the excerpts `[S1]`–`[S5]` and asks
   Gemini to answer from them only, citing each claim. The labels use an `S`
   prefix because the papers are full of their own `[12]`-style references.
   Rate limits and server errors are retried with backoff. A used-up daily
   quota is not retried. Every citation is checked against the retrieved
   sources, and invalid or missing citations are flagged. Optional claim
    verification splits the answer into sentence-like claims, combines their
    cited passages, and asks the LLM to assess support. Missing or invalid
    citations are flagged without an extra LLM call. Verification failures
    are reported as insufficient evidence rather than silently accepted.
7. **Memo and review.** `src/memo.py` uses the same excerpts and labels to
   write a memo with five fixed sections. It then checks three things: all
   sections are present, every citation points at a retrieved excerpt, and
   every section is cited or marked "Not covered in the retrieved excerpts".
   In the app the reviewer can edit the draft, send it back with notes (the
   model writes a revision from the same excerpts), or approve it. Approval
   downloads a Markdown file stamped with the date and the reviewer's notes.

The pipeline is deliberately linear (no agent loop), so every step is
testable on its own and every answer can be traced to its excerpts.

### Why these tools

| Choice | Why we picked it | What we compared it with |
|---|---|---|
| Chunks of 512 tokens, 64 overlap, one page each | The embedding model reads at most 512 tokens; word-sized chunks overflowed it (see [Data and exploration](#data-and-exploration)). One page per chunk makes page-level citations possible. | 256 and 384 tokens: neither beat 512 at getting the answer's page into the top 5 once reranking was on |
| `BAAI/bge-small-en-v1.5` embeddings | Small enough to run on a laptop CPU, strong retrieval for its size, free and local | Chosen up front (sentence-transformers, per the advisor's stack); not benchmarked against other embedders |
| ChromaDB | Local, persistent, no server to run; stores paper and page metadata next to each vector | Part of the advisor's suggested stack |
| FlashRank cross-encoder reranking | Reads question and passage together, so it is far more precise than vector search; runs locally with no API calls, about 3 s per question | Vector search alone (October baseline) and rerank pools of 20, 40 and 80 candidates |
| LangChain + Gemini (Flash-Lite for evaluation) | Advisor's suggested stack; a free tier was enough for development | OpenRouter is wired in as a fallback provider |
| A linear pipeline instead of an agent loop | Every step can be tested on its own and every answer traced to its excerpts; a human reviewer handles revision | LangGraph self-correction was a stretch goal we left for later |
| Hit@k, page hits and citation checks instead of ROUGE/BLEU | Exact word overlap rewards wording, not correctness; retrieval and citation checks are deterministic and need no API calls | ROUGE/BLEU, suggested in the brief |

## Module map

| File | What it does | Main entry points |
|---|---|---|
| `src/data_io.py` | Loads the paper JSON into flat page records (prefers the corrected file) | `load_pages`, `DEFAULT_DATA_PATH` |
| `src/cleaning.py` | Text cleanup for extracted PDF pages | `clean_pages`, `clean_text` |
| `src/chunking.py` | Token-aware chunking with page provenance | `ChunkingConfig`, `build_chunks` |
| `src/embedding.py` | Loads `bge-small` once, embeds passages and queries | `embed_texts`, `embed_query` |
| `src/knowledge_base.py` | ChromaDB build, freshness check, search, FlashRank rerank | `build_knowledge_base`, `search` |
| `src/retriever.py` | LangChain retriever; opens or builds the store on demand | `get_retriever`, `PaperRetriever` |
| `src/retrieval_eval.py` | hit@k and MRR over labeled queries | `evaluate_retrieval` |
| `src/rag.py` | Prompt, LLM setup (Gemini or OpenRouter), retries, citation checks | `answer_question`, `build_rag_chain`, `validate_citations`, `citation_warning`, `verify_answer_claims` |
| `src/memo.py` | Triage memo drafting, revision, checks and Markdown export | `build_memo`, `draft_memo`, `revise_memo`, `check_memo`, `memo_document` |
| `src/ui.py` | Gradio app: chat thread, source cards, memo review panel | `build_app` |
| `scripts/ask.py` | Command-line answers, optional claim verification, memos and retrieval-only debugging | see `--help` |
| `scripts/app.py` | Launches the browser app | `--port`, `--no-browser` |
| `scripts/run_rag.py` | Minimal Python example of one answer | |
| `scripts/evaluate_rag.py` | End-to-end eval on the 40 ground-truth questions (uses the API) | `--limit`, `--rerank`, `--output`, `--resume` |
| `scripts/generate_eval_report.py` | Builds `evaluation_report.md` from the eval output and manual grades | |
| `scripts/run_gt_retrieval_eval.py` | Page-level retrieval eval on the 40 questions (no API calls) | |
| `scripts/run_retrieval_sweep.py` | Chunk-size and rerank sweep on the sample query set (no API calls) | |
| `scripts/test_reference_filtering.py` | Experiment: does dropping bibliography pages help retrieval? | |
| `scripts/compare_evaluations.py` | October vs final comparison tables from saved results (no API calls) | |
| `scripts/evaluate_memos.py` | Memo evaluation: one memo per paper, checks, citation precision, review verdicts | `--resume`, `--report` |
| `scripts/make_readme_figures.py` | Regenerates the README figures from the data and saved results (no API calls) | |

## Usage

### Command line

From the repo root, with the virtual environment active:

```bash
python scripts/ask.py "How does Self-RAG decide when to retrieve?"
python scripts/ask.py "How does Self-RAG decide when to retrieve?" --retrieve-only   # no API key needed
python scripts/ask.py "FlashAttention for long-context training" --memo > memo.md    # triage memo
python scripts/ask.py "How does LoRA reduce trainable parameters?" --verify
```

| Option | Default | Meaning |
|---|---|---|
| `--k` | 5 | Excerpts given to the model |
| `--no-rerank` | off | Skip FlashRank (faster, less accurate) |
| `--rerank-pool` | 40 | Candidates the reranker re-scores |
| `--provider` | `gemini` | `gemini` or `openrouter` |
| `--model` | from `.env` | Override the model name |
| `--retrieve-only` | off | Print the excerpts without calling the model |
| `--memo` | off | Draft a triage memo (Markdown on stdout; failed checks on stderr) |
| `--verify` | off | Check answer claims against cited passages; additional LLM calls |

Standard answer or memo generation normally uses one LLM call, excluding retries. Verification adds one logical LLM call per claim with valid citations. It cannot be combined with `--retrieve-only` or `--memo`. The CLI prints supported claim counts, source labels, individual statuses and an overall result. A failed verification is a warning, not automatic answer correction or a nonzero exit code.

Statuses: `supported`, `contradicted`, `insufficient_evidence`, `missing_citation`, `invalid_citation`. The verifier is sentence-based, not an atomic claim extractor, and its judgments are model-dependent. A passing result does not guarantee factual accuracy. No retrieved excerpts can yield an empty verification result; this is not evidence of correctness.

### Browser app

```bash
python scripts/app.py              # http://127.0.0.1:7860
python scripts/app.py --port 8000 --no-browser
```

- **Answer** (default) retrieves excerpts and has Gemini answer from them.
  Each citation is a chip that jumps to its source card. The card shows the
  excerpt and links to that page of the PDF. Sources the answer didn't use
  are dimmed, and a citation that points at no retrieved source is flagged.
  The collapsible steps above each answer show what was retrieved and how
  long each step took.
- **Memo** drafts a triage memo on a topic. It has five sections: Bottom line,
  Key findings, How it works, Evidence and results, Limitations and open
  questions. The automatic checks appear above the memo. Below it, the
  review panel holds the draft as editable Markdown plus reviewer notes.
  **Revise with notes** sends the draft (with any edits) and the notes back
  to Gemini, which writes a revision from the same excerpts as a new turn.
  **Approve and download** saves the memo with an approval stamp, the date,
  the notes, and whether the reviewer edited it.
- **Search only** shows the closest excerpts without calling Gemini, so it
  needs no key and uses none of the daily quota.
- The composer sets the number of excerpts and turns reranking on or off.
  Each question is answered on its own: earlier turns are not sent to the
  model. **New chat** clears the page. **Download .md** saves an answer with
  its sources.
- Math is typeset with KaTeX from a CDN (shown as plain TeX when offline).
- Background photo: green aurora over Snæfellsnes, Iceland, by Jack Anstey on
  [Unsplash](https://unsplash.com/photos/MiUyKAHP90s) (Unsplash License).

### Python

```python
from src.rag import answer_question, citation_warning
from src.memo import build_memo, memo_document

result = answer_question("How does Self-RAG decide when to retrieve?")
print(result["answer"])
for s in result["sources"]:
    print(s["n"], s["paper_title"], s["page_start"], s["page_end"])
if warning := citation_warning(result["citations"]):  # invalid [S#] or no citations
    print("warning:", warning)

memo = build_memo("LoRA for fine-tuning large models")
print(memo["passed"], [c for c in memo["checks"] if not c["ok"]])  # automatic checks
print(memo_document(memo))                             # Markdown with a Sources list
```

Optional claim verification from Python:

```python
from src.rag import answer_question

result = answer_question("How does LoRA reduce trainable parameters?", verify=True)
print(result["answer"])
print(result["verification"])
```

By default the answer result retains `question`, `answer`, `sources` and `citations`. Enabling verification adds `verification`, containing `valid` and `claims`; each claim has `claim`, `source_numbers` and `status`. Verification is currently exposed in the CLI and Python API, not added to the browser or memo workflow by this change.

Retrieval on its own (no API key):

```python
from src.retriever import get_retriever

retriever = get_retriever(k=5, rerank=True)
for doc in retriever.invoke("How does LoRA reduce trainable parameters?"):
    print(doc.metadata["paper_title"], doc.metadata["page_start"], doc.page_content[:80])
```

Each result is a LangChain `Document`. `page_content` holds the chunk text, and
`metadata` holds `chunk_id`, `paper_id`, `paper_title`, `page_start`,
`page_end`, `similarity`, and `rerank_score` (when reranking is on).

Lower-level building blocks, for experiments with other chunk settings:

```python
from src.data_io import load_pages
from src.cleaning import clean_pages
from src.chunking import ChunkingConfig, build_chunks
from src.knowledge_base import build_knowledge_base, search

chunks = build_chunks(clean_pages(load_pages()), ChunkingConfig(chunk_size=256, chunk_overlap=32))
collection = build_knowledge_base(chunks)          # one collection per chunk config
for r in search(collection, "What is the role of retrieval in RAG?", k=5, rerank=True):
    print(r["paper_title"], r["page_start"], r["similarity"])
```

## Configuration

API keys and model choice live in `.env` (gitignored; copy `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | none | Gemini key (default provider) |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Gemini model name |
| `LLM_PROVIDER` | `gemini` | Set to `openrouter` to use the fallback provider |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | none | Only for the OpenRouter fallback |

Pipeline defaults (in code):

| Setting | Default | Where | Why |
|---|---|---|---|
| Chunk size / overlap | 512 / 64 tokens, page scope | `ChunkingConfig` | Best page-level hit rate with reranking in the November eval |
| Embedding model | `BAAI/bge-small-en-v1.5` | `src/embedding.py` | Small, fast on CPU, strong retrieval for its size |
| Excerpts to the model (`k`) | 5 | `src/retriever.py` | A few corroborating excerpts without crowding the prompt |
| Reranking | on, pool of 40 | `src/retriever.py` | 36/40 page hits at 5 vs 35/40 with a pool of 20; costs about 2.9 s per question on a laptop CPU vs 1.4 s |
| Reranker | `ms-marco-MiniLM-L-12-v2` | `src/knowledge_base.py` | Local, no API calls |
| LLM temperature | provider default | `src/rag.py` | Google recommends leaving Gemini 3 models at their default |
| Retries | up to 4 attempts, exponential backoff | `src/rag.py` | Rate limits and 5xx only; daily quota and bad keys fail fast |

## Data and exploration

### Datasets

| Dataset | Source | Size | Structure |
|---|---|---|---|
| `data/curated_papers_text.json` | Provided by Zayi: text extracted from 10 public ArXiv papers | 10 papers, 218 pages, about 123,000 words (0.8 MB) | One record per paper (`id`, `title`, `category`, `pdf_url`, `total_pages`) with a list of `pages` (`page_number`, `text`) |
| `data/ground_truth_qa.json` | Provided by Zayi | 40 questions, 4 per paper | `question`, `ground_truth_answer`, `expected_section`, `key_keywords` |
| `data/eval/ground_truth_pages.json` | Added by the team | 40 labels | The page(s) holding each answer's evidence, with a note per question |

The papers span ten topics: RAG, a RAG survey, Self-RAG, Corrective RAG,
ReAct agents, long-context use ("Lost in the Middle"), RAG evaluation
(Ragas), LoRA, FlashAttention and dense passage retrieval. They range from 8
to 34 pages.

Other files under `data/`:

- `curated_papers_text_corrected.json`: the same papers with corrupted
  figure pages fixed (used automatically when present; see `src/data_io.py`)
- `cleaned_papers_text.json`: cleaned per-page output from the preprocessing
  notebook
- `eval_queries_sample.json`: the smaller labeled query set used for the
  September chunking sweep
- `eval/`: evaluation outputs and reports

### Preprocessing, cleaning and assumptions

- **Source data is never modified.** Fixes go into separate files, so
  `curated_papers_text.json` stays exactly as provided.
- **Corrupted figure text repaired.** Three figure spans in the ReAct paper
  came out of the PDF with a broken font encoding (every character shifted by
  a constant). They were decoded and checked against images of the pages
  (`notebooks/02_text_preprocessing.ipynb`).
- **Extraction artifacts cleaned** (`src/cleaning.py`): ligatures, control
  characters left by failed math glyphs, stray Windows-1252 bytes, and words
  hyphenated across line breaks. Cleaning is deliberately conservative:
  technical symbols and numbers are kept.
- **Metadata kept on every chunk**: paper id, title, category and page, so any
  answer can cite its page.
- **Reference lists kept.** A teammate tested dropping everything after each
  paper's References heading. It gave no measurable retrieval benefit, so the
  extra preprocessing was not adopted.
- **Assumptions:** the extracted text is in reading order, and tables are
  flattened into plain text. The second one matters: one memo error (see
  [Discussion](#discussion-and-reflection)) came from reading the wrong row of
  a flattened table.

### What exploration showed

![Histogram of words per page: most pages hold 400 to 800 words, with a mean of 562; five pages exceed 1,000 words, four of them the RAG survey's reference list](assets/readme/eda_words_per_page.png)

**Page length varies widely, so pages are not good retrieval units on their
own.** Most pages hold 400–800 words (mean about 560), but some are short
section ends and the longest are dense reference lists: four of the five
pages over 1,000 words are the RAG survey's bibliography. This is why text is
split into chunks rather than indexed one page at a time, and why each chunk
still records its page.

![Two histograms: 61 percent of 400-word chunks exceed the 512-token limit, while every final token-sized chunk fits](assets/readme/eda_chunk_tokens.png)

**Word counts badly underestimate length in model tokens.** Our first
chunks were 400 words with 80 words of overlap. Measured with the embedding
model's tokenizer, 61% of them ran past its 512-token limit, and anything
past the limit is cut off without a warning. Technical text (formulas,
numbers, citations) splits into many tokens per word. Sizing chunks with the
model's own tokenizer fixed it: the final 553 chunks all fit, the largest at
510 tokens.

Other findings that shaped the design:

- **The right paper is easy; the right page is hard.** October's search found
  the right paper in the top 5 for 38 of 40 questions but the right page for
  only 31, so we labelled evidence pages and measured at page level from then on.
- **Some questions don't name their paper.** "The paper" in one question
  meant CRAG, but search went to the RAG survey. With ten related papers,
  wording overlaps a lot.

Figures are regenerated by `python scripts/make_readme_figures.py` (no API
calls). The notebooks below hold the full exploration.

## Notebooks

- `notebooks/01_data_exploration.ipynb`: dataset inspection and EDA
- `notebooks/02_text_preprocessing.ipynb`: cleaning and normalization
- `notebooks/03_text_chunking.ipynb`: chunking experiments and statistics
- `notebooks/04_knowledge_base.ipynb`: embedding, ChromaDB indexing, sample searches

For a notebook kernel: `python -m ipykernel install --user --name zayi-rag`.

## Results and key findings

To evaluate the effectiveness of the optimized RAG system, we conducted
a comparative end-to-end evaluation using the same 40 ground-truth
questions provided by Zayi. Both the October baseline (vector search only)
and the final pipeline (FlashRank reranking over 40 candidates) used
Gemini 3.5 Flash-Lite to maintain a consistent model configuration.

The final pipeline demonstrated measurable improvements across retrieval
accuracy, citation reliability, and answer correctness. Weighted answer
quality increased from 78.75% to 87.5%, while page-level retrieval accuracy
improved from 77.5% to 92.5%. These results demonstrate the overall
effectiveness of the optimized pipeline, although the evaluation does not
isolate the individual impact of each architectural improvement.

![Grouped bar chart comparing October and final runs: fully correct 27 to 32, answer cites an evidence page 30 to 36, right page in top 5 31 to 37, all citation labels valid 37 to 39](assets/readme/results_oct_vs_final.png)

| Metric (out of 40 questions) | October baseline | Final pipeline |
|---|---:|---:|
| Right paper in the top 5 | 38 | 39 |
| Right **page** in the top 5 | 31 | 37 |
| Right page ranked **first** | 11 | 23 |
| Answer cites a page holding the evidence | 30 | 36 |
| All citation labels valid | 37 | 39 |
| Fully correct / partly correct / wrong | 27 / 9 / 4 | **32 / 6 / 2** |
| Weighted answer quality (correct = 1, partial = 0.5) | 78.75% | **87.50%** |
| Keyword recall vs reference answers | 0.68 | 0.71 |

Overall, the final pipeline achieved an 8.75 percentage-point improvement
in weighted answer quality, a 15 percentage-point improvement in page-level
retrieval accuracy, and a 50% reduction in incorrect answers compared
with the October baseline.

Triage memos, one per paper (Gemini 3.5 Flash, same retrieval settings):

| Metric | Result |
|---|---:|
| Passed all three automatic checks | 10/10 |
| Citation precision (cited sources that match a retrieved excerpt) | 47/47 |
| Usable as is / after small edits / needs real changes | 4 / 4 / 2 |
| First-pass approval rate (as is + small edits) | **8/10** |

Key findings:

1. **Retrieval decides answer quality.** When the right page was retrieved,
   32 of 37 answers were fully correct; when it wasn't, none of the 3 were.
2. **Reranking was the single biggest improvement.** It doubled how often the
   answer's page came first (11 → 23) for about 3 seconds per question on a
   laptop and no API calls.
3. **Valid citations are not the same as correct claims.** Every memo passed
   its automatic checks, yet one still quoted a wrong number. That is why the
   human review step is part of the design, not an extra.

Correctness grades and memo verdicts were an AI-assisted first pass and still
need a human check; the retrieval and citation numbers are computed by script.
Full reports: [final evaluation](data/eval/final_evaluation_report.md),
[memo evaluation](data/eval/memo_evaluation_report.md),
[retrieval tuning](data/eval/retrieval_tuning_report.md).

## Evaluation and reproducing the numbers

The repository contains the evaluation inputs and scripts. For reproducibility, record the Git commit, Python version, installed dependencies (`python -m pip freeze`), corpus, provider/model, retrieval settings and verification setting. Dependencies use minimum versions rather than a fully pinned lockfile; generated answers and manual grades may vary across runs. The retrieval
evaluations make no API calls. The end-to-end evaluation uses one Gemini call
per question.

| Result | Report | Command | API calls |
|---|---|---|---|
| Chunk-size sweep, September (sample query set) | `data/eval/sweep_results.json` | `python scripts/run_retrieval_sweep.py` | 0 |
| Reference-page filtering experiment | printed | `python scripts/test_reference_filtering.py` | 0 |
| End-to-end baseline, October: 27 correct / 9 partial / 4 wrong of 40; paper hit@5 95%; citation validity 92.5% under the updated evaluation criteria (originally reported as 100%) | [`evaluation_report.md`](data/eval/evaluation_report.md) | `python scripts/evaluate_rag.py --limit 40`, then `python scripts/generate_eval_report.py` | 40 |
| Page-level retrieval and reranking, November: page hit@5 0.78 without rerank → 0.90 with a pool of 40 | [`retrieval_tuning_report.md`](data/eval/retrieval_tuning_report.md) | `python scripts/run_gt_retrieval_eval.py` | 0 |
| Final end-to-end evaluation, December: 32 correct / 6 partial / 2 wrong of 40 (AI-assisted grades, pending human review); page hit@5 37/40 | [`final_evaluation_report.md`](data/eval/final_evaluation_report.md) | `evaluate_rag.py` as in the notes below, then `python scripts/compare_evaluations.py` | 40 |
| Triage memos, December: 10/10 pass the automatic checks; 8/10 approved as is or after small edits (AI-assisted verdicts, pending human review) | [`memo_evaluation_report.md`](data/eval/memo_evaluation_report.md) | `python scripts/evaluate_memos.py --resume`, then `--report` | 10 |

Ground truth: `data/ground_truth_qa.json` (40 questions, 4 per paper, with
reference answers and keywords). `data/eval/ground_truth_pages.json` labels
the page(s) holding each answer's evidence.

Notes for a faithful rerun:

- `evaluate_rag.py` defaults reproduce the October baseline: reranking off,
  results in `data/eval/rag_evaluation.json`. That run used a Flash-Lite
  model, so for a like-for-like repeat set `GEMINI_MODEL` (or `--model`) to
  that model. The tuned pipeline runs with `--rerank` (pool 40, k = 5); write
  it to another file with `--output` so the October results stay intact.
- Besides paper-level hit@5, each record now includes page-level hit@5,
  evidence-page citation coverage, and citation validity under stricter
  evaluation criteria. Answers with missing citations are classified as
  invalid. Applying these criteria consistently to both evaluations
  recalculated the October citation validity from 100% to 92.5% (37/40),
  compared with 97.5% (39/40) for the final pipeline. This ensures a fair
  and consistent comparison between the two evaluation runs.
- Answer correctness is assessed against the ground-truth reference
  answers using a standardized scoring methodology: fully correct = 1,
  partially correct = 0.5, and incorrect = 0. The final evaluation used
  AI-assisted grading, with individual scores and explanations documented
  in `data/eval/final_manual_scores.json`. These preliminary assessments
  remain subject to independent human validation. Retrieval metrics and
  citation validity are computed programmatically, ensuring consistent
  and reproducible quantitative comparisons. Any new evaluation run
  requires reassessment of answer correctness before generating the
  corresponding evaluation report.
- 40 calls may exceed the configured provider/model daily quota. `--resume` skips
  questions already answered with the same settings, and a run stops cleanly
  when the daily quota runs out, so it can be split across days:
  `python scripts/evaluate_rag.py --limit 40 --rerank --model gemini-3.5-flash-lite --output data/eval/final_rag_evaluation.json --resume`.
  Keep `--model`: with another model the saved answers count as different
  settings, and the run replaces them. Use a new `--output` for experiments.
- Vector search gives the same results on every machine, but FlashRank scores
  can differ slightly between platforms. That can reorder close candidates:
  page hit@5 with a pool of 40 is 36/40 in the November sweep (macOS) and
  37/40 in the final run (Windows); the difference is question 29.

### Final evaluation and project handoff artifacts

The final evaluation artifacts provide a comprehensive record of system
performance, answer correctness, retrieval effectiveness, citation
reliability, and identified limitations. These files support transparent
evaluation, reproducibility, and future development of the RAG system.

| Artifact | Description |
|---|---|
| [Final RAG Evaluation](data/eval/final_rag_evaluation.json) | Complete results for all 40 ground-truth questions, including generated answers, retrieved sources, and evaluation metrics. |
| [Final Answer Correctness Scores](data/eval/final_manual_scores.json) | Individual AI-assisted correctness assessments and explanations for the 40 evaluated answers, pending independent human validation. |
| [October vs. Final Performance Comparison](data/eval/final_comparison.json) | Quantitative comparison of baseline and final pipeline performance across retrieval, citation validity, and answer quality. |
| [Final Evaluation and Handoff Report](data/eval/final_evaluation_report.md) | Comprehensive evaluation findings, regression testing results, failure analysis, system limitations, and recommendations for future improvements. |

Together, these artifacts establish a documented performance benchmark
for future iterations and provide the project sponsor with a clear
technical foundation for continued development.

## Discussion and reflection

**What worked, and why**

- **Measuring the right thing.** Paper-level hit rates looked excellent (95%)
  and hid the real problem. Labelling the evidence page for each question
  showed where retrieval failed and made every later improvement measurable.
- **Fixing chunk size at the source.** Counting chunk length in the embedding
  model's own tokens removed a silent loss of text that word counts would
  never have shown.
- **Two-stage retrieval.** A fast but rough vector search for a shortlist,
  then a precise cross-encoder to pick the best five, gave the largest gain
  for the least cost.
- **A simple, testable pipeline.** Keeping it linear, and testing every stage
  with small in-memory stores and fake LLMs, let us change chunking,
  retrieval and prompts quickly without breaking the app, and without
  spending API quota on tests.
- **Citations designed to be checked.** Excerpts are labelled `[S1]`–`[S5]`
  (not `[1]`, which the papers already use for their own references), so
  every label can be validated automatically and clicked through to its page.

**What didn't work, and why**

- **Answers split across chunks.** On two Ragas questions the right page was
  found, but the formula's second step sat in the next chunk, so the answer
  was incomplete.
- **Questions that don't name their paper.** "The paper" meant CRAG, but
  search went to the RAG survey. With ten closely related papers, ambiguous
  wording sends retrieval to the wrong one.
- **Ranking misses.** For two questions the evidence page never reached the
  top 5, even with reranking.
- **Checks that look at labels, not meaning.** The FlashAttention memo passed
  every check yet reported 3.0 training days where the paper says 3.6: the
  excerpt ended one table row too early. Label checks can't catch that; the
  optional claim verifier can in principle, but we have not measured its
  accuracy yet.
- **API limits shaped the process.** The Gemini free tier allows about 20
  requests a day, so a 40-question evaluation had to be spread across days.
  We made the evaluation resumable instead of paying for more quota.
- **Things we tried and dropped:** smaller chunks (256 and 384 tokens) did not
  beat 512 once reranking was on; removing reference sections gave no
  measurable benefit; ROUGE/BLEU were left out because they score wording,
  not correctness.

## Next steps

1. **Finish the stretch goals.** Add LangGraph self-correction, so the system
   retries retrieval or rewrites its draft when a check fails, alongside the
   human review step that already exists.
2. **Make it model-agnostic.** Prompts, retries and the evaluation were tuned
   and measured on Gemini. OpenRouter already works as a fallback; next is a
   provider-neutral setup that also covers local models, and running the same
   40-question evaluation on several models to compare quality and cost.
3. **Fix the failures we found:** fetch the neighbouring chunk with each hit,
   ask which paper is meant (or filter by paper) when a question doesn't say,
   and combine keyword and vector search for ranking misses.
4. **Check meaning, not just labels.** Measure the claim verifier against
   human judgments, then run it on memos before they reach the reviewer.
5. **Human-grade the results.** Replace the AI-assisted grades and memo
   verdicts with reviews by Zayi engineers, and grow the test set beyond 40
   questions.
6. **Scale to internal documents.** Load Zayi's own documents through the
   same pipeline and test retrieval as the corpus grows.

## Testing

```bash
python -m pytest tests/ -q
python -m pytest tests/test_cli.py tests/test_claim_verification.py -q
```

### Final regression testing results

The final comprehensive regression test suite was executed on Windows
using Python 3.12.10 following the completion of the final evaluation
and project handoff milestone.

| Testing metric | Final result |
|---|---:|
| Total tests | 231 |
| Passed | 230 |
| Failed | 0 |
| Skipped | 1 |
| Pass rate (excluding skipped tests) | 100% |
| Execution time | 129.09 seconds |
| Python version | 3.12.10 |
| Operating system | Windows |

The only skipped test was the JavaScript syntax validation test because
Node.js was unavailable in the testing environment. No executed tests
failed during the final regression run.

The automated test suite provides coverage across the following areas:

- Data loading, text cleaning, and preprocessing.
- Token-aware chunking and page-level metadata preservation.
- Embedding generation, vector storage, and retrieval.
- Knowledge base freshness and automatic rebuilding.
- Citation validation and API retry mechanisms.
- Optional claim-level verification and factual grounding.
- Python CLI functionality and argument validation.
- Triage memo generation, validation, and revision.
- Browser application rendering and JavaScript syntax validation.

The suite uses small in-memory ChromaDB collections, real embedding
and reranking models, and simulated LLM responses. No LLM API key or
API quota is required. Once the models are cached, the tests can also
run offline.

The successful regression run demonstrates that the implemented
enhancements maintained compatibility with existing functionality
across all executed tests.

Detailed testing results are available in the
[Final Evaluation and Handoff Report](data/eval/final_evaluation_report.md).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `429` / "daily API quota is used up" | Check the current quota for your Gemini project and model. Use `--retrieve-only` or **Search only** meanwhile, set another `GEMINI_MODEL`, or switch to OpenRouter in `.env`. Per-minute limits are retried automatically. |
| "No Gemini API key found" / `401` / `403` | `.env` is missing or the key is wrong. It must sit in the repo root (next to `README.md`). |
| `NoSuchFile` or ONNX errors from FlashRank | A corrupted reranker download. The code deletes and re-downloads it once automatically; if it persists, delete `~/.cache/flashrank` and rerun. |
| Slow first question | Models load on first use (a few seconds), and the first ever run builds `chroma/` (about a minute). |
| Stale or odd results after changing data or chunking | The store rebuilds itself when the corpus hash changes. To force it: `get_retriever(rebuild=True)`, or delete `chroma/`. |
| `ModuleNotFoundError: src` in a notebook or script | Run from the repo root, or `export PYTHONPATH="$PWD"`. |
| `ModuleNotFoundError` for a package | The virtual environment isn't active, or `requirements.txt` changed: `pip install -r requirements.txt`. |
| Import errors or very slow imports in a OneDrive virtual environment | Try a fresh Python 3.12 environment outside OneDrive and reinstall requirements. |
| JavaScript syntax test skipped | Install Node.js if authorized and ensure `node --version` works in the terminal. |
| Port 7860 in use | `python scripts/app.py --port 8000` |
| Math shows as raw TeX in the app | KaTeX loads from a CDN; it needs an internet connection. |

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── pytest.ini                    # test discovery and import path
├── .env.example                  # copy to .env for API keys (gitignored)
├── Challenge-Project-Overview.md
├── Progress.md
├── FindingsOnResearchPapers.md
├── Getting-Started-for-Fellows.md
├── assets/                       # app logo and background photo
│   └── readme/                   # README figures (scripts/make_readme_figures.py)
├── data/
│   ├── curated_papers_text.json
│   ├── curated_papers_text_corrected.json
│   ├── cleaned_papers_text.json
│   ├── ground_truth_qa.json
│   ├── eval_queries_sample.json
│   ├── eval/                     # reports, page labels, raw results
│   ├── images/
│   └── processed/
├── notebooks/                    # 01-04, see above
├── scripts/
│   ├── app.py
│   ├── ask.py
│   ├── compare_evaluations.py
│   ├── evaluate_memos.py
│   ├── evaluate_rag.py
│   ├── generate_eval_report.py
│   ├── make_readme_figures.py
│   ├── run_gt_retrieval_eval.py
│   ├── run_rag.py
│   ├── run_retrieval_sweep.py
│   └── test_reference_filtering.py
├── src/
│   ├── data_io.py
│   ├── cleaning.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── knowledge_base.py
│   ├── retriever.py
│   ├── retrieval_eval.py
│   ├── rag.py
│   ├── memo.py
│   └── ui.py
├── tests/                        # one file per module, plus citation, retry, claim verification and CLI tests
└── chroma/                       # local vector store, generated at runtime (gitignored)
```

## Project context and status

- Host organization: Zayi. Challenge advisor: Jose Ambrosio.
- Program: Break Through Tech AI Studio, Fall 2026.
- Goal: let engineers query dense research papers, find the right passages
  and pages, and draft structured technical memos with citations that need
  minimal correction by the reviewing engineer.

| Milestone | Status |
|---|---|
| September: data review, EDA, cleaning, chunking, embeddings + ChromaDB | Done |
| October: retriever and baseline RAG pipeline, end-to-end evaluation | Done |
| November: page-level retrieval eval, reranking, citation reliability, browser app, triage memos with review | Done |
| December: final 40-question evaluation with the tuned pipeline, memo evaluation, project handoff | Done |

Stretch goals from the project brief:

1. Local reranking with FlashRank: **done** (on by default).
2. Gradio UI with a human-in-the-loop approval step: **done** (memo review).
3. Deterministic evaluation: **done** for retrieval (hit@k, MRR, page-level
   hits) and citation validity, plus keyword recall. ROUGE/BLEU are not used,
   because exact-overlap scores reward wording rather than correctness.
4. Agentic self-correction with LangGraph: not started. The memo revision
   loop is a human-driven version of the same idea.

## License

This project was developed in partnership with Zayi as part of Break Through
Tech AI Studio (Fall 2026). It is not released under an open-source license:
the code and documentation are shared to document the team's work, and reuse
beyond that requires permission from Zayi and the team. The papers in `data/`
remain the work of their authors and are available on ArXiv; the app's
background photo is credited above under its Unsplash License.

## References

- Retrieval-Augmented Generation for Large Language Models: A Survey
- Dense Passage Retrieval for Open-Domain Question Answering
- Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection
- FlashAttention
- LoRA
- RAGAS
- ChromaDB documentation
- LangChain RAG documentation
