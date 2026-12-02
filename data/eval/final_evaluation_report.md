
# Milestone 3 - Task 5: Final Evaluation, Testing and Project Handoff

**Project:** Zayi-1B Agentic Internal Knowledge System for R&D
**Evaluation date:** December 1, 2026
**Evaluated commit:** 5be24caf7f664f12cb037efa5e51b22068e9a6f6
**Branch:** main

## 1. Executive Summary

The final evaluation measures the performance of the improved
Retrieval-Augmented Generation (RAG) system against the October
baseline using the same 40-question evaluation dataset.

The final system successfully processed all 40 questions without
request failures. Improvements were observed across paper retrieval,
page retrieval, evidence-page citations, citation validity, keyword
recall, and answer quality.

Weighted answer quality increased from 78.75% to 87.50%, while
fully correct answers increased from 27 to 32 out of 40.

Claim-level verification was also implemented and integrated into
the Python CLI as an optional feature.

## 2. Evaluation Methodology

### Dataset

- 40 ground-truth questions.
- 10 research papers.
- Four evaluation questions per paper.
- Expected answers, paper identifiers, and evidence-page labels.

### Final System Configuration

| Component | Configuration |
|---|---|
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector database | ChromaDB |
| Similarity metric | Cosine similarity |
| Chunk size | 512 tokens including special tokens |
| Chunk overlap | 64 tokens |
| Chunking scope | Page-level |
| Reranker | FlashRank ms-marco-MiniLM-L-12-v2 |
| Retrieval candidate pool | 40 |
| Final retrieved passages | 5 |
| Generation model | gemini-3.5-flash-lite |
| Claim verification | Disabled during benchmark |
| Python version | 3.12.10 |

The October baseline used vector retrieval without reranking.
The final evaluation enabled reranking with a candidate pool of
40 passages and retained the top five passages for generation.

Claim verification was disabled during the benchmark to maintain
comparability with the earlier answer-generation workflow.
Its functionality was tested separately.

### Answer Quality Rubric

- Correct: 1.0 point.
- Partially correct: 0.5 points.
- Incorrect: 0.0 points.

Weighted answer quality is calculated as:

    (Correct + 0.5 * Partial) / Total Questions

Final answer-quality grades were produced through AI-assisted
comparison of generated answers against supplied ground-truth
answers. These grades are preliminary and have not undergone
independent human validation or comprehensive verification
against the original research papers.

## 3. October Baseline vs. Final Evaluation

| Metric | October | Final | Change |
|---|---:|---:|---:|
| Successful requests | 40/40 | 40/40 | No change |
| Paper Hit@5 | 95.0% | 97.5% | +2.5 pp |
| Page Hit@5 | 77.5% | 92.5% | +15.0 pp |
| Evidence-page citation | 75.0% | 90.0% | +15.0 pp |
| Citation validity | 92.5% | 97.5% | +5.0 pp |
| Average keyword recall | 68.3% | 71.0% | +2.7 pp |
| Fully correct answers | 27/40 | 32/40 | +5 |
| Partially correct answers | 9/40 | 6/40 | -3 |
| Incorrect answers | 4/40 | 2/40 | -2 |
| Fully correct accuracy | 67.5% | 80.0% | +12.5 pp |
| Weighted answer quality | 78.75% | 87.50% | +8.75 pp |

pp = percentage points.

October and final automated metrics were recalculated using the
same current scoring implementation in compare_evaluations.py.

The recalculated October citation-validity result differs from
the original October report because the current validation rules
also account for missing citations.

The comparison script displays the rounded October weighted score
as 78.7%. The exact rubric-based score is 78.75%.

### Key Improvements

- Expected-paper retrieval improved from 38 to 39 questions.
- Expected-page retrieval improved from 31 to 37 questions.
- Evidence-page citations improved from 30 to 36 questions.
- Fully correct answers increased from 27 to 32.
- Incorrect answers decreased by 50%.
- Weighted answer quality improved by 8.75 percentage points,
  equivalent to approximately 11.1% relative improvement.

These results describe overall system improvement between the
two runs. They do not isolate the causal contribution of any
individual architectural or configuration change.

## 4. Final Answer Quality Distribution

| Classification | Count | Percentage |
|---|---:|---:|
| Correct | 32 | 80.0% |
| Partially correct | 6 | 15.0% |
| Incorrect | 2 | 5.0% |
| Total | 40 | 100.0% |

### Partially Correct Questions

Questions 2, 8, 17, 26, 28, and 39.

### Incorrect Questions

Questions 13 and 25.

### Changes in Answer Quality

| Question | October | Final |
|---|---|---|
| 8 | Incorrect | Partial |
| 9 | Partial | Correct |
| 16 | Incorrect | Correct |
| 19 | Partial | Correct |
| 23 | Partial | Correct |
| 26 | Correct | Partial |
| 27 | Partial | Correct |
| 29 | Partial | Correct |

Seven questions improved, one question regressed, and the
remaining 32 questions retained their previous classifications.

## 5. Claim-Level Verification

Milestone 3 Task 3 introduced an optional claim-verification
layer that evaluates whether generated claims are supported
by their cited source passages.

The implementation includes:

- Sentence-based claim extraction.
- Citation identifier extraction and validation.
- Verification against cited passage content.
- Detection of missing and invalid citations.
- Structured verification results.
- Conservative handling of verification failures.

Verification classifications include:

- supported
- contradicted
- insufficient_evidence
- missing_citation
- invalid_citation

The verification feature is available through the Python CLI
using the --verify argument.

Verification remains optional to preserve existing behavior
and avoid unnecessary additional LLM requests.

Seventeen automated claim-verification tests were added.

A live CLI demonstration using a LoRA-related question
successfully verified two out of two extracted claims.

This demonstration confirms functional integration but does
not establish general claim-verification accuracy.

## 6. Python CLI and Architecture Integration

Milestone 3 Task 4 integrated claim verification into the
existing Python CLI and updated technical documentation.

Implemented improvements include:

- Optional --verify CLI argument.
- Claim-level verification summaries.
- Warnings for unsupported or invalid claims.
- Validation of incompatible CLI arguments.
- Error handling for retrieval initialization and generation.
- Preservation of existing retrieval-only and memo workflows.
- Updated setup, usage, and reproducibility documentation.

Nineteen additional CLI tests were introduced.

Verification warnings inform the user that an answer requires
review. They do not automatically suppress or rewrite answers.

## 7. Knowledge Base Diagnostics

The indexed ChromaDB collection was inspected following a
non-blocking tokenizer-length warning during evaluation.

| Diagnostic | Result |
|---|---|
| Collection | papers_dcd1d776 |
| Total indexed chunks | 553 |
| Chunks with token-count metadata | 553 |
| Maximum recorded content tokens | 510 |
| Chunks exceeding 510 content tokens | 0 |
| Recorded token-budget compliance | 100% |

The embedding model permits 512 tokens, including special
tokens. The chunking implementation reserves space for these
special tokens.

All stored chunks comply with the recorded content-token budget.

A tokenizer warning reported a sequence of 648 tokens during
evaluation initialization. One possible explanation is that
longer text was tokenized for length measurement before splitting.

The exact origin of the warning was not independently confirmed.
However, no oversized stored chunks were detected and all
40 evaluation requests completed successfully.

No chunking or embedding changes were made following this
diagnostic.

## 8. Failure Root Cause Analysis

### Question 13: RAG Mathematical Formulation

Expected paper: Corrective Retrieval Augmented Generation
(arXiv: 2401.15884).

Expected evidence page: 3.

The retrieved passages came from the RAG survey and RAGAS
papers rather than the expected CRAG paper.

The question refers to "the paper" without explicitly naming
the intended research paper, making the query ambiguous in a
multi-paper knowledge base.

Classification: retrieval failure and query ambiguity.

The generated response acknowledged that the requested
mathematical formulation was absent from the supplied excerpts.

Recommended improvement: paper-aware retrieval, clarification
of ambiguous questions, and improved mathematical retrieval.

The reference mathematical formulation should also be checked
against the original paper before future benchmark revisions.

### Question 25: RAGAS Faithfulness Score

Expected paper: RAGAS (arXiv: 2309.15217).

Expected evidence page: 3.

The system retrieved chunk:

    2309.15217_dcd1d776_c0005

This chunk describes the definition of faithfulness and the
initial extraction of individual statements.

The required formula is stored in the adjacent chunk:

    2309.15217_dcd1d776_c0006

The second chunk contains the final faithfulness calculation:

    F = Number of supported statements / Total statements

The required evidence exists in the knowledge base but was
not included in the retrieved top-five passages.

Classification: chunk-level retrieval failure.

### Question 26: RAGAS Faithfulness Estimation

The system retrieved the same first RAGAS chunk as Question 25.

The first chunk describes statement extraction, while the
adjacent chunk describes verification of those statements
against the retrieved context.

The generated answer correctly described the first step but
could not provide the second step.

Classification: incomplete evidence retrieval.

### Root Cause Conclusion

The investigated failures demonstrate that retrieving the
correct paper or page does not guarantee that the exact
required evidence is available to the generation model.

No critical execution bug was identified during this
investigation.

The evaluated architecture was preserved rather than
introducing untested retrieval changes immediately before
project handoff.

## 9. Testing and Reliability

The full regression suite following Task 4 integration
produced the following results:

| Test Metric | Result |
|---|---:|
| Passed | 230 |
| Failed | 0 |
| Skipped | 1 |
| Claim-verification tests added | 17 |
| CLI tests added | 19 |
| Successful evaluation requests | 40/40 |
| Evaluation request failures | 0 |

The skipped test validates JavaScript syntax in the UI.
Node.js was unavailable in the Windows development environment.

An attempted Node.js installation was unsuccessful because
of a download-related error.

Consequently, JavaScript syntax validation remains an
outstanding environment-dependent check.

The final regression suite was rerun successfully before
committing the Task 5 deliverables.

Final regression results:
- Passed: 230
- Failed: 0
- Skipped: 1
- Execution time: 129.09 seconds (2 minutes, 9.09 seconds).

The previously documented Node.js limitation remains.

## 10. Known Limitations

### Retrieval Granularity

Relevant information may be distributed across multiple
adjacent chunks, as demonstrated by Questions 25 and 26.

### Query Ambiguity

Questions that do not identify their intended research paper
may retrieve passages from unrelated papers discussing
similar concepts.

### Reranking Truncation

The FlashRank reranker processes the query and passage
together within a 512-token sequence limit.

Long query-passage combinations may therefore lose information
near the end of the passage during reranking.

### Citation Validity vs. Claim Support

Citation-label validity does not establish that the cited
passage substantively supports every generated claim.

The optional claim-verification layer addresses this issue,
but its semantic accuracy requires further evaluation.

### Claim Extraction

The current claim extractor uses sentence-based segmentation
rather than comprehensive atomic claim decomposition.

Complex sentences may contain multiple factual assertions
that require separate verification.

### Evaluation Scope

The benchmark contains 40 questions from a fixed corpus
of 10 research papers.

Results may not generalize to larger document collections,
unseen questions, or production workloads.

### Grading Limitations

The final answer-quality classifications are AI-assisted.
Independent human review is recommended before treating
these classifications as definitive accuracy measurements.

### Environment Reproducibility

The project uses dependency requirements rather than a fully
pinned environment lockfile. Dependency and model updates
may affect reproducibility.

### Evaluation Coverage

The benchmark evaluates the standard RAG answer workflow.
It does not independently establish memo quality, claim
verification accuracy, or final Gradio UI readiness.

## 11. Recommended Future Improvements

1. Introduce adjacent-chunk retrieval to recover evidence
   distributed across neighboring chunks.

2. Add paper-aware retrieval and clarification of ambiguous
   questions.

3. Improve retrieval of mathematical equations and technical
   definitions.

4. Evaluate alternative chunk sizes and reranking strategies.

5. Improve sentence-based extraction into atomic claims.

6. Create a dedicated claim-verification accuracy benchmark.

7. Independently validate AI-assisted answer-quality grades.

8. Complete JavaScript syntax validation in an environment
   with Node.js installed.

9. Expand evaluation to additional research papers and
   unseen questions.

10. Record exact dependency versions and model revisions
    for stronger reproducibility.

## 12. Reproducibility Instructions

### Environment Setup

    python -m venv venv

Activate the virtual environment.

Windows PowerShell:

    .\venv\Scripts\Activate.ps1

macOS/Linux:

    source venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt
    python -m pip install pytest

Configure the required LLM provider credentials using
.env.example and the project README.

Do not commit API keys or the local .env file.

### Run Standard RAG Query

    python scripts/ask.py "How does LoRA reduce trainable parameters?"

### Run Query with Claim Verification

    python scripts/ask.py "How does LoRA reduce trainable parameters?" --verify

### Run Retrieval-Only Query

    python scripts/ask.py "How does LoRA reduce trainable parameters?" --retrieve-only

### Run Final Evaluation

    python scripts/evaluate_rag.py --limit 40 --rerank --rerank-pool 40 --k 5 --model gemini-3.5-flash-lite --output data/eval/final_rag_evaluation.json --resume

The Gemini provider must be configured for this command.

The --resume option reuses completed records from a compatible
evaluation configuration. Use a separate output filename for
a fresh experiment to preserve existing evaluation results.

### Compare October and Final Results

    python scripts/compare_evaluations.py

The comparison script uses saved evaluation results and answer
grades without requiring additional LLM requests.

### Run Regression Tests

    python -m pytest tests/ -q --tb=short

### Launch Browser Interface

    python scripts/app.py

Open the local URL displayed in the terminal.

The existing Gradio interface supports interactive questions,
source citations, retrieval-only queries, and technical memo
workflows. Final UI integration and acceptance testing remain
part of the separately assigned Task 6.

## 13. Final Demo Plan

### Demonstration 1: Standard RAG

Submit a research question about LoRA.

Show the generated answer, source identifiers, research paper
titles, and page references.

### Demonstration 2: Claim Verification

Run the same question with --verify enabled.

Show the extracted claims, cited sources, verification statuses,
and overall verification result.

### Demonstration 3: Retrieval Transparency

Run a retrieval-only query.

Demonstrate how relevant passages are retrieved before answer
generation.

### Demonstration 4: Evaluation Results

Present the October-to-final performance comparison.

Highlight:

- Paper Hit@5: 95.0% to 97.5%.
- Page Hit@5: 77.5% to 92.5%.
- Evidence-page citation: 75.0% to 90.0%.
- Weighted answer quality: 78.75% to 87.50%.
- Incorrect answers: four to two.

Explain the AI-assisted grading methodology and its limitations.

### Demonstration 5: Browser Interface

Coordinate with the Task 6 owner to demonstrate the finalized
Gradio interface, source citations, and technical memo review.

## 14. Project Handoff

### Evaluation Artifacts

| File | Purpose |
|---|---|
| data/eval/rag_evaluation.json | October baseline results |
| data/eval/manual_scores.json | October answer grades |
| data/eval/evaluation_report.md | October baseline report |
| data/eval/final_rag_evaluation.json | Final 40-question evaluation |
| data/eval/final_manual_scores.json | AI-assisted final answer grades |
| data/eval/final_comparison.json | Baseline-to-final comparison |
| data/eval/final_evaluation_report.md | Final evaluation and handoff report |

### Implementation Files

| File | Purpose |
|---|---|
| src/rag.py | RAG generation and claim verification |
| scripts/ask.py | Python CLI and verification integration |
| scripts/evaluate_rag.py | Evaluation pipeline |
| scripts/compare_evaluations.py | Baseline comparison |
| tests/test_claim_verification.py | Claim-verification tests |
| tests/test_cli.py | CLI integration tests |
| README.md | Technical documentation |

The October evaluation artifacts are preserved separately
from the final evaluation artifacts.

Temporary review files, local editor settings, virtual
environments, credentials, and local database files should
not be included in the Task 5 commit.

The reported benchmark applies to the evaluated commit
identified at the beginning of this report. Subsequent
changes affecting retrieval or generation should be
evaluated separately before claiming equivalent performance.

## 15. Conclusion

The final evaluation demonstrates measurable improvements
over the October RAG baseline.

The system successfully processed all 40 benchmark questions,
achieved 97.5% expected-paper retrieval, 92.5% expected-page
retrieval, and 87.50% AI-assisted weighted answer quality.

Claim-level verification and Python CLI integration provide
additional transparency and support for reviewing generated
research answers.

The investigated failures primarily concern retrieval
granularity and query ambiguity rather than critical
execution failures.

The evaluation results, reproducibility instructions,
documented limitations, and demonstration plan provide
a foundation for project handoff and future development.
