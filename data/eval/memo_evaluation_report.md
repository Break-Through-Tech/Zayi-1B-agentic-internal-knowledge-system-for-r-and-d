# Memo evaluation

*2026-12-04. Complements `final_evaluation_report.md`, which covers question
answering and leaves memo quality open.*

One triage memo per paper (`memo_topics.json`), drafted with the app's
settings: Gemini 3.5 Flash, FlashRank over 40 candidates, 5 excerpts. The
drafts are in `memos/`, the verdicts and reasons in `memo_reviews.json`.

```bash
python scripts/evaluate_memos.py --resume   # drafts missing memos, 1 API call each
python scripts/evaluate_memos.py --report   # summary, no API calls
```

| Metric | Result |
|---|---:|
| Passed all three automatic checks | 10/10 |
| Citation precision (distinct cited sources that match a retrieved excerpt) | 47/47 |
| Approved as is | 4/10 |
| Approved after small edits | 4/10 |
| Needs real changes | 2/10 |
| **First-pass approval rate (as is + small edits)** | **8/10** |

The verdicts are an AI-assisted first pass: each claim was compared with the
excerpts it cites. **They still need a human reviewer.**

## The two memos that failed

- **FlashAttention (9): wrong numbers, valid citations.** The memo gives the
  2K-context row of a table as the 4K result (3.0 days, perplexity 17.6). The
  paper says 3.6 days and 17.5; the excerpt ends one row too early. It also
  reports baselines at "7% (random chance)", where "7" is a cross mark garbled
  by PDF extraction.
- **Ragas (7): misses the point.** It never explains the metrics Ragas
  computes. The page that defines them wasn't retrieved, and two of the five
  excerpts were reference lists.

## What this shows

- The automatic checks test structure and labels, not meaning. Both failed
  memos passed all of them, so the human review step is necessary.
- Both failures start in retrieval. Adding the neighbouring chunk would
  have supplied the missing table row, and filtering reference lists would
  have freed two excerpts for the Ragas memo.
- Ten memos is a small sample, each drafted once.
