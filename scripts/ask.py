
"""Ask a question of the 10 papers from the command line.

Prints the grounded answer followed by the numbered sources its bracket
citations refer to.

--retrieve-only skips the LLM (no API key needed) and displays retrieved excerpts.
--memo drafts a structured triage memo on the topic instead of an answer.
--verify checks answer claims against their cited source passages.

Run from the repo root:
    python scripts/ask.py "What does LoRA freeze during fine-tuning?"
    python scripts/ask.py "..." --k 8 --no-rerank --provider openrouter --model <slug>
    python scripts/ask.py "..." --retrieve-only
    python scripts/ask.py "FlashAttention for long-context training" --memo > memo.md
    python scripts/ask.py "How does LoRA reduce trainable parameters?" --verify
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

from src.rag import (
    PROVIDERS,
    MissingConfigError,
    build_rag_chain,
    citation_warning,
    get_llm,
    page_label,
    source_label,
    sources_from,
)

PREVIEW_CHARS = 240


def _print_sources(sources):
    """Display numbered source references."""
    for s in sources:
        print(
            f"[{source_label(s['n'])}] "
            f"{s['paper_title']} (arXiv:{s['paper_id']}), "
            f"{page_label(s)}"
        )


def _print_verification(verification):
    """Display claim-level verification results."""
    print("\nClaim Verification:")

    claims = verification["claims"]

    if not claims:
        print("No claims to verify.")
        return

    supported = sum(
        claim["status"] == "supported" for claim in claims
    )

    print(f"Supported claims: {supported}/{len(claims)}")

    overall = "PASSED" if verification["valid"] else "NEEDS REVIEW"
    print(f"Overall verification: {overall}")

    for index, claim in enumerate(claims, start=1):
        status = claim["status"].replace("_", " ").upper()

        citations = ", ".join(
            f"[{source_label(n)}]"
            for n in claim["source_numbers"]
        )

        print(f"\n  Claim {index}: {claim['claim']}")
        print(f"  Sources: {citations or 'None'}")
        print(f"  Status: {status}")

    if not verification["valid"]:
        print(
            "\nwarning: One or more claims could not be verified "
            "against their cited passages.",
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0]
    )

    parser.add_argument("question")

    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="excerpts to retrieve",
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="skip cross-encoder reranking",
    )

    parser.add_argument(
        "--rerank-pool",
        type=int,
        help="candidates to rerank (default 40; larger = slower)",
    )

    parser.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="default: LLM_PROVIDER or gemini",
    )

    parser.add_argument(
        "--model",
        help="model name (default from .env / provider default)",
    )

    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="show retrieved excerpts; no LLM call",
    )

    parser.add_argument(
        "--memo",
        action="store_true",
        help="draft a triage memo on the topic instead of an answer",
    )

    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "verify answer claims against cited passages "
            "(additional LLM calls)"
        ),
    )

    args = parser.parse_args()

    # Validate command-line arguments.
    if not args.question.strip():
        parser.error("question must not be empty")

    if args.k < 1:
        parser.error("--k must be at least 1")

    if args.rerank_pool is not None and args.no_rerank:
        parser.error("--rerank-pool has no effect with --no-rerank")

    if args.rerank_pool is not None and args.rerank_pool < args.k:
        parser.error("--rerank-pool must be at least --k")

    if args.memo and args.retrieve_only:
        parser.error("--memo needs the LLM; drop --retrieve-only")

    if args.verify and args.retrieve_only:
        parser.error("--verify needs the LLM; drop --retrieve-only")

    if args.verify and args.memo:
        parser.error("--verify currently supports question-answering mode only")

    # Initialize the LLM before loading the retriever so missing
    # credentials or invalid provider settings fail quickly.
    llm = None

    if not args.retrieve_only:
        try:
            llm = get_llm(args.provider, args.model)
        except (MissingConfigError, ValueError) as err:
            sys.exit(f"error: {err}")

    from src.retriever import get_retriever

    # Initialize the document retriever.
    try:
        retriever = get_retriever(
            k=args.k,
            rerank=not args.no_rerank,
            rerank_pool=args.rerank_pool,
        )
    except Exception as err:
        sys.exit(
            f"error: could not initialize retriever "
            f"({type(err).__name__}): {err}"
        )

    # Retrieval-only mode.
    if args.retrieve_only:
        try:
            docs = retriever.invoke(args.question)
        except Exception as err:
            sys.exit(
                f"error: retrieval failed "
                f"({type(err).__name__}): {err}"
            )

        if not docs:
            print("No excerpts retrieved.")

        for source, doc in zip(sources_from(docs), docs):
            scores = ", ".join(
                f"{key}={doc.metadata[key]}"
                for key in ("similarity", "rerank_score")
                if key in doc.metadata
            )

            _print_sources([source])

            print(f"    {scores}  chunk={source['chunk_id']}")

            preview = " ".join(doc.page_content.split())

            if len(preview) > PREVIEW_CHARS:
                preview = preview[:PREVIEW_CHARS] + "..."

            print(f"    {preview}\n")

        return

    # Research memo generation mode.
    if args.memo:
        from src.memo import draft_memo, memo_document

        try:
            result = draft_memo(
                args.question,
                retriever.invoke(args.question),
                llm,
            )
        except Exception as err:
            sys.exit(
                f"error: could not draft the memo "
                f"({type(err).__name__}): {err}"
            )

        print(memo_document(result), end="")

        for check in result["checks"]:
            if not check["ok"]:
                print(
                    f"warning: check failed: "
                    f"{check['name']} ({check['detail']})",
                    file=sys.stderr,
                )

        return

    # Standard RAG question-answering mode with optional
    # claim-level verification.
    try:
        result = build_rag_chain(
            retriever,
            llm,
            verify=args.verify,
        ).invoke(args.question)

    except Exception as err:
        sys.exit(
            f"error: could not answer "
            f"({type(err).__name__}): {err}"
        )

    # Display the generated answer.
    print(result["answer"].strip())

    # Display citation validation warnings.
    if warning := citation_warning(result["citations"]):
        print(f"\nwarning: {warning}")

    # Display retrieved source references.
    if result["sources"]:
        print("\nSources:")
        _print_sources(result["sources"])

    # Display optional claim verification results.
    if args.verify and "verification" in result:
        _print_verification(result["verification"])


if __name__ == "__main__":
    main()
