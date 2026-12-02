"""Baseline RAG pipeline: retrieve paper excerpts, answer with an LLM (Task 13).

Linear on purpose — question -> retriever -> numbered context -> grounded
prompt -> LLM -> answer + sources. The context blocks and the returned
`sources` list are numbered by the SAME function order, so a citation
like [S2] in the answer always points at sources[1]. Labels are `S`-prefixed
because the excerpts themselves are full of the papers' own bracketed
reference numbers ("BART [32]") — plain [n] labels would collide with them.

The chain accepts any LangChain `BaseRetriever` whose Documents carry the
metadata `src.retriever.PaperRetriever` produces (paper_id, paper_title,
page_start, page_end, chunk_id), and any chat model — Gemini by default,
OpenRouter as a fallback provider (see `get_llm`).
"""

import os
import re
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

# Repo-root .env, resolved from this file so it works from any working dir.
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

PROVIDERS = ("gemini", "openrouter")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Returned without calling the LLM when retrieval finds nothing — there is
# nothing to ground an answer in, so the model is never asked to guess.
NO_CONTEXT_ANSWER = (
    "No relevant excerpts were found in the paper collection for this "
    "question, so it can't be answered from the papers."
)

SYSTEM_PROMPT = """\
You are a research assistant for Zayi's R&D team. Answer the question using \
ONLY the numbered paper excerpts provided.

Rules:
- Cite the excerpts that support each claim inline with their source \
labels, e.g. [S1] or [S2][S3].
- Only cite the [S<number>] labels of the excerpts provided. Bracketed \
numbers inside the excerpt text (like [12]) are the papers' own references \
— never cite those.
- If the excerpts do not contain the answer, say so plainly. Do not fill \
gaps with outside knowledge.
- Be concise and precise."""

HUMAN_PROMPT = """\
Excerpts:

{context}

Question: {question}"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
)

CLAIM_VERIFICATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a strict research claim verifier.

Evaluate whether the supplied research passage supports the claim.

Use ONLY the passage as evidence. Do not rely on outside knowledge.

Return exactly one of these labels:
supported
contradicted
insufficient_evidence

Definitions:
- supported: The passage directly supports the claim.
- contradicted: The passage directly conflicts with the claim.
- insufficient_evidence: The passage does not establish whether the claim is true.

If uncertain, return insufficient_evidence.

Do not include explanations, Markdown, or additional text.""",
        ),
        (
            "human",
            "Research passage:\n{passage}\n\nClaim:\n{claim}",
        ),
    ]
)


def _sampling(temperature):
    # omitted entirely when None, so the client keeps its own default
    return {} if temperature is None else {"temperature": temperature}


# Values this module last copied from .env into os.environ, so a later
# _load_env() can tell "set by us from .env" (refresh) from "set by the
# shell" (leave alone).
_from_env_file = {}


def _load_env():
    """Apply the repo-root .env on every call, so editing it takes effect
    without restarting a notebook kernel. Variables set outside .env (e.g.
    exported in the shell) always win."""
    values = {k: v for k, v in dotenv_values(_ENV_PATH).items() if v is not None}
    for key, previous in list(_from_env_file.items()):
        if key not in values and os.environ.get(key) == previous:
            del os.environ[key]  # removed from .env since we loaded it
            del _from_env_file[key]
    for key, value in values.items():
        if key not in os.environ or os.environ[key] == _from_env_file.get(key):
            os.environ[key] = value
            _from_env_file[key] = value


class MissingConfigError(RuntimeError):
    """An API key or model setting the chosen provider needs is not set."""


def get_llm(provider=None, model=None, temperature=None):
    """Chat model for the configured provider.

    Keys and defaults come from the environment, with a repo-root `.env`
    loaded first (already-set variables win). Provider packages are imported
    lazily. Rate limits and transient server errors are retried with backoff
    by `build_rag_chain` (see `invoke_with_retry`).

    `temperature=None` keeps the provider's default — Google recommends
    leaving Gemini 3 models at theirs, and langchain-google-genai only does
    so when no temperature is passed."""
    _load_env()
    provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").lower()

    if provider == "gemini":
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise MissingConfigError(
                "No Gemini API key found. Get one from Google AI Studio "
                "(https://aistudio.google.com/apikey) and add the line "
                "GOOGLE_API_KEY=... to a .env file at the repo root."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
            **_sampling(temperature),
        )

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise MissingConfigError(
                "No OpenRouter API key found. Add OPENROUTER_API_KEY=... to a "
                ".env file at the repo root."
            )
        # No default model: OpenRouter's free-model slugs change often.
        model = model or os.getenv("OPENROUTER_MODEL")
        if not model:
            raise MissingConfigError(
                "No OpenRouter model set. Pass a model name or add "
                "OPENROUTER_MODEL=<model slug from openrouter.ai/models> to .env."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key,
            model=model,
            **_sampling(temperature),
        )

    raise ValueError(
        f"unknown LLM provider {provider!r}; choose one of {', '.join(PROVIDERS)}"
    )


def source_label(n):
    """Citation label for the n-th excerpt: `S1`, `S2`, ..."""
    return f"S{n}"


def page_label(meta):
    """`p. 4` for a single page, `pp. 4–5` for a range."""
    start, end = meta["page_start"], meta["page_end"]
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def format_context(docs):
    """Numbered excerpt blocks for the prompt, e.g.
    `[S1] <title> (arXiv:<id>), p. 4` then the chunk text."""
    return "\n\n".join(
        f"[{source_label(n)}] {doc.metadata['paper_title']} (arXiv:{doc.metadata['paper_id']}), "
        f"{page_label(doc.metadata)}\n{doc.page_content}"
        for n, doc in enumerate(docs, start=1)
    )


def sources_from(docs):
    """Source list numbered exactly like `format_context` (n = bracket number)."""
    return [
        {
            "n": n,
            "paper_title": doc.metadata["paper_title"],
            "paper_id": doc.metadata["paper_id"],
            "page_start": doc.metadata["page_start"],
            "page_end": doc.metadata["page_end"],
            "chunk_id": doc.metadata.get("chunk_id", doc.id),
        }
        for n, doc in enumerate(docs, start=1)
    ]


def _check_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return question.strip()


RETRYABLE_STATUS = (429, 500, 502, 503, 504)


def _http_status(error):
    """HTTP status of an API error, looking through wrapper exceptions.

    langchain-google-genai re-raises Gemini's 429 as GoogleRateLimitError,
    which carries no status itself — the original google.genai error (with
    `.code`) is its `__cause__`. OpenAI-style clients use `.status_code`."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        for attr in ("status_code", "code"):
            status = getattr(error, attr, None)
            if isinstance(status, int):
                return status
        error = error.__cause__ or error.__context__
    return None


def is_daily_quota_error(error):
    """True for a 429 caused by an exhausted per-day quota (e.g. Gemini's
    free tier, quota id `GenerateRequestsPerDayPerProjectPerModel-FreeTier`).
    Unlike a per-minute rate limit it won't clear within the retry window."""
    if _http_status(error) != 429:
        return False
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if "PerDay" in str(error):
            return True
        error = error.__cause__ or error.__context__
    return False


def is_retryable_error(error):
    """Retry rate limits and transient server errors; never retry permanent
    errors such as a bad key (401/403), an unknown model (404) or a used-up
    daily quota."""
    return _http_status(error) in RETRYABLE_STATUS and not is_daily_quota_error(error)


@retry(
    retry=retry_if_exception(is_retryable_error),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
def invoke_with_retry(generate, inputs, config):
    """Invoke Gemini with exponential backoff for temporary failures."""
    return generate.invoke(inputs, config=config)


# A bracket group of source labels: [S2], [S1, S3], [S1; S2], [S1-S3].
# Must start with S<n>, so the papers' own references like [12] never match.
CITATION_GROUP = re.compile(r"\[\s*S\d+(?:\s*[,;\-–]\s*S?\d+)*\s*\]")


_CITATION_RANGE = re.compile(r"(\d+)\s*[\-–]\s*S?(\d+)")


def cited_numbers(group):
    """Source numbers in one bracket group; a range [S1-S3] means 1, 2, 3."""
    numbers = {int(n) for n in re.findall(r"\d+", group)}
    for start, end in _CITATION_RANGE.findall(group):
        if int(end) - int(start) <= 50:  # ignore absurd spans like [S1-S99999]
            numbers.update(range(int(start), int(end) + 1))
    return numbers


def citation_warning(citations):
    """One-line warning for a `validate_citations` result, or "" if it's fine.

    `valid` is False both for labels that weren't retrieved and for a
    substantive answer with no citations at all; say which."""
    invalid = citations["invalid_sources"]
    if invalid:
        labels = ", ".join(f"[{source_label(n)}]" for n in invalid)
        which = "is not one of" if len(invalid) == 1 else "are not among"
        return f"the answer cites {labels}, which {which} the retrieved sources"
    if not citations["valid"]:
        return "the answer cites none of the retrieved sources, so its claims can't be traced"
    return ""

def passage_contains_evidence(docs, source_number, required_terms):
    """Check whether a cited passage contains all specified evidence terms.

    This is a lexical evidence check, not semantic entailment verification.
    """
    if not isinstance(source_number, int) or isinstance(source_number, bool):
        return False

    if source_number < 1 or source_number > len(docs):
        return False

    if not required_terms:
        return False

    passage = docs[source_number - 1].page_content.casefold()

    return all(
        isinstance(term, str)
        and bool(term.strip())
        and term.casefold() in passage
        for term in required_terms
    )


def validate_citations(answer, sources):
    """Check citation labels and require citations for substantive answers."""
    cited_numbers_ = set().union(
        *map(cited_numbers, CITATION_GROUP.findall(answer))
    )

    valid_numbers = {source["n"] for source in sources}
    invalid_numbers = sorted(cited_numbers_ - valid_numbers)

    # Recognize only a small set of explicit abstention responses.
    # Avoid treating any answer containing "not enough information"
    # as an abstention if it also makes factual claims.
    normalized_answer = answer.strip().rstrip(".").lower()

    abstention_responses = {
        "i don't have enough information to answer this question",
        "i cannot answer this question from the provided excerpts",
        "the provided excerpts do not contain enough information to answer this question",
        NO_CONTEXT_ANSWER.strip().rstrip(".").lower(),
    }

    is_abstention = normalized_answer in abstention_responses

    missing_citations = (
        bool(sources)
        and not cited_numbers_
        and not is_abstention
    )

    return {
        "valid": not invalid_numbers and not missing_citations,
        "cited_sources": sorted(cited_numbers_),
        "invalid_sources": invalid_numbers,
    }


def _generator(llm):
    """Prompt -> LLM -> text. The one definition both entry points use."""
    return RAG_PROMPT | llm | StrOutputParser()

def extract_claims(answer):
    """Extract sentence-level claims and their cited source numbers.

    Uncited sentences are retained so they can be flagged during
    verification rather than silently ignored.
    """
    claims = []

    for sentence in re.split(r"(?<=[.!?])\s+(?!\d)", answer.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue

        groups = CITATION_GROUP.findall(sentence)
        source_numbers = sorted(
            set().union(*(cited_numbers(group) for group in groups))
        )

        claim_text = CITATION_GROUP.sub("", sentence).strip()

        if not claim_text:
            continue

        claims.append({
            "claim": claim_text,
            "source_numbers": source_numbers,
        })

    return claims

def verify_claim(claim, passage, llm, config=None):
    """Classify whether a research passage supports a generated claim.

    Returns one of: supported, contradicted, insufficient_evidence.
    Unexpected model responses and verification errors are treated as
    insufficient evidence rather than as successful verification.
    """
    verifier = CLAIM_VERIFICATION_PROMPT | llm | StrOutputParser()

    try:
        response = invoke_with_retry(
            verifier,
            {"claim": claim, "passage": passage},
            config,
        )
    except Exception:
        return "insufficient_evidence"

    label = response.strip().lower()

    if label in {
        "supported",
        "contradicted",
        "insufficient_evidence",
    }:
        return label

    return "insufficient_evidence"


def verify_answer_claims(answer, docs, llm, config=None):
    """Evaluate generated claims against their cited research passages.

    Returns a verification result for each extracted claim.
    An answer passes only when every claim is supported.
    """
    results = []

    for item in extract_claims(answer):
        claim = item["claim"]
        source_numbers = item["source_numbers"]

        if not source_numbers:
            status = "missing_citation"
        elif any(n < 1 or n > len(docs) for n in source_numbers):
            status = "invalid_citation"
        else:
            # A claim may cite multiple passages that jointly support it.
            passage = "\n\n".join(
                docs[n - 1].page_content
                for n in source_numbers
            )
            status = verify_claim(claim, passage, llm, config)

        results.append({
            "claim": claim,
            "source_numbers": source_numbers,
            "status": status,
        })

    return {
        "valid": bool(results) and all(
            item["status"] == "supported"
            for item in results
        ),
        "claims": results,
    }

def _generate_answer(
    generate,
    question,
    docs,
    config=None,
    verify=False,
    llm=None,
):
    """Generate a RAG answer with optional claim-level verification."""

    # Step 1: Generate an answer using retrieved documents.
    if not docs:
        answer, sources = NO_CONTEXT_ANSWER, []
    else:
        answer = invoke_with_retry(
            generate,
            {
                "question": question,
                "context": format_context(docs),
            },
            config,
        )
        sources = sources_from(docs)

    # Step 2: Build the standard RAG response.
    result = {
        "question": question,
        "answer": answer,
        "sources": sources,
        "citations": validate_citations(answer, sources),
    }

    # Step 3: Optionally verify claims against cited passages.
    if verify:
        if not docs:
            # No retrieved documents means no claims to verify.
            result["verification"] = {
                "valid": True,
                "claims": [],
            }

        elif llm is None:
            raise ValueError(
                "An LLM is required when claim verification is enabled."
            )

        else:
            result["verification"] = verify_answer_claims(
                answer,
                docs,
                llm,
                config,
            )

    # Step 4: Return the answer and verification results.
    return result


def build_rag_chain(retriever, llm, verify=False):
    """Build a RAG chain with optional claim-level verification."""
    generate = _generator(llm)

    def _answer(inputs, config):
        return _generate_answer(
            generate,
            inputs["question"],
            inputs["docs"],
            config,
            verify=verify,
            llm=llm if verify else None,
        )

    chain = (
        RunnableLambda(_check_question)
        | {"question": RunnablePassthrough(), "docs": retriever}
        | RunnableLambda(_answer)
    )

    return chain.with_config(run_name="rag_chain")


def answer_from_docs(
    question,
    docs,
    llm,
    config=None,
    verify=False,
):
    """Generate an answer from documents with optional claim verification."""

    question = _check_question(question)
    docs = list(docs)

    generate = _generator(llm) if docs else None

    return _generate_answer(
        generate,
        question,
        docs,
        config,
        verify=verify,
        llm=llm if verify else None,
    )


def answer_question(
    question,
    retriever=None,
    llm=None,
    verify=False,
):
    """Answer a question using RAG with optional claim verification."""

    if llm is None:
        llm = get_llm()

    if retriever is None:
        from src.retriever import get_retriever
        retriever = get_retriever()

    return build_rag_chain(
        retriever,
        llm,
        verify=verify,
    ).invoke(question)
