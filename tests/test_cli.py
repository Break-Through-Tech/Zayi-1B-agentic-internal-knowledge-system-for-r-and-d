
"""Automated tests for the Python RAG command-line interface."""

import sys
from unittest.mock import Mock

import pytest

from scripts import ask
from src import retriever as retriever_module


@pytest.fixture
def mock_pipeline(monkeypatch):
    """Mock the LLM, retriever, and RAG chain."""

    llm = Mock()
    retriever = Mock()
    chain = Mock()

    result = {
        "answer": "LoRA freezes pretrained weights [S1].",
        "sources": [
            {
                "n": 1,
                "paper_title": "LoRA: Low-Rank Adaptation",
                "paper_id": "2106.09685",
                "page_start": 1,
                "page_end": 1,
                "chunk_id": "chunk-1",
            }
        ],
        "citations": {},
    }

    chain.invoke.return_value = result

    get_llm = Mock(return_value=llm)
    get_retriever = Mock(return_value=retriever)
    build_chain = Mock(return_value=chain)

    monkeypatch.setattr(ask, "get_llm", get_llm)
    monkeypatch.setattr(
        retriever_module, "get_retriever", get_retriever
    )
    monkeypatch.setattr(ask, "build_rag_chain", build_chain)
    monkeypatch.setattr(
        ask, "citation_warning", lambda citations: None
    )

    return {
        "llm": llm,
        "retriever": retriever,
        "chain": chain,
        "result": result,
        "get_llm": get_llm,
        "get_retriever": get_retriever,
        "build_chain": build_chain,
    }


def run_cli(monkeypatch, *args):
    """Run the CLI with simulated command-line arguments."""
    monkeypatch.setattr(
        sys, "argv", ["ask.py", *args]
    )
    ask.main()


def test_help_includes_verify(monkeypatch, capsys):
    """The help menu advertises claim verification."""
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "--help")

    assert exc.value.code == 0
    assert "--verify" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args, expected_error",
    [
        (
            ["What is LoRA?", "--verify", "--retrieve-only"],
            "--verify needs the LLM",
        ),
        (
            ["What is LoRA?", "--verify", "--memo"],
            "--verify currently supports question-answering mode only",
        ),
        (
            ["What is LoRA?", "--memo", "--retrieve-only"],
            "--memo needs the LLM",
        ),
        (
            ["   "],
            "question must not be empty",
        ),
        (
            ["What is LoRA?", "--k", "0"],
            "--k must be at least 1",
        ),
        (
            ["What is LoRA?", "--no-rerank", "--rerank-pool", "20"],
            "--rerank-pool has no effect with --no-rerank",
        ),
        (
            ["What is LoRA?", "--k", "5", "--rerank-pool", "2"],
            "--rerank-pool must be at least --k",
        ),
    ],
)
def test_invalid_arguments(
    monkeypatch, capsys, mock_pipeline, args, expected_error
):
    """Invalid arguments fail before initializing models."""
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, *args)

    assert exc.value.code == 2
    assert expected_error in capsys.readouterr().err

    mock_pipeline["get_llm"].assert_not_called()
    mock_pipeline["get_retriever"].assert_not_called()


def test_default_question_answering(
    monkeypatch, capsys, mock_pipeline
):
    """Existing question answering works without verification."""
    run_cli(monkeypatch, "What is LoRA?")

    mock_pipeline["build_chain"].assert_called_once_with(
        mock_pipeline["retriever"],
        mock_pipeline["llm"],
        verify=False,
    )

    mock_pipeline["chain"].invoke.assert_called_once_with(
        "What is LoRA?"
    )

    output = capsys.readouterr().out

    assert "LoRA freezes pretrained weights" in output
    assert "Sources:" in output
    assert "[S1]" in output
    assert "Claim Verification:" not in output


def test_verify_enables_claim_verification(
    monkeypatch, capsys, mock_pipeline
):
    """The verification flag reaches the RAG pipeline."""
    mock_pipeline["result"]["verification"] = {
        "valid": True,
        "claims": [
            {
                "claim": "LoRA freezes pretrained weights.",
                "source_numbers": [1],
                "status": "supported",
            }
        ],
    }

    run_cli(monkeypatch, "What is LoRA?", "--verify")

    mock_pipeline["build_chain"].assert_called_once_with(
        mock_pipeline["retriever"],
        mock_pipeline["llm"],
        verify=True,
    )

    output = capsys.readouterr().out

    assert "Claim Verification:" in output
    assert "Supported claims: 1/1" in output
    assert "Overall verification: PASSED" in output
    assert "Status: SUPPORTED" in output
    assert "Sources: [S1]" in output


@pytest.mark.parametrize(
    "status",
    [
        "contradicted",
        "insufficient_evidence",
        "missing_citation",
        "invalid_citation",
    ],
)
def test_unsupported_claim_warning(
    monkeypatch, capsys, mock_pipeline, status
):
    """Unsupported claims are displayed and produce a warning."""
    mock_pipeline["result"]["verification"] = {
        "valid": False,
        "claims": [
            {
                "claim": "An unsupported research claim.",
                "source_numbers": [1],
                "status": status,
            }
        ],
    }

    run_cli(monkeypatch, "What is LoRA?", "--verify")

    captured = capsys.readouterr()

    assert "Supported claims: 0/1" in captured.out
    assert "Overall verification: NEEDS REVIEW" in captured.out
    assert status.replace("_", " ").upper() in captured.out
    assert "could not be verified" in captured.err


def test_empty_verification_results(
    monkeypatch, capsys, mock_pipeline
):
    """An empty claim list is handled gracefully."""
    mock_pipeline["result"]["verification"] = {
        "valid": True,
        "claims": [],
    }

    run_cli(monkeypatch, "What is LoRA?", "--verify")

    output = capsys.readouterr().out

    assert "Claim Verification:" in output
    assert "No claims to verify." in output


def test_retrieve_only_skips_llm(
    monkeypatch, capsys, mock_pipeline
):
    """Retrieval-only mode does not initialize the LLM."""
    mock_pipeline["retriever"].invoke.return_value = []

    run_cli(monkeypatch, "What is LoRA?", "--retrieve-only")

    mock_pipeline["get_llm"].assert_not_called()
    mock_pipeline["build_chain"].assert_not_called()

    assert "No excerpts retrieved." in capsys.readouterr().out


def test_retriever_initialization_failure(
    monkeypatch, mock_pipeline
):
    """Retriever initialization errors produce a clear message."""
    mock_pipeline["get_retriever"].side_effect = RuntimeError(
        "Retriever unavailable"
    )

    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "What is LoRA?")

    assert "could not initialize retriever" in str(exc.value)
    assert "Retriever unavailable" in str(exc.value)


def test_generation_failure(monkeypatch, mock_pipeline):
    """Generation failures produce a clear CLI error."""
    mock_pipeline["chain"].invoke.side_effect = RuntimeError(
        "API unavailable"
    )

    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "What is LoRA?", "--verify")

    assert "could not answer" in str(exc.value)
    assert "API unavailable" in str(exc.value)


def test_provider_and_retrieval_options(
    monkeypatch, mock_pipeline
):
    """Existing provider and retrieval options remain functional."""
    run_cli(
        monkeypatch,
        "What is LoRA?",
        "--provider", "openrouter",
        "--model", "example/model",
        "--k", "8",
        "--rerank-pool", "50",
        "--verify",
    )

    mock_pipeline["get_llm"].assert_called_once_with(
        "openrouter", "example/model"
    )

    mock_pipeline["get_retriever"].assert_called_once_with(
        k=8,
        rerank=True,
        rerank_pool=50,
    )
