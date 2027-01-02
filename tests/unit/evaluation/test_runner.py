from unittest.mock import AsyncMock, Mock, patch

import pytest
from src.evaluation.dataset import GoldenQAItem
from src.evaluation.runner import main, print_results, run_eval_pass


class TestRunEvalPass:
    """Tests for run_eval_pass."""

    @pytest.mark.asyncio
    async def test_runs_each_item_through_the_injected_service(self):
        items = [
            GoldenQAItem(question="What is RAG?", expected_answer="Retrieval-augmented generation."),
            GoldenQAItem(question="What is a transformer?", expected_answer="An attention-based architecture."),
        ]
        agentic_rag = Mock()
        agentic_rag.ask = AsyncMock(
            side_effect=[
                {"answer": "RAG is retrieval-augmented generation."},
                {"answer": "A transformer is a neural network architecture."},
            ]
        )

        results = await run_eval_pass(items, agentic_rag=agentic_rag)

        assert results == [
            {
                "question": "What is RAG?",
                "expected": "Retrieval-augmented generation.",
                "actual": "RAG is retrieval-augmented generation.",
                "contexts": [],
                "outcome": "answered",
            },
            {
                "question": "What is a transformer?",
                "expected": "An attention-based architecture.",
                "actual": "A transformer is a neural network architecture.",
                "contexts": [],
                "outcome": "answered",
            },
        ]
        assert agentic_rag.ask.call_args_list[0].kwargs == {"query": "What is RAG?"}
        assert agentic_rag.ask.call_args_list[1].kwargs == {"query": "What is a transformer?"}

    @pytest.mark.asyncio
    async def test_empty_items_returns_empty_results(self):
        agentic_rag = Mock()
        agentic_rag.ask = AsyncMock()

        results = await run_eval_pass([], agentic_rag=agentic_rag)

        assert results == []
        agentic_rag.ask.assert_not_called()


class TestPrintResults:
    """Tests for print_results."""

    def test_prints_question_expected_and_actual(self, capsys):
        results = [
            {
                "question": "What is RAG?",
                "expected": "Retrieval-augmented generation.",
                "actual": "RAG combines retrieval and generation.",
            }
        ]

        print_results(results)

        captured = capsys.readouterr()
        assert "What is RAG?" in captured.out
        assert "Retrieval-augmented generation." in captured.out
        assert "RAG combines retrieval and generation." in captured.out

    def test_empty_results_prints_nothing(self, capsys):
        print_results([])

        captured = capsys.readouterr()
        assert captured.out == ""


class TestRefusalsReachTheScoreTable:
    """A refusal reported by the pipeline must end up in the printed refusal rate."""

    @pytest.mark.asyncio
    async def test_outcome_flows_from_the_pipeline_to_the_table(self, capsys):
        agentic_rag = Mock()
        agentic_rag.ask = AsyncMock(return_value={"answer": "No.", "outcome": "refused_grading"})

        async def judge(prompt):
            return "10"

        with (
            patch("src.evaluation.runner._build_agentic_rag_service", return_value=agentic_rag),
            patch("src.evaluation.runner.load_golden_set", return_value=[GoldenQAItem(question="q", expected_answer="a")]),
            patch("src.evaluation.runner.make_ollama_judge", return_value=judge),
            patch("src.evaluation.runner.make_langfuse_tracer", return_value=Mock(client=None)),
        ):
            await main()

        assert "Refusal rate: 1/1 (100%) - guardrail: 0, grading: 1" in capsys.readouterr().out
