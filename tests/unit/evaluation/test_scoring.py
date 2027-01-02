from unittest.mock import MagicMock, patch

import pytest
from src.evaluation.langfuse_logging import DATASET_NAME, log_dataset_run
from src.evaluation.runner import print_score_table
from src.evaluation.scoring import METRICS, aggregate, make_ollama_judge, parse_score, score_item, score_results

RESULT = {"question": "What is RAG?", "expected": "Retrieval-augmented generation.", "actual": "RAG.", "contexts": ["c1"]}


@pytest.mark.parametrize("reply,expected", [("8", 0.8), ("Score: 10/10", 1.0), ("15", 1.0), ("no idea", 0.0), ("7.5", 0.75)])
def test_parse_score(reply, expected):
    assert parse_score(reply) == expected


@pytest.mark.asyncio
async def test_score_item_calls_judge_once_per_metric():
    prompts = []

    async def judge(prompt):
        prompts.append(prompt)
        return "5"

    scores = await score_item(RESULT, judge)

    assert scores == {m: 0.5 for m in METRICS}
    assert len(prompts) == 4
    assert "c1" in prompts[0]


@pytest.mark.asyncio
async def test_score_item_without_contexts_still_scores():
    async def judge(prompt):
        assert "(no context retrieved)" in prompt or "CONTEXT" not in prompt
        return "0"

    assert (await score_item({**RESULT, "contexts": []}, judge))["faithfulness"] == 0.0


@pytest.mark.asyncio
async def test_score_results_and_aggregate():
    async def judge(prompt):
        return "10"

    scores = await score_results([RESULT, RESULT], judge)

    assert aggregate(scores) == {m: 1.0 for m in METRICS}
    assert aggregate([]) == {m: 0.0 for m in METRICS}


def test_print_score_table_marks_pass_and_fail(capsys):
    print_score_table([{**{m: 1.0 for m in METRICS}, "faithfulness": 0.1}], ["answered"])

    out = capsys.readouterr().out
    assert "PASS" in out and "FAIL" in out


def test_log_dataset_run_call_shape():
    client = MagicMock()
    item = MagicMock()
    span = item.run.return_value.__enter__.return_value
    span.trace_id = "trace-1"
    client.get_dataset.return_value.items = []
    client.create_dataset_item.side_effect = lambda **kw: setattr(item, "id", kw["id"])
    client.get_dataset.side_effect = lambda name: MagicMock(items=[item])
    scores = [{m: 0.5 for m in METRICS}]

    log_dataset_run(client, "run-1", [RESULT], scores)

    client.create_dataset.assert_called_once_with(name=DATASET_NAME)
    assert client.create_dataset_item.call_args.kwargs["dataset_name"] == DATASET_NAME
    assert client.create_dataset_item.call_args.kwargs["expected_output"] == RESULT["expected"]
    item.run.assert_called_once_with(run_name="run-1", run_metadata=None)
    assert span.update.call_args.kwargs["output"] == {"answer": RESULT["actual"], "outcome": "answered"}
    assert [c.kwargs for c in client.create_score.call_args_list] == [
        {"trace_id": "trace-1", "name": m, "value": 0.5} for m in METRICS
    ]
    client.flush.assert_called_once()


def test_log_dataset_run_records_a_refusal():
    client = MagicMock()
    item = MagicMock()
    span = item.run.return_value.__enter__.return_value
    client.get_dataset.side_effect = lambda name: MagicMock(items=[item])
    client.create_dataset_item.side_effect = lambda **kw: setattr(item, "id", kw["id"])

    log_dataset_run(client, "run-1", [{**RESULT, "outcome": "refused_grading"}], [{}])

    assert span.update.call_args.kwargs["output"]["outcome"] == "refused_grading"


def test_log_dataset_run_passes_models_as_run_metadata():
    client = MagicMock()
    item = MagicMock()
    client.get_dataset.side_effect = lambda name: MagicMock(items=[item])
    client.create_dataset_item.side_effect = lambda **kw: setattr(item, "id", kw["id"])
    models = {"answer_model": "llama3.2:1b", "judge_model": "gpt-oss:20b"}

    log_dataset_run(client, "run-1", [RESULT], [{m: 0.5 for m in METRICS}], metadata=models)

    item.run.assert_called_once_with(run_name="run-1", run_metadata=models)


def test_make_ollama_judge_uses_eval_judge_model_not_answer_model():
    settings = MagicMock(eval_judge_model="gpt-oss:20b", ollama_model="llama3.2:1b")
    with (
        patch("src.config.get_settings", return_value=settings),
        patch("src.services.ollama.factory.make_ollama_client") as make_client,
    ):
        make_ollama_judge()
        make_client.return_value.get_langchain_chat_model.assert_called_once_with("gpt-oss:20b")
        make_client.return_value.get_langchain_chat_model.reset_mock()
        make_ollama_judge("other:7b")
        make_client.return_value.get_langchain_chat_model.assert_called_once_with("other:7b")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["refused_guardrail", "refused_grading"])
async def test_refusal_is_left_out_of_faithfulness_mean(outcome):
    async def judge(prompt):
        return "10"

    scores = await score_results([RESULT, {**RESULT, "outcome": outcome}], judge)

    assert "faithfulness" not in scores[1]
    assert set(scores[1]) == set(METRICS) - {"faithfulness"}
    assert aggregate([{**scores[0], "faithfulness": 0.8}, scores[1]])["faithfulness"] == 0.8


def test_print_score_table_shows_refusal_rate_per_type(capsys):
    scores = [{m: 1.0 for m in METRICS}] * 4
    print_score_table(scores, ["answered", "refused_guardrail", "refused_grading", "refused_grading"])

    assert "Refusal rate: 3/4 (75%) - guardrail: 1, grading: 2" in capsys.readouterr().out


def test_print_score_table_shows_na_when_every_item_was_refused(capsys):
    scores = [{m: 1.0 for m in METRICS if m != "faithfulness"}]
    print_score_table(scores, ["refused_guardrail"])

    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("faithfulness"))
    assert "n/a" in line and "FAIL" not in line


def test_log_dataset_run_skips_missing_scores():
    client = MagicMock()
    item = MagicMock()
    client.get_dataset.side_effect = lambda name: MagicMock(items=[item])
    client.create_dataset_item.side_effect = lambda **kw: setattr(item, "id", kw["id"])
    scores = [{m: 0.5 for m in METRICS if m != "faithfulness"}]

    log_dataset_run(client, "run-1", [{**RESULT, "outcome": "refused_grading"}], scores)

    assert [c.kwargs["name"] for c in client.create_score.call_args_list] == [m for m in METRICS if m != "faithfulness"]
