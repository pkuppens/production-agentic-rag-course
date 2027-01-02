"""LLM-as-judge scoring for golden QA eval results.

A lightweight stand-in for RAGAS (see docs/adr/0007-llm-judge-eval-harness.md): four metrics
named after the RAGAS ones, each scored 0.0-1.0 by one judge-LLM call per item.
"""

import re
from collections.abc import Awaitable, Callable

Judge = Callable[[str], Awaitable[str]]

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

# Outcomes (see ``AgenticRAGService.ask``) where the pipeline declined to answer, so there is no claim to check.
REFUSALS = ("refused_guardrail", "refused_grading")

# Informational thresholds on the aggregate (mean) score; not a hard gate.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "faithfulness": 0.5,
    "answer_relevancy": 0.5,
    "context_precision": 0.5,
    "context_recall": 0.5,
}

_PROMPTS = {
    "faithfulness": "Is every claim in the ANSWER supported by the CONTEXT?\nCONTEXT:\n{contexts}\nANSWER:\n{actual}",
    "answer_relevancy": "How well does the ANSWER address the QUESTION?\nQUESTION:\n{question}\nANSWER:\n{actual}",
    "context_precision": "How relevant is the CONTEXT for answering the QUESTION?\nQUESTION:\n{question}\nCONTEXT:\n{contexts}",
    "context_recall": "Does the CONTEXT contain the information in the REFERENCE answer?\nREFERENCE:\n{expected}\nCONTEXT:\n{contexts}",
}
_SUFFIX = "\nReply with only a number from 0 (not at all) to 10 (fully)."


def parse_score(reply: str) -> float:
    """Turn a judge reply into a 0.0-1.0 score; 0.0 if no number is found."""
    match = re.search(r"\d+(?:\.\d+)?", reply)
    if not match:
        return 0.0
    return min(max(float(match.group()) / 10.0, 0.0), 1.0)


async def score_item(result: dict, judge: Judge) -> dict[str, float]:
    """Score one result dict (question, expected, actual, contexts) on all four metrics.

    A refusal gets no faithfulness score, so it stays out of that mean.
    """
    fields = {
        "question": result["question"],
        "expected": result["expected"],
        "actual": result["actual"],
        "contexts": "\n---\n".join(result.get("contexts") or []) or "(no context retrieved)",
    }
    refused = result.get("outcome") in REFUSALS
    names = [m for m in METRICS if not (refused and m == "faithfulness")]
    return {name: parse_score(await judge(_PROMPTS[name].format(**fields) + _SUFFIX)) for name in names}


async def score_results(results: list[dict], judge: Judge) -> list[dict[str, float]]:
    """Score every result; returns one metric dict per result, in order."""
    return [await score_item(r, judge) for r in results]


def aggregate(scores: list[dict[str, float]]) -> dict[str, float]:
    """Mean score per metric over the results that have it (0.0 if none do)."""
    values = {m: [s[m] for s in scores if m in s] for m in METRICS}
    return {m: (sum(v) / len(v) if v else 0.0) for m, v in values.items()}


def make_ollama_judge(model: str | None = None) -> Judge:
    """Build a judge backed by a local Ollama model (default: the ``EVAL_JUDGE_MODEL`` setting)."""
    from src.config import get_settings
    from src.services.ollama.factory import make_ollama_client

    chat = make_ollama_client().get_langchain_chat_model(model or get_settings().eval_judge_model)

    async def judge(prompt: str) -> str:
        reply = await chat.ainvoke(prompt)
        return str(reply.content)

    return judge
