# LLM-as-judge eval harness with Langfuse dataset runs

Eval runs score each golden-set answer on faithfulness, answer relevancy, context precision and context recall, using a lightweight custom LLM-as-judge (`src/evaluation/scoring.py`) instead of the RAGAS library. The judge is the local Ollama model, one call per metric per item, replying with a 0-10 number that is scaled to 0.0-1.0. We skipped RAGAS to avoid its large dependency tree and its tight coupling to OpenAI-style judges; the metric names are kept so a later switch stays easy. A 1B judge model is noisy, so treat scores as trends, not absolute truth.

Each `make eval` run is logged to Langfuse as a dataset run (`src/evaluation/langfuse_logging.py`): the golden items are upserted into the `golden-qa` dataset and every metric is attached as a score to the run item's trace. This reuses the existing Langfuse client, so eval history sits next to the production traces.

Retrieved context is the text of the latest retrieval tool message in the agentic graph (`contexts` in the `ask()` result). If none are retrieved, the judge sees "(no context retrieved)".

Thresholds (`DEFAULT_THRESHOLDS`, 0.5 on the mean per metric) are informational: the aggregate table prints PASS/FAIL but `make eval` never exits non-zero. Revisit once a stable baseline exists.
