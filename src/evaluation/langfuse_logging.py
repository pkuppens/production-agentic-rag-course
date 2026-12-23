"""Log an eval run to Langfuse as a dataset run."""

import hashlib
import logging

from src.evaluation.scoring import METRICS

logger = logging.getLogger(__name__)

DATASET_NAME = "golden-qa"


def log_dataset_run(
    client, run_name: str, results: list[dict], scores: list[dict[str, float]], metadata: dict | None = None
) -> None:
    """Upsert the golden items as a Langfuse dataset and attach one run item (with scores) per result.

    :param client: Langfuse v3 client (``LangfuseTracer.client``)
    :param run_name: Name of this run, e.g. ``golden-qa-eval-<timestamp>``
    :param results: Runner results (question, expected, actual, contexts)
    :param scores: Per-result metric scores, aligned with ``results``
    :param metadata: Run metadata, e.g. the answer and judge model names
    """
    client.create_dataset(name=DATASET_NAME)
    ids = []
    for r in results:
        item_id = hashlib.sha256(r["question"].encode("utf-8")).hexdigest()[:32]
        ids.append((item_id, r))
        client.create_dataset_item(
            dataset_name=DATASET_NAME, id=item_id, input={"question": r["question"]}, expected_output=r["expected"]
        )

    items = {item.id: item for item in client.get_dataset(DATASET_NAME).items}
    for (item_id, r), s in zip(ids, scores, strict=True):
        with items[item_id].run(run_name=run_name, run_metadata=metadata) as span:
            span.update(
                input={"question": r["question"]}, output={"answer": r["actual"], "outcome": r.get("outcome", "answered")}
            )
            for metric in METRICS:
                if metric in s:
                    client.create_score(trace_id=span.trace_id, name=metric, value=s[metric])
    client.flush()
    logger.info("Logged Langfuse dataset run %s (%d items)", run_name, len(ids))
