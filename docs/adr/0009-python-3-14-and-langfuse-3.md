# Python 3.14, and Langfuse SDK 3 for now

## Context and Problem Statement

The project was capped at `<3.13` with no recorded reason. Python 3.15 is the latest release. The version policy is: the latest or latest-but-one minor, with at least one year before end of life.

## Considered Options

- Python 3.14
- Python 3.15
- For tracing on 3.14: migrate to Langfuse SDK 5, or stay on 3.x and upgrade Gradio to 6

## Decision Outcome

Chosen option: "Python 3.14 with `langfuse>=3.15,<4`, Gradio 6 and `pydantic>=2.13`".

3.14 is latest-but-one (end of life 2030-10), which gives libraries, CUDA builds included, time to catch up. On 2027-01-02 the locked torch, numpy, pandas, scipy and pydantic-core had no 3.15 wheels; newer releases of each did.

Langfuse 3.x reads `pydantic.v1`, which works on 3.14 only from `pydantic` 2.13. Gradio 5 held `pydantic` at 2.12.3, so one of the two needed a major upgrade. Gradio 6 was a one-line change in `src/gradio_app.py`. SDK 4 and 5 renamed the tracing API that this code uses.

### Consequences

- Good, because the runtime moves without rewriting tracing.
- Bad, because there are two caps to revisit: Python by 2027-09-30 ([#81](https://github.com/pkuppens/production-agentic-rag-course/issues/81)) and Langfuse by 2027-04-02 ([#82](https://github.com/pkuppens/production-agentic-rag-course/issues/82)).
- Bad, because the Airflow image stays on 3.12 ([#76](https://github.com/pkuppens/production-agentic-rag-course/issues/76)) and no CI job tests 3.12 any more.

To revalidate: remove the cap, lock, and run what CI runs. `tests/unit/services/langfuse/test_sdk_contract.py` fails if the tracing API does not match the installed SDK.
