# 0008. OpenSearch 3.x with Lucene vectors

## Context and Problem Statement

OpenSearch 3.0 removed the `index.knn.space_type` index setting, so creating our index failed, and deprecated the `nmslib` engine our vector field used.

## Considered Options

- `lucene` engine
- `faiss` engine
- keep the deprecated `nmslib` engine

## Decision Outcome

Run OpenSearch and Dashboards 3.10, and use the `lucene` engine with `cosinesimil` for the embedding field. Lucene supports cosine similarity natively, stores vectors unchanged (Faiss normalises them), and is sized well for this corpus. Existing indexes are rebuilt with `python -m src.services.opensearch.migrate`, which copies the stored vectors.

### Consequences

Measured on a copy of a 1377-chunk index (52 papers, `bge-m3`, 104 known-item queries: each paper's title and first abstract sentence; MRR@3):

| State | BM25 | Vector | Hybrid |
|---|---|---|---|
| 2.19, nmslib | 1.000 | 0.793 | 0.928 |
| 3.10.1, index not migrated | 1.000 | 0.793 | 0.891 |
| 3.10.1, migrated to lucene | 1.000 | 0.793 | 0.946 |

An upgraded but unmigrated index keeps working, with worse hybrid ranking, so migration is a required step. A data volume opened by 3.x cannot go back to 2.19. Known-item queries are a parity check, not a quality measure; that is #56.

The live tests in `tests/integration/opensearch/` start the image named in `compose.yml`, so a later image bump is tested in CI.
