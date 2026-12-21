# Phase 2 Data Contract Review

**Review basis:** local workspace at `6457796` plus preserved working-tree changes. This is a code and documentation review; no current workspace state was refreshed and no cloud write was performed.

## Existing design

The authoritative proposal is the Phase 2 section and hybrid identity addendum in `DATABRICKS_LAKEHOUSE_AI_PROJECT_ROADMAP.md`. It defines five Delta tables in `workspace.ai_agent`, a one-row-per-version Bronze/Silver grain, one row per chunk, one per chunk/model embedding, and a Gold current-version pointer per logical document.

Identity is deterministic: canonical namespaced relative path → `doc_id = SHA256(path)`; raw PDF bytes → `content_sha256`; `(doc_id, content_sha256)` → `version_id`; document/version/page/index/text → `chunk_id`; chunk/model revision → `embedding_id`. Same path and content is a local no-op; changed content adds a historical version. Renames create a new logical document; missing files do not imply deletion.

| Table / purpose | Columns and types | Key / relationship |
|---|---|---|
| `ai_docs_bronze` raw version inventory | `version_id STRING`, `doc_id STRING`, `source_name STRING`, `source_path STRING`, `content_sha256 STRING`, `category STRING`, `ingested_at TIMESTAMP` | MERGE `version_id`; retain versions |
| `ai_docs_silver` extracted version | `version_id STRING`, `doc_id STRING`, `source_name STRING`, `content_sha256 STRING`, `category STRING`, `page_count INT`, `extracted_text STRING`, `processed_at TIMESTAMP` | MERGE `version_id`; references Bronze `(doc_id,version_id)` |
| `ai_docs_chunks` versioned chunks | `chunk_id STRING`, `doc_id STRING`, `version_id STRING`, `chunk_index INT`, `page_number INT`, `chunk_text STRING`, `category STRING`, `source_name STRING` | MERGE `chunk_id`; references Silver `(doc_id,version_id)` |
| `ai_docs_embeddings` model-specific vectors | `embedding_id STRING`, `chunk_id STRING`, `model_version STRING`, `dimension INT`, `embedding ARRAY<FLOAT>` | MERGE `embedding_id`; references chunk; unique chunk/model |
| `ai_docs_gold` current document projection | `doc_id STRING`, `version_id STRING`, `content_sha256 STRING`, `source_name STRING`, `category STRING`, `chunk_count BIGINT`, `quality_pass BOOLEAN`, `refreshed_at TIMESTAMP` | MERGE `doc_id`; points to current version |

Delta does not enforce keys or foreign keys. The proposal therefore requires source uniqueness, exact schemas, version completeness, and reference checks. Gold is merged last; detail history remains retained and Gold publication indicates currentness. Arrays are normalized 384-dimensional vectors. `category` is nullable; required source identity/text/count/time/vector values are validated before the write path.

## Implementation evidence and comparison

- `src/ingestion/identity.py`, `src/processing/chunking.py`, `src/retrieval/catalog.py`: canonical path identity, content/version/chunk IDs, local current/history, unchanged and changed file handling.
- `src/embedding/local.py`, `src/retrieval/faiss_store.py`: immutable resolved model revision, model-keyed embedding identity/cache, dimension and index manifests.
- `scripts/export_databricks.py`: versioned JSONL export and per-version chunk count.
- `src/databricks/validation.py`: five exact column maps and merge keys; identity recomputation, canonical path/hash checks, duplicate chunk/embedding checks, per-version completeness, exact schema/type and source-key validation.
- `notebooks/lakehouse_setup.py`: constructs all five source frames, validates their schemas and source merge-key uniqueness, verifies vector dimension/finiteness/normalization, writes detail tables before Gold, and checks detail batch counts and references before Gold publication.
- `tests/test_databricks.py`, `tests/test_notebook.py`, `tests/test_ingestion_processing.py`, `tests/test_embedding.py`, `tests/test_retrieval.py`: contract, identity, completeness and lifecycle coverage. The verified full suite is 118 passed; no test rerun was needed for this documentation-only review.

| Contract area | Finding |
|---|---|
| Names, column types, merge keys | Match between roadmap, `TABLE_COLUMNS`/`MERGE_KEYS`, and notebook frames. Delta physical columns are nullable; source validation supplies requiredness. |
| Document/content/version identity | Implemented and recomputed by validator/notebook for versioned inputs. Canonical namespace stability remains an operational requirement across environments. |
| Chunk/embedding identity | Deterministic formulas match addendum; embedding model revision makes model upgrades distinct. |
| Relationships/history/currentness | Local SQLite explicitly flags current version; Delta proposal retains historical detail and uses Gold `(doc_id,version_id)` as current pointer. |
| Idempotency/incremental processing | Local same-content skip and deterministic MERGE keys support reruns; changed bytes produce a new version. Cloud behavior is designed, not executed. |
| Data quality | Source schema, identity, completeness, duplicate source keys, vector validity and detail references are guarded. |
| SQL/DDL | No separate SQL deployment file was found; DDL and MERGE are generated in the notebook from `TABLE_COLUMNS` and `MERGE_KEYS`. |

## Issues and risks

1. **Read-only target-side uniqueness evidence is incomplete.** Source duplicates are checked before any write, and Gold target duplicates are checked inside the write-enabled branch. The inspection-only path does not establish target uniqueness for every table. Since Delta has no enforced keys, an existing duplicate key can make MERGE ambiguous or invalidate the contract. Phase 3 preflight must check target duplicates for all five keys before any create/merge.
2. **Gold source aggregation uses `first()`.** It is safe only because input validation requires each `doc_id` to have one current version and repeated document fields to agree. Preserve those guards and test/document the dependency; do not treat `first()` as a selection rule for multiple versions.
3. **Exact target schema and incompatible pre-existing table handling are mandatory.** Existing legacy/other schemas must stop deployment; no auto-alter or replacement is proposed.
4. **Cross-table writes are not one transaction.** Gold-last publication and rerun-safe keys limit exposure, but partial detail rows can remain after failure. Recovery is retry plus inspection; actual cloud semantics are unverified.
5. **Model evolution retains old embeddings.** Retrieval must join to Gold-current chunks and filter to configured `model_version`, as designed; deployment must confirm this downstream query path if cloud retrieval is added.
6. **Physical non-null constraints are absent.** Source guards are the control. Target-side null/key/relationship checks remain necessary during preflight and read-back.
7. **No deployment or current table inventory evidence exists.** Historical missing-table results are not current state.

## Recommended corrections

- Add a read-only Phase 3 preflight that checks target key nulls and duplicate key groups on all existing tables, exact target schemas, and current Gold references. Stop before any write on unexpected findings. Capture counts and schemas.
- Keep Gold `first()` only under the existing one-current-version-per-doc and repeated-field consistency guards; add an explicit code comment/test if that dependency is not already asserted.
- Keep the source and target naming/merge contract centralized; require a separately reviewed migration for legacy schemas.
- Before cloud approval, document the exact namespace, catalog/schema, input artifact, target inventory, expected row counts, permissions, cost, and recovery procedure. Do not infer that historical `workspace.ai_agent` still exists or is suitable.

No code correction was made: the identified uniqueness gap concerns target-side preflight and cannot be safely validated against current cloud state without inspection; no cloud action was authorized. Existing local source checks are consistent with the approved proposal.

## Phase 2 acceptance criteria

- All five table grains, columns/types, nullable fields, keys, and relationships are reviewed and match local source frames and validator maps.
- Identity formulas and canonical namespace policy are fixed and validated across ingest/export/validation.
- Source uniqueness, complete version batches, references, vector properties, nullability, and exact schemas are checked.
- Current pointer, historical retention, changed/unchanged/reverted content, and rename/deletion policy are explicit.
- Proposed DDL/MERGE and failure recovery are documented; target preflight includes all-table duplicate/null/schema checks.
- No cloud mutation occurs during Phase 2. Phase 3 remains separately gated by explicit approval.

## Phase 3 dependencies

Phase 2 design review; explicit deployment approval; current read-only workspace and target preflight; verified catalog/schema and permissions; agreed input JSONL and stable namespace; all-table target uniqueness/schema checks; expected counts and recovery plan. Required operations are creation of only missing tables and MERGE into the five exact targets, followed by read-back. None has been approved or executed in this review.
