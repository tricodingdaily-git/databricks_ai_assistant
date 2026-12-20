# Next Execution Plan

## Current phase

Phase 2 — Data contract and deployment design (read-only preparation). Local implementation is broadly aligned; the design gate still needs review and complete target-side preflight criteria.

## Completed milestones

- Phase 0 baseline and Phase 1 historical inspection/reporting, per `docs/MASTER_PROJECT_STATUS.md`.
- Local identity, versioning, table contract, source validation and guarded notebook implementation are present.
- Existing workspace test baseline: 118 passed; pip dependency check clean. Do not repeat absent code changes.
- Contract comparison documented in `docs/PHASE2_DATA_CONTRACT_REVIEW.md`.

## Exact next tasks

1. Review and accept/correct the Phase 2 contract review and its acceptance criteria.
2. Add or specify read-only target preflight checks for duplicate/null keys and exact schemas across every existing target table, plus Gold/version references. This is a code/documentation task; it must not write.
3. Inspect `docs/end_to_end_validation.md`, notebook tests, and contract tests for a way to test those preflight checks without a Databricks write. Add focused local tests if implementation is changed.
4. Close Phase 2 only when design evidence and checks are complete; retain the separate Phase 3 approval gate.
5. Prepare Phase 3 preflight package with exact current workspace, target existence/schema/key quality, permissions, input JSONL identity/counts, planned create/MERGE operations, read-back checks, recovery and possible costs. Do not execute writes without explicit approval.
6. After Phase 2, continue local Phase 4 multi-document synthetic corpus and incremental/idempotency evidence; do not conflate this work with cloud deployment.

## Dependencies and blockers

- Current Databricks host, catalog/schema, table state, permissions and cloud costs are unknown/not refreshed in this session.
- Phase 3 requires explicit user approval for exact operations; none exists.
- Historical table-missing and workspace inspection evidence is not current.
- GitHub remote state is not refreshed; no commit or push is authorized.

## Acceptance criteria

- Five table grains, types, merge keys, identity formulas and relationships agree across roadmap, validator and notebook.
- Local input guards reject inconsistent versions, duplicate keys, incomplete batches, invalid vectors and broken references.
- Read-only target preflight can establish all existing target schemas and target key uniqueness/null quality before any write; unexpected state stops deployment.
- Gold current pointer and history retention semantics are explicit; partial failure/retry behavior is documented.
- Local focused tests pass for any preflight implementation changes.
- No cloud mutation occurs before separate explicit Phase 3 approval.

## Required user approval

Only Phase 3 cloud writes (create missing tables and MERGE into the explicitly enumerated five targets), or any push/publication, require approval. First complete the reviewable Phase 2 design and preflight plan; then provide the exact operation details for approval.
