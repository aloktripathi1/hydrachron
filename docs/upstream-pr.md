# Upstream proposal: end a relation at a stated time

**Repo:** hydra-db/selfgraph. **Prize track:** SelfGraph OSS contribution.

## Problem

SelfGraph ends a relation only when a newer one supersedes it under a schema `max_count`. Real documents state ends
directly ("played for the club until 1989", "served as minister from 2004 to 2007"), and stints overlap (a club and a
national team at once, two board seats), so no `max_count` rule can express them. Without an end, every stint stays
open forever, and `relations.list(valid_from=, valid_to=)` returns facts that stopped being true years ago.

## Proposal

```python
await graph.relations.end(id, at="1989-01-01", by="source-version-or-relation-id")
await graph.relations.end_many([(id, at, by), ...])
```

```python
# and on input, so one insert carries both bounds
{"from_entity": ..., "type": "MEMBER_OF_TEAM", "to_entity": ..., "event_time": "1985-01-01", "ended_at": "1989-01-01"}
```

- Writes the same retirement supersede writes (`_ops.retire_relations`): `is_current=False`,
  `invalidated_at=at`, `invalidated_by=by`, `invalidated_known_at=now`. `as_of`, `known_at`, ranges and history work
  unchanged.
- `at` must be after the relation's effective time; `at` in the future makes the end scheduled, like a scheduled
  fact.
- Certified relations refuse to end unless `force=True`, matching supersede's `certified_kept` rule.
- A later revision of the relation (reassertion) clears the end, as it does after supersede.
- MCP: `end_relation` tool; CLI: `selfgraph relations end ID --at --by`.
- LLM extraction: `RelationOut` gains a nullable `ended_at`, so built-in extraction can capture "until 1989" too.

## Evidence it matters

Tenure (this repo) ends stints with an adapter in `tenure/graph/ends.py` that calls the internal op. With ends,
SelfGraph's own range read answers TimeQA's interval questions; see the results table in the README.

## Scope of the PR (per selfgraph's AGENTS.md)

- Python: `resources/relations.py` (`end`, `end_many`), `models.RelationInput.ended_at`, `_ops` validation, CLI flag, MCP tool.
- TypeScript port with the same wire format, error codes and warning codes; conformance pair extended
  (`typescript/test/conformance/py_side.py` and `ts_side.ts`), since ending is deterministic.
- Tests in `tests/` driven with `asyncio.run`, on embedded Kuzu; docs in `docs/retrieval.md` (ranges) and
  `docs/errors.md` for any new code.
