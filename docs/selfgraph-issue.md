Title: Feature: end a relation at a stated time (relations.end / ended_at)

## What happens

A relation can only end today when a newer relation supersedes it under a schema `max_count`. Real documents state ends directly ("played for the club until 1989", "served as minister from 2004 to 2007"), and stints often overlap (a club and a national team at once, two board seats). No `max_count` rule can express either case.

So every such relation stays open forever. `relations.list(valid_from=, valid_to=)` and `as_of` reads return facts that stopped being true years ago, and range questions ("who chaired X between 1998 and 2002") come back with extra rows.

There is no public API to end a relation at a given time. The only path is the internal `_ops.retire_relations`, which is what I call today through `graph._write`.

## What I want

```python
await graph.relations.end(id, at="1989-01-01", by="source-version-or-relation-id")
await graph.relations.end_many([(id, at, by), ...])
```

and on input, so one insert carries both bounds:

```python
{"from_entity": ..., "type": "MEMBER_OF_TEAM", "to_entity": ..., "event_time": "1985-01-01", "ended_at": "1989-01-01"}
```

Behaviour:
- Writes the same retirement that supersede writes: `is_current=False`, `invalidated_at=at`, `invalidated_by=by`, `invalidated_known_at=now`. `as_of`, `known_at`, ranges and history work unchanged.
- `at` must be after the relation's effective time. An `at` in the future makes the end scheduled.
- Certified relations refuse to end unless `force=True`, matching supersede's `certified_kept` rule.
- A later revision of the relation clears the end, as it does after supersede.
- New error codes get a code and a hint on API, CLI and MCP, in both SDKs.
- MCP tool `end_relation`, CLI `selfgraph relations end ID --at --by`.
- Built-in LLM extraction: `RelationOut` gains a nullable `ended_at`.

## How to reproduce

1. Insert two relations for one subject: `MEMBER_OF_TEAM` from 1985 and a second one from 1991, with no `max_count` on the type.
2. The text says the first ended in 1989.
3. `relations.list(from_entity=..., valid_from="1990-01-01", valid_to="1991-01-01")` still returns the first relation.

## Why it matters

I am building Tenure (github.com/aloktripathi1/tenure) for the Prove It hackathon: temporal QA on the TimeQA hard test split (3,078 questions) on SelfGraph and HydraDB. Ending stints with the internal op makes SelfGraph's own range read answer the interval questions, so this is the one missing public primitive.

## Plan

I would like to send the PR once approved. Scope per AGENTS.md:
- Python: `resources/relations.py` (`end`, `end_many`), `RelationInput.ended_at`, `_ops` validation, CLI flag, MCP tool.
- TypeScript port with the same wire format and error codes, and the conformance pair extended (`py_side.py` and `ts_side.ts`).
- Tests with `asyncio.run` on embedded Kuzu; docs in `docs/retrieval.md` and `docs/errors.md`.
- If this is over 1,000 changed lines I will split it into stacked PRs (Python core first, then TS port).

Happy to adjust the API shape first. The open question I would like input on is whether `ended_at` on input should be accepted for relations that supersede-style retirement already covers.
