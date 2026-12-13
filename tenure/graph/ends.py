"""End a relation at a stated time, so SelfGraph's own range reads (``valid_from``/``valid_to``) see when it stopped.

SelfGraph ends a relation only when a newer one supersedes it under a schema limit. A biography states ends
directly ("played for the club until 1989"), and stints can overlap (a club and a national team at once), so a
``max_count`` rule cannot express them. This adapter writes the same retirement SelfGraph's supersede path writes
(``_ops.retire_relations``), with the stated end as its effective time and the source version that stated it as
its cause. It is the shape of the public ``relations.end(id, at=, by=)`` proposed upstream in docs/upstream-pr.md;
when that lands, this module becomes a one-line call.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from selfgraph import _ops


def _as_dt(at: str | datetime) -> datetime:
    if isinstance(at, datetime):
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(at).replace(tzinfo=timezone.utc)


async def end_relations(graph: Any, ends: list[tuple[str, str | datetime, str]]) -> int:
    """Retire each relation id at its end time, naming what ended it. Returns how many were retired."""
    if not ends:
        return 0
    known = datetime.now(timezone.utc)
    done = 0

    async def op(tx: Any, ns: str, batch: list[tuple[str, datetime, str]]) -> list:
        rows = []
        for rid, at, by in batch:
            edge = await _ops._newest_edge(tx, ns, rid, _ops._is_relation_type)
            if edge is None or not edge["props"].get("is_current", False):
                continue
            rows.append((edge, by, at))
        return await _ops.retire_relations(tx, ns, rows, known) if rows else []

    for i in range(0, len(ends), 200):
        batch = [(rid, _as_dt(at), by) for rid, at, by in ends[i : i + 200]]
        done += len(await graph._write(op, batch))
    return done
