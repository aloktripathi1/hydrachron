"""Connected parties: everyone with a stint at an organization during a window, across every document in the graph."""

from __future__ import annotations

from typing import Any

from ..timeparse import Window
from .extractor import month_iso


async def cotenure_rows(graph: Any, organization: str, window: Window | None, limit: int = 500) -> list[dict[str, Any]]:
    """Stints whose object is ``organization`` (any alias) and that overlap ``window``, newest first per person."""
    rows: dict[tuple, dict[str, Any]] = {}
    names: dict[str, str] = {}
    for m in await graph.entities.find(organization, limit=5):
        ent = m.entity if hasattr(m, "entity") else m
        kwargs: dict[str, Any] = {"to_entity": ent.id, "limit": limit}
        if window and window.interval.start is not None:
            kwargs["valid_from"] = month_iso(window.interval.start)
        if window and window.interval.end is not None:
            kwargs["valid_to"] = month_iso(window.interval.end)
        if "valid_from" not in kwargs and "valid_to" not in kwargs:
            kwargs["include_invalidated"] = True  # no window: every stint, ended ones too
        newest: dict[str, Any] = {}
        for r in getattr(await graph.relations.list(**kwargs), "items", []):
            if r.id not in newest or r.revision > newest[r.id].revision:
                newest[r.id] = r
        for r in newest.values():
            if r.from_entity not in names:
                found = await graph.entities.get(r.from_entity)
                names[r.from_entity] = getattr(found, "name", None) or r.from_entity
            key = (r.from_entity, r.type, r.properties.get("start"))
            rows[key] = {
                "person": names[r.from_entity],
                "person_id": r.from_entity,
                "relation": r.type,
                "organization": r.properties.get("object_name") or ent.name,
                "start": r.properties.get("start"),
                "end": r.properties.get("end"),
                "relation_id": r.id,
            }
    return sorted(rows.values(), key=lambda x: (x["person"], x["start"] or 0))
