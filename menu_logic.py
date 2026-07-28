"""
menu_logic.py

Pure, framework- and DB-agnostic menu disambiguation logic, extracted from
backend_services.py during the move from local SQLite to the shared
MongoDB-backed vozai app API. This file has NO network/DB access of its own
-- every function here operates on a `rows: list[dict]` menu snapshot
already fetched once per call by voz_api_client.get_menu() and cached on
CallState (see order_logic.py's `_ensure_menu_cached`). Moving the data
source from a SQLite query to an HTTP fetch changed nothing about this
algorithm, which is exactly why it was safe to extract byte-for-byte rather
than rewrite: it was already pure list processing over rows shaped like
{"name", "category", "price", "description", "variant_group", "size"}.

This is voice-UX-critical, exact-word-set-before-substring matching (e.g.
"coke" must resolve to exactly the "Coke" group, not also match "Diet Coke")
-- do not "simplify" the algorithm, only its data source has changed.
"""
from __future__ import annotations


def filter_by_category(rows: list[dict], category: str | None = None) -> list[dict]:
    """Same semantics as the old SQLite `get_menu(category)` filter, now
    applied in-memory to an already-fetched menu snapshot."""
    if not category:
        return list(rows)
    target = category.strip().lower()
    return [row for row in rows if (row.get("category") or "").lower() == target]


def get_menu_item(rows: list[dict], name: str) -> dict | None:
    """
    Case-insensitive menu lookup with a forgiving fallback: an exact match
    wins; otherwise the first item whose name contains the query (or vice
    versa) is returned, so "pepperoni pizza" still matches "Large Pepperoni
    Pizza" without the caller needing to say it verbatim.
    """
    target = name.strip().lower()
    if not target:
        return None
    for row in rows:
        if row["name"].lower() == target:
            return row
    for row in rows:
        row_name = row["name"].lower()
        if target in row_name or row_name in target:
            return row
    return None


def search_menu(rows: list[dict], query: str, limit: int = 5) -> list[dict]:
    """
    Lightweight local retrieval over the menu: scores every item by token
    overlap against name/variant_group (weighted highest), then category/
    description, and returns the top matches -- one row per flavor
    (variant_group) so a vague query like "pizza" doesn't return the same
    flavor 3 times over (once per size).

    Deliberately a local lexical scorer rather than an embedding model:
    embeddings would add a network/model round trip to every menu question,
    which is the exact latency this whole pipeline exists to avoid.
    """
    tokens = [t for t in query.strip().lower().split() if t]
    if not tokens:
        return []
    scored = []
    for row in rows:
        weighted_fields = (
            (row["name"].lower(), 3),
            ((row.get("variant_group") or "").lower(), 3),
            ((row.get("category") or "").lower(), 1),
            ((row.get("description") or "").lower(), 1),
        )
        score = sum(weight for text, weight in weighted_fields for t in tokens if t in text)
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda pair: -pair[0])

    deduped: list[dict] = []
    seen_groups: set[str] = set()
    for _score, item in scored:
        key = item.get("variant_group") or item["name"]
        if key in seen_groups:
            continue
        seen_groups.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def _summarize_variant_groups(rows: list[dict]) -> list[dict]:
    """Collapse a list of menu rows into one summary entry per flavor/variant
    group (category, available sizes, price range) -- used when a query is
    too vague to pick a single flavor (e.g. bare "pizza")."""
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        key = row.get("variant_group") or row["name"]
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    summary = []
    for key in order:
        items = groups[key]
        prices = [i["price"] for i in items]
        summary.append(
            {
                "variant_group": key,
                "category": items[0]["category"],
                "sizes": sorted({i["size"] for i in items if i.get("size")}),
                "price_range": [min(prices), max(prices)],
            }
        )
    return summary


def resolve_menu_item(rows: list[dict], query: str, size: str = "") -> dict:
    """
    Resolve a caller's spoken item request to exactly one menu row -- or, if
    the request is ambiguous, report *why* instead of guessing:

      {"status": "found", "item": {...}}
      {"status": "ambiguous", "reason": "needs_size", "variant_group": "Pepperoni Pizza",
       "options": [<row>, ...]}                          -- e.g. "pepperoni pizza" alone
      {"status": "ambiguous", "reason": "needs_flavor",
       "options": [<variant-group summary>, ...]}         -- e.g. bare "pizza"
      {"status": "not_found", "suggestions": [<row>, ...]}
    """
    target = query.strip().lower()
    if not target:
        return {"status": "not_found", "suggestions": []}

    # 1. Exact full-name match covers the caller (or agent) already saying
    #    both flavor and size, e.g. "large pepperoni pizza", "sprite - 20oz
    #    bottle", or a single-size item like "bottled water".
    for row in rows:
        if row["name"].lower() == target:
            return {"status": "found", "item": row}

    size_hint = size.strip().lower()

    def _narrow_by_size(candidates: list[dict]) -> list[dict]:
        """Filter candidates down using an explicit `size` arg, or -- failing
        that -- any size-describing word the caller already said inside
        item_name itself (e.g. "sprite bottle" narrows out the can and the
        2-liter down to just the bottle). Returns whatever subset matched
        (which may still be >1, i.e. still ambiguous but with fewer, more
        relevant options) -- empty if nothing matched at all."""
        if size_hint:
            return [c for c in candidates if size_hint in c["size"].lower()]
        target_words = set(target.replace("-", " ").split())
        return [
            c for c in candidates
            if c.get("size") and set(c["size"].lower().replace("-", " ").split()) & target_words
        ]

    # 2. Match by variant_group (flavor). An exact word-set match (e.g.
    #    "coke" == {"coke"}) takes priority over loose substring matching --
    #    without this, a plain substring check would make "coke" match BOTH
    #    "Coke" and "Diet Coke" (since "coke" is a substring of "diet coke"),
    #    forcing an unwanted flavor question every time someone orders a
    #    plain Coke. Only fall back to forgiving substring matching (for
    #    partial flavor names, e.g. "pepperoni" -> "Pepperoni Pizza") when no
    #    variant_group's words match the query exactly.
    target_words = set(target.split())
    distinct_variant_groups = {row.get("variant_group") for row in rows if row.get("variant_group")}
    exact_group = next(
        (g for g in distinct_variant_groups if set(g.lower().split()) == target_words),
        None,
    )
    if exact_group is not None:
        group_matches = [row for row in rows if row.get("variant_group") == exact_group]
    else:
        group_matches = [
            row for row in rows
            if row.get("variant_group")
            and (row["variant_group"].lower() in target or target in row["variant_group"].lower())
        ]
    if group_matches:
        distinct_groups = {r["variant_group"] for r in group_matches}
        if len(distinct_groups) == 1:
            if len(group_matches) == 1:
                return {"status": "found", "item": group_matches[0]}
            narrowed = _narrow_by_size(group_matches)
            if len(narrowed) == 1:
                return {"status": "found", "item": narrowed[0]}
            return {
                "status": "ambiguous",
                "reason": "needs_size",
                "variant_group": group_matches[0]["variant_group"],
                "options": narrowed or group_matches,
            }
        # Matched several different flavors (e.g. bare "pizza") -- too vague,
        # ask which flavor instead of picking one.
        return {
            "status": "ambiguous",
            "reason": "needs_flavor",
            "options": _summarize_variant_groups(group_matches),
        }

    # 3. Fallback: forgiving substring match against the plain item name --
    #    covers single-size items (Garlic Bread, Bottled Water) and anything
    #    whose variant_group didn't happen to match above.
    name_matches = [
        row for row in rows
        if target in row["name"].lower() or row["name"].lower() in target
    ]
    if len(name_matches) == 1:
        return {"status": "found", "item": name_matches[0]}
    if len(name_matches) > 1:
        distinct_groups = {m.get("variant_group") or m["name"] for m in name_matches}
        if len(distinct_groups) == 1:
            narrowed = _narrow_by_size(name_matches)
            if len(narrowed) == 1:
                return {"status": "found", "item": narrowed[0]}
            return {
                "status": "ambiguous",
                "reason": "needs_size",
                "variant_group": next(iter(distinct_groups)),
                "options": narrowed or name_matches,
            }
        return {
            "status": "ambiguous",
            "reason": "needs_flavor",
            "options": _summarize_variant_groups(name_matches),
        }

    # 4. Nothing matched at all -- suggest close alternatives.
    return {"status": "not_found", "suggestions": search_menu(rows, query)}


def group_menu_for_voice(items: list[dict]) -> list[dict]:
    """
    Reshape a flat list of menu rows into one entry per flavor/item with its
    size options nested underneath, e.g.:

        {"name": "Pepperoni Pizza", "category": "Pizza", "description": "...",
         "options": [{"size": "Small", "full_name": "Small Pepperoni Pizza", "price": 10.99}, ...]}

    Used for tool responses the agent reads back to the caller so a "what
    pizzas do you have" question surfaces flavors with their size/price
    choices instead of many near-duplicate size rows.
    """
    groups: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for item in items:
        key = (item["category"], item.get("variant_group") or item["name"])
        if key not in groups:
            groups[key] = {
                "name": item.get("variant_group") or item["name"],
                "category": item["category"],
                "description": item.get("description", ""),
                "options": [],
            }
            order.append(key)
        groups[key]["options"].append(
            {"size": item.get("size", ""), "full_name": item["name"], "price": item["price"]}
        )
    return [groups[key] for key in order]
