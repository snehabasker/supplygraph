"""Link DOORS Next requirements to the watchlist companies they name.

A requirement such as "Battery cells shall be sourced only from a supplier qualified to
IATF 16949, currently Samsung SDI" ties an engineering decision to a company. With that link
in the graph, a sanctions match or disruption on the company can be traced to the
requirements (and, through `tracked_by`, the lifecycle work items) that depend on it.

Matching is the news matcher's (news.py), applied to free text: the requirement's title and
text are normalized like entity names (legal forms stripped), and every run of tokens that
equals a watchlist company's normalized name is a hit. Exact, no fuzzy scoring; only watchlist
companies; a name shared by several companies resolves to the group parent or is skipped.
"""

from __future__ import annotations

from collections.abc import Mapping

import duckdb

from supplygraph.er.normalize import normalize
from supplygraph.news import _parents, disambiguate, watchlist_names


def find_names(text: str, names: Mapping[str, str | None], max_tokens: int) -> dict[str, str]:
    """{lei: matched normalized name} for every name occurring as whole tokens in `text`.
    Longest match wins at each position, so "samsung sdi" is not also read as "samsung"."""
    tokens = normalize(text).split()
    hits: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        for n in range(min(max_tokens, len(tokens) - i), 0, -1):
            candidate = " ".join(tokens[i:i + n])
            if candidate in names:
                lei = names[candidate]
                if lei is not None:
                    hits.setdefault(lei, candidate)
                i += n
                break
        else:
            i += 1
    return hits


def match_requirements(
    con: duckdb.DuckDBPyConnection, requirements: list[dict], aliases: Mapping[str, str]
) -> tuple[list[list[str]], dict[str, int]]:
    """Returns ([lei, requirement_uri, matched_name] rows, stats)."""
    names = watchlist_names(con, aliases)
    parents = _parents(con)
    resolved = {norm: disambiguate(leis, parents) for norm, leis in names.items()}
    max_tokens = max((len(n.split()) for n in resolved), default=0)
    rows = []
    for r in requirements:
        text = " ".join(x for x in (r.get("title"), r.get("text")) if x)
        for lei, name in sorted(find_names(text, resolved, max_tokens).items()):
            rows.append([lei, r["uri"], name])
    return rows, {"requirement_links": len(rows),
                  "requirements_with_links": len({row[1] for row in rows})}
