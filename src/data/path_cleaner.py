"""Path cleaning utilities."""

from __future__ import annotations

from typing import Iterable


def compress_consecutive_duplicates(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    for x in items:
        if not x:
            continue
        if not out or out[-1] != x:
            out.append(x)
    return out


def clean_asn_path(asn_path: list[str | None], min_len: int = 2) -> list[str]:
    no_null = [x for x in asn_path if x and x != "AS_UNKNOWN"]
    cleaned = compress_consecutive_duplicates(no_null)
    if len(cleaned) < min_len:
        return []
    return cleaned


def path_to_edges(path: list[str]) -> list[tuple[str, str]]:
    if len(path) < 2:
        return []
    return [(path[i], path[i + 1]) for i in range(len(path) - 1)]


def path_signature(path: list[str]) -> str:
    return "->".join(path)
