"""Deterministic Okapi BM25 retriever for versioned policy markdown."""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel

BM25_CONFIG: dict[str, Any] = {
    "version": "1.0",
    "k1": 1.5,
    "b": 0.75,
    "tokenizer": "lower_alnum_v1",
}

_SECTION_HEADING_RE = re.compile(r"^##\s+\[(?P<section_id>[A-Z0-9\-]+)\]\s+(?P<title>.+?)\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_lower_alnum(text: str) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer."""
    return _TOKEN_RE.findall(text.lower())


class PolicySection(BaseModel):
    """Parsed section from the policy knowledge base."""

    section_id: str
    title: str
    body: str


class PolicySearchHit(BaseModel):
    """Single BM25 search hit returned by search_policy."""

    section_id: str
    title: str
    score: float
    excerpt: str


def parse_policy_sections(markdown_text: str) -> list[PolicySection]:
    """Split heading-delimited policy markdown into PolicySection chunks."""
    sections: list[PolicySection] = []
    current_id: str | None = None
    current_title: str | None = None
    body_lines: list[str] = []

    def _flush() -> None:
        # Whenever we finish reading a section, _flush() combines body lines into a PolicySection.
        if current_id is not None and current_title is not None:
            sections.append(
                PolicySection(
                    section_id=current_id,
                    title=current_title,
                    body="\n".join(body_lines).strip(),
                )
            )

    for raw_line in markdown_text.splitlines():
        match = _SECTION_HEADING_RE.match(raw_line)
        if match: #if a heading is found
            _flush()
            current_id = match.group("section_id")
            current_title = match.group("title")
            body_lines = []
        elif current_id is not None: #if a body is found
            body_lines.append(raw_line)

    _flush()
    return sections


class BM25PolicyIndex:
    """Pure-Python deterministic Okapi BM25 index over policy sections."""

    def __init__(
        self,
        sections: list[PolicySection],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not sections:
            raise ValueError("Policy index requires at least one section.")
        self.sections = sections
        self.k1 = k1
        self.b = b
        self.config: dict[str, Any] = {
            "version": BM25_CONFIG["version"],
            "k1": k1,
            "b": b,
            "tokenizer": BM25_CONFIG["tokenizer"],
        }

        self._doc_tokens: list[list[str]] = [
            tokenize_lower_alnum(f"{sec.section_id} {sec.title} {sec.body}") for sec in sections
        ]
        self._doc_tf: list[Counter[str]] = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths: list[int] = [len(tokens) for tokens in self._doc_tokens]
        self._avgdl: float = sum(self._doc_lengths) / len(self._doc_lengths)

        n_docs = len(sections)
        df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                df[term] += 1

        # Robertson-Sparck Jones IDF smoothed with +1.0 for non-negative small-corpus weights.
        self._idf: dict[str, float] = {
            term: math.log(((n_docs - freq + 0.5) / (freq + 0.5)) + 1.0)
            for term, freq in df.items()
        }

    @classmethod
    def from_markdown_file(
        cls,
        path: Path | str = Path("data/knowledge_base/policy_v1.md"),
    ) -> "BM25PolicyIndex":
        """Load and index policy sections from a markdown file."""
        text = Path(path).read_text(encoding="utf-8")
        return cls(parse_policy_sections(text))

    def valid_section_ids(self) -> set[str]:
        """Return all valid policy section IDs present in the index."""
        return {sec.section_id for sec in self.sections}

    def search(self, query: str, top_k: int = 3) -> list[PolicySearchHit]:
        """Return top_k policy chunks ordered deterministically by (-score, section_id)."""
        if top_k <= 0:
            return []
        query_terms = tokenize_lower_alnum(query)
        scored: list[tuple[float, str, PolicySection]] = []

        for idx, section in enumerate(self.sections):
            tf = self._doc_tf[idx]
            dl = self._doc_lengths[idx]
            score = 0.0
            for term in query_terms:
                if term not in tf or term not in self._idf:
                    continue
                freq = tf[term]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += self._idf[term] * ((freq * (self.k1 + 1.0)) / denom)
            scored.append((score, section.section_id, section))

        scored.sort(key=lambda item: (-item[0], item[1]))
        hits: list[PolicySearchHit] = []
        for score, _sec_id, section in scored[:top_k]:
            hits.append(
                PolicySearchHit(
                    section_id=section.section_id,
                    title=section.title,
                    score=round(score, 4),
                    excerpt=section.body,
                )
            )
        return hits
