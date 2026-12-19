"""Teacher labels for the trained extractor: a local LLM (Ollama) runs the *same* system
prompt and output schema as the Claude extractor (extract/suppliers.py), over the training
filers' passages. Free and offline, so the training set can be large; its own precision and
recall are measured on the gold set like any other extractor (`evaluate-extraction --teacher`).

Labels are appended to a JSONL cache keyed by (passage, model, prompt version), so an
interrupted labelling run resumes where it stopped and a prompt change relabels everything.
A failed call is not cached: it is retried on the next run, never recorded as "no companies".
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import httpx
from pydantic import ValidationError

from supplygraph.extract.suppliers import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    FilerContext,
    Mention,
    PassageRelations,
    relations_to_mentions,
)
from supplygraph.extract.text import Passage

log = logging.getLogger(__name__)

TEACHER = "TEACHER"
DEFAULT_TEACHER_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
# Ollama's default context (4096) silently truncates long passages; 6000-char passages plus the
# prompt and the JSON answer fit in 8192.
NUM_CTX = 8192


class OllamaTeacher:
    def __init__(self, model: str = DEFAULT_TEACHER_MODEL, base_url: str = DEFAULT_OLLAMA_URL,
                 *, client: httpx.Client | None = None, timeout: float = 600.0) -> None:
        self.model = model
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def classify(self, passage: Passage, filer: FilerContext) -> PassageRelations | None:
        body = {
            "model": self.model,
            "stream": False,
            "format": PassageRelations.model_json_schema(),
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(
                    {"filer": filer.name, "passage": passage.text}, ensure_ascii=False)},
            ],
        }
        try:
            resp = self._client.post("/api/chat", json=body)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            return PassageRelations.model_validate_json(content)
        except (httpx.HTTPError, KeyError, ValueError, ValidationError) as exc:
            log.warning("Teacher failed on passage %s (%s); will retry next run",
                        passage.id, exc)
            return None


class LabelCache:
    """Append-only JSONL of teacher answers; the last line for a key wins."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: dict[tuple[str, str, str], dict] = {}
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        self._rows[(row["passage_id"], row["model"],
                                    row["prompt_version"])] = row

    def get(self, passage_id: str, model: str) -> PassageRelations | None:
        row = self._rows.get((passage_id, model, PROMPT_VERSION))
        return PassageRelations.model_validate(row["relations"]) if row else None

    def put(self, passage: Passage, model: str, relations: PassageRelations) -> None:
        row = {"passage_id": passage.id, "filer_cik": passage.filer_cik, "model": model,
               "prompt_version": PROMPT_VERSION, "relations": relations.model_dump()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._rows[(passage.id, model, PROMPT_VERSION)] = row


def label_passages(teacher: OllamaTeacher, cache: LabelCache,
                   items: Iterable[tuple[FilerContext, Passage]]) -> dict[str, int]:
    counts = {"cached": 0, "labelled": 0, "failed": 0}
    for ctx, passage in items:
        if cache.get(passage.id, teacher.model) is not None:
            counts["cached"] += 1
            continue
        parsed = teacher.classify(passage, ctx)
        if parsed is None:
            counts["failed"] += 1
            continue
        cache.put(passage, teacher.model, parsed)
        counts["labelled"] += 1
        if counts["labelled"] % 25 == 0:
            log.info("teacher: %s", counts)
    return counts


class TeacherExtractor:
    """The teacher as an Extractor, so the gold-set evaluation can score it."""

    method = TEACHER

    def __init__(self, teacher: OllamaTeacher, cache: LabelCache,
                 aliases: Mapping[str, str]) -> None:
        self.teacher, self.cache, self.aliases = teacher, cache, dict(aliases)
        self.model = teacher.model

    def extract(self, passage: Passage, filer: FilerContext) -> list[Mention] | None:
        parsed = self.cache.get(passage.id, self.model)
        if parsed is None:
            parsed = self.teacher.classify(passage, filer)
            if parsed is None:
                return None
            self.cache.put(passage, self.model, parsed)
        mentions, _ = relations_to_mentions(parsed.relations, passage, filer, self.aliases,
                                            self.model)
        return [dataclasses.replace(m, method=TEACHER) for m in mentions]
