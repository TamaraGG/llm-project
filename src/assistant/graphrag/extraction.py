"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import re

from pydantic import BaseModel, ValidationError

from assistant.graphrag.extra_functions.extraction_functions import check_entities, check_relations, \
    _repair_truncated_json, _clean_json_text
from assistant.graphrag.prompts.extraction_prompts import (
    EXAMPLE_CHUNK_EXTRACTION,
    EXAMPLE_TEXT,
    EXTRACTION_PROMPT,
)
from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)


MAX_TOKENS = 4096

class RawEntity(BaseModel):
    type: str
    name: str


class RawRelation(BaseModel):
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class RawExtraction(BaseModel):
    entities: list[RawEntity] = []
    relations: list[RawRelation] = []




def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    result = ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=[],
        relations=[],
        dropped=0,
    )

    messages = [
        {"role": "system", "content": EXTRACTION_PROMPT},
        {"role": "user", "content": f"Извлеки сущности и связи из текста:\n{EXAMPLE_TEXT}"},
        {"role": "assistant", "content": f"{EXAMPLE_CHUNK_EXTRACTION}"},
        {"role": "user", "content": f"Извлеки сущности и связи из текста:\n{chunk.text}"},
    ]

    for _ in range(2):
        output = llm.chat(messages=messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_TOKENS)
        cleaned = _clean_json_text(output.content)
        try:
            extraction = RawExtraction.model_validate_json(cleaned)
        except (ValidationError, ValueError, TypeError):
            try:
                repaired = _repair_truncated_json(cleaned)
                extraction = RawExtraction.model_validate_json(repaired)
            except (ValidationError, ValueError, TypeError):
                continue

        chunk_codes: set[str] = set(find_codes(chunk.text))
        entities, dropped_ent = check_entities(extraction.entities, chunk_codes)
        relations, dropped_rel = check_relations(extraction.relations, chunk_codes)

        all_entities = list(entities)
        seen_nodes = {e.node_id for e in all_entities}
        for r in relations:
            for end in (r.subject, r.object):
                if end.node_id not in seen_nodes:
                    seen_nodes.add(end.node_id)
                    all_entities.append(end)

        result.entities = all_entities
        result.relations = relations
        result.dropped = dropped_rel + dropped_ent
        break

    return result
