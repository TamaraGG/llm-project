import re

from pydantic import BaseModel

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name
from assistant.infra.schemas import ENTITY_TYPES, RELATION_SIGNATURES, Entity, Relation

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


def _repair_truncated_json(text: str) -> str:
    """Восстанавливает оборванный JSON, закрывая скобки до последнего целого объекта."""
    last_brace = text.rfind("}")
    if last_brace == -1:
        return text

    truncated = text[:last_brace + 1].strip()
    open_brackets = truncated.count("[") - truncated.count("]")
    open_braces = truncated.count("{") - truncated.count("}")

    return truncated + ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces))

def _clean_json_text(text: str) -> str:
    """Очищает строку от markdown-блоков ```json ... ```."""
    stripped = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped)
    return match.group(1).strip() if match else stripped


def canonical_type(raw_type: str) -> str | None:
    if not isinstance(raw_type, str):
        return None
    type_map = {t.lower(): t for t in ENTITY_TYPES}
    return type_map.get(raw_type.strip().lower())


def check_one_entity(
    raw_type: str,
    raw_name: str,
    dictionary: dict[str, list[str]],
    valid_codes: set[str],
) -> Entity | None:
    """Возвращает заполненный Entity, если тип и имя правильные, иначе - None."""
    canon_type = canonical_type(raw_type)
    if not canon_type:
        return None

    canon_name = canonical_name(canon_type, raw_name, dictionary)
    if not canon_name or (canon_type in CODE_TYPES and canon_name not in valid_codes):
        return None

    return Entity(type=canon_type, name=canon_name)


def check_entities(raw_entities: list[RawEntity], chunk_codes: set[str]) -> tuple[list[Entity], int]:
    """Проверяет сущности по тексту чанка и словарю."""
    valid_entities: list[Entity] = []
    seen_node_ids: set[str] = set()
    dropped: int = 0
    dictionary = vocabulary()

    for raw in raw_entities:
        entity = check_one_entity(
            raw_type=raw.type,
            raw_name=raw.name,
            dictionary=dictionary,
            valid_codes=chunk_codes,
        )
        if entity is None:
            dropped += 1
        elif entity.node_id not in seen_node_ids:
            seen_node_ids.add(entity.node_id)
            valid_entities.append(entity)

    return valid_entities, dropped


def canonical_relation_type(raw_rel_type: str) -> str | None:
    if not isinstance(raw_rel_type, str):
        return None
    rel_type_map = {s.lower(): s for s in RELATION_SIGNATURES}
    return rel_type_map.get(raw_rel_type.strip().lower())


def check_relations(raw_relations: list[RawRelation], chunk_codes: set[str]) -> tuple[list[Relation], int]:
    """Проверяет связи по типам, схеме и тексту чанка."""
    dropped: int = 0
    valid_relations: list[Relation] = []
    seen_rel_keys: set[tuple[str, str, str]] = set()
    dictionary = vocabulary()

    for raw in raw_relations:
        object_entity: Entity | None = check_one_entity(raw.object_type, raw.object, dictionary, chunk_codes)
        if object_entity is None:
            dropped += 1
            continue

        subject_entity: Entity | None = check_one_entity(raw.subject_type, raw.subject, dictionary, chunk_codes)
        if subject_entity is None:
            dropped += 1
            continue

        canon_rel_type = canonical_relation_type(raw.type)
        if canon_rel_type is None:
            dropped += 1
            continue

        relation = Relation(subject=subject_entity, type=canon_rel_type, object=object_entity)
        if not relation.matches_schema():
            dropped += 1
            continue

        rel_key = (subject_entity.node_id, canon_rel_type, object_entity.node_id)
        if rel_key not in seen_rel_keys:
            seen_rel_keys.add(rel_key)
            valid_relations.append(relation)

    return valid_relations, dropped