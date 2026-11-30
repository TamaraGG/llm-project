"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, LLMResponse, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

ERP_RETRIES = 2
NOT_FOUND = "В базе знаний не найдено."
NOT_FOUND_CORE = "в базе знаний не найдено."
ERP_NOTE = "Данные ERP получить не удалось."
ERP_DOWN = "ERP недоступна"

SYSTEM_PROMPT = (
    "Ты ассистент диспетчера сервисной службы «ПолярТех». Отвечай только по результатам "
    "инструментов. Всегда начинай с вызова инструмента. В search_knowledge и summarize_topic "
    "передавай вопрос пользователя целиком, сохраняя слова «какую деталь заказать», «сейчас» "
    "и все коды; убирай только фрагменты про остаток, цену и оформление заказа. Не вызывай "
    "check_stock и get_price, если пользователь не спрашивал про остаток или цену. Если в "
    "результате поиска есть final_replacement, берёшь последнюю деталь цепочки. "
    "Какую деталь заказывать, узнавай через "
    "search_knowledge: деталь может быть снята с производства и заменена, называй последнюю "
    "деталь цепочки замены. Остатки, цены и заказ запрашивай именно для последней детали "
    "цепочки. Остатки и цены бери из check_stock и get_price. Не выдумывай коды, цены и "
    "остатки. «Данных нет» и «остаток 0» – разные ответы. Если ERP недоступна, так и скажи. "
    "Если пользователь просит оформить заказ, вызови create_service_order и не сообщай, что "
    "заказ оформлен, пока не вызвал этот инструмент. Заказ создавай только если пользователь "
    "явно назвал количество. Если инструменты не дали данных, отвечай: "
    f"«{NOT_FOUND}»"
)

NUDGE_ORDER = (
    "Пользователь просит оформить заказ. Вызови create_service_order: part_id возьми из "
    "результатов поиска (последняя деталь цепочки замены), warehouse, qty и model возьми из "
    "вопроса пользователя."
)

_WORD_NUMS = {
    "один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
}
_NUM = r"\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_NUM_RE = re.compile(_NUM)
_PRICE_RE = re.compile(rf"({_NUM})\s*(?:руб|₽|р\.)|цен\w*[^\d\n]{{0,20}}?({_NUM})", re.I)
_STOCK_RE = re.compile(r"(\d+)\s*(?:шт\b|штук|единиц|ед\.)|остат\w*[^\d\n]{0,30}?(\d+)", re.I)
_CODE_LIKE_RE = re.compile(r"\b[A-Za-zА-Яа-я]{1,3}-\d{1,6}[A-Za-z]?\b")
_ERROR_NUM_RE = re.compile(r"(?:ошибк\w*|код\w*|error)\s*[:№#]?\s*\d+", re.I)
_REPLACED_RE = re.compile(r"(P-\d{4}[A-Z]?)\s*-REPLACED_BY->\s*(?=(P-\d{4}[A-Z]?))")
_ORDER_INTENT_RE = re.compile(
    r"\bоформи(?:те)?\b|\bоформ\w*\s+заказ|созда\w*\s+заказ|сдела\w*\s+заказ|\bзакажи(?:те)?\b", re.I
)
_ORDER_CLAIM_RE = re.compile(
    r"заказ\s+(?:\w+\s+)?(?:оформлен|создан)|(?:оформлен|создан)\w*\s+(?:\w+\s+)?заказ", re.I
)


def _is_refusal(answer: str) -> bool:
    """Ответ состоит из отказа, а не содержит его фразу среди полезных сведений."""
    norm = re.sub(r"[\W_]+", " ", answer.lower()).strip()
    return norm.startswith(NOT_FOUND_CORE) and len(norm) <= len(NOT_FOUND_CORE) + 20

def _codes(text: str) -> set[str]:
    return {normalize_code(c) for c in find_codes(text)}


def _to_float(s: str) -> float:
    return float(re.sub(r"[ \u00a0]", "", s).replace(",", "."))


def _numbers(text: str) -> set[float]:
    """Все числа текста; «2 630» читается как 2630."""
    return {_to_float(m) for m in _NUM_RE.findall(text)}


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, sort_keys=True)


def _question_quantities(question: str) -> set[int]:
    """Количества, названные в вопросе. Числа внутри кодов и номера ошибок не считаются."""
    text = _ERROR_NUM_RE.sub(" ", _CODE_LIKE_RE.sub(" ", question))
    nums = {int(v) for v in map(_to_float, _NUM_RE.findall(text)) if v == int(v)}
    nums |= {_WORD_NUMS[w] for w in re.findall(r"[а-яё]+", text.lower()) if w in _WORD_NUMS}
    return nums


def _qty_named(qty: Any, quantities: set[int]) -> bool:
    try:
        value = float(qty)
    except (TypeError, ValueError):
        return False
    return value == int(value) and int(value) in quantities


def _collect_sources(result: Any, acc: list[str]) -> None:
    if isinstance(result, dict):
        for s in result.get("sources") or []:
            if isinstance(s, str) and s not in acc:
                acc.append(s)


def _order_id(result: dict) -> str | None:
    for key in ("order_id", "order_number", "number", "id"):
        if result.get(key):
            return str(result[key])
    return None


def _collect_replacements(result: dict, replaced: dict[str, str]) -> None:
    """Запоминает связи «деталь -> её замена» из фактов, включая цепочки в одной строке."""
    for fact in result.get("facts") or []:
        for m in _REPLACED_RE.finditer(str(fact)):
            replaced[normalize_code(m.group(1))] = normalize_code(m.group(2))


def _final_replacement(part: str, replaced: dict[str, str]) -> str | None:
    """Последняя деталь цепочки замены или None, если деталь не заменена."""
    current, seen = part, {part}
    while current in replaced and replaced[current] not in seen:
        current = replaced[current]
        seen.add(current)
    return current if current != part else None


def _unsupported(answer: str, allowed_text: str) -> list[str]:
    """Коды, цены и остатки ответа, которых нет в вопросе и результатах инструментов."""
    bad: list[str] = []
    allowed_codes = _codes(allowed_text)
    for code in sorted(_codes(answer)):
        if code not in allowed_codes:
            bad.append(f"код {code}")
    allowed_nums = _numbers(allowed_text)
    for a, b in _PRICE_RE.findall(answer):
        value = a or b
        if value and _to_float(value) not in allowed_nums:
            bad.append(f"цена {value}")
    for a, b in _STOCK_RE.findall(answer):
        value = a or b
        if value and float(value) not in allowed_nums:
            bad.append(f"остаток {value}")
    return bad


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: list[str] = []
    cache: dict[tuple[str, str], dict] = {}
    knowledge: list[str] = []
    results_text: list[str] = []
    known_parts: set[str] = set()
    replaced: dict[str, str] = {}  # деталь -> деталь, которой она заменена (из facts)
    order_ids: list[str] = []
    question_codes = _codes(question)
    quantities = _question_quantities(question)
    wants_order = bool(_ORDER_INTENT_RE.search(question))
    erp_failed = False
    kb_refused = False
    not_found_seen = False  # ERP ответил «не найдено»
    ok_results = 0          # результаты инструментов без ошибки
    fix_used = False
    order_nudged = False

    def finish(answer: str, **kw: Any) -> AgentResult:
        low = answer.lower()
        if erp_failed and not ("erp" in low and "не удалось" in low):
            answer = f"{answer}\n{ERP_NOTE}".strip()
        return AgentResult(answer=answer, steps=steps, sources=sources, **kw)

    def record(name: str, args: dict, res: dict | None = None, error: str | None = None) -> None:
        steps.append(ToolStep(tool=name, args=args, result=res, error=error))

    def reject(call: ToolCall, args: dict, message: str) -> None:
        record(call.name, args, None, message)
        messages.append(tool_message(call, {"error": message}))

    def nudge(resp: LLMResponse, text: str) -> None:
        messages.append(resp.as_message())
        messages.append({"role": "user", "content": text})

    while True:
        resp = llm.chat(messages, tools=TOOL_SCHEMAS)

        if not resp.tool_calls and not steps and "search_knowledge" in tools:
            # модель ответила без инструмента: первый поиск делает агент
            resp = LLMResponse("", [ToolCall("auto-search", "search_knowledge", {"question": question})])

        if not resp.tool_calls:
            if kb_refused and not knowledge and not order_ids:
                return finish(NOT_FOUND, refused=True)
            if not_found_seen and ok_results == 0 and not order_ids:
                return finish(NOT_FOUND, refused=True)

            # просили оформить заказ, а create_service_order не вызывался
            if (
                wants_order
                and not order_nudged
                and len(steps) < max_steps
                and not any(s.tool == "create_service_order" for s in steps)
            ):
                order_nudged = True
                nudge(resp, NUDGE_ORDER)
                continue

            answer = (resp.content or "").strip()
            bad = _unsupported(answer, question + " " + " ".join(results_text)) if answer else []
            if answer and _ORDER_CLAIM_RE.search(answer) and not order_ids:
                bad.append("заказ не создавался, create_service_order не вызван")
            if answer and not bad:
                if _is_refusal(answer):
                    return finish(answer, refused=True)
                for oid in order_ids:
                    if oid not in answer:
                        answer += f"\nЗаказ создан: {oid}."
                return finish(answer)
            if fix_used or (not answer and not steps):
                return finish(NOT_FOUND, refused=True)
            fix_used = True
            nudge(
                resp,
                "В ответе есть недостоверные утверждения: "
                + ", ".join(bad or ["ответ пуст"])
                + f". Исправь ответ: используй только полученные данные или напиши «{NOT_FOUND}»",
            )
            continue

        messages.append(resp.as_message())

        for call in resp.tool_calls:
            if len(steps) >= max_steps:
                lines = list(knowledge)
                lines += [
                    f"{s.tool}: {_dump(s.result)}"
                    for s in steps
                    if s.result and s.error is None and s.tool not in ("search_knowledge", "summarize_topic")
                ]
                text = "\n".join(lines) or "Подтверждённых данных пока нет."
                return finish(
                    f"{text}\nРабота прервана: достигнут лимит шагов ({max_steps}).",
                    refused=not lines,
                )

            name = call.name
            args = call.arguments if isinstance(call.arguments, dict) else {"_raw": call.arguments}

            if name not in tools:
                reject(call, {}, f"неизвестный инструмент {name}; доступны: {sorted(tools)}")
                continue
            if "_raw" in args:
                reject(call, {}, "аргументы вызова не разобраны как JSON-объект")
                continue

            part = args.get("part_id")
            if part is not None:
                code = normalize_code(str(part))
                if code not in question_codes | known_parts:
                    reject(
                        call,
                        args,
                        f"Номер детали {part} не назван в вопросе и не найден в результатах "
                        "инструментов. Сначала вызови search_knowledge, чтобы узнать деталь.",
                    )
                    continue

                successor = _final_replacement(code, replaced)
                if successor and code not in question_codes:
                    reject(
                        call,
                        args,
                        f"Деталь {code} заменена на {successor}. "
                        f"Запрашивай остаток, цену и заказ для {successor}.",
                    )
                    continue

            if name == "create_service_order":
                if not _qty_named(args.get("qty"), quantities):
                    record(name, args, None, "количество не названо пользователем")
                    return finish("Сколько штук детали нужно заказать? Укажите количество.")
                if not confirm:
                    record(name, args)
                    return finish(
                        f"Готов создать заказ: деталь {args.get('part_id')}, склад "
                        f"{args.get('warehouse')}, количество {args.get('qty')}. "
                        "Подтвердите создание заказа.",
                        needs_confirmation=True,
                        pending_action={"tool": name, "args": args},
                    )

            key = (name, _dump(args))
            if key in cache:
                record(name, args, cache[key], cache[key].get("error"))
                messages.append(tool_message(call, cache[key]))
                continue

            res: dict | None = None
            error = ""
            for _ in range(ERP_RETRIES + 1):
                try:
                    res = tools[name](**args)
                    break
                except ErpUnavailable:
                    error = ERP_DOWN
                except TypeError as exc:
                    error = f"неверные аргументы: {exc}"
                    break
            if res is None:
                if error == ERP_DOWN:
                    erp_failed = True
                    reject(call, args, "ERP недоступна, данные получить не удалось")
                else:
                    reject(call, args, error)
                continue

            cache[key] = res
            record(name, args, res, res.get("error"))
            _collect_sources(res, sources)
            text = _dump(res)
            results_text.append(text)
            known_parts |= _codes(text)
            _collect_replacements(res, replaced)

            is_search = name in ("search_knowledge", "summarize_topic")
            soft_refused = is_search and (
                bool(res.get("refused")) or NOT_FOUND_CORE in str(res.get("answer", "")).lower()
            )
            shown = res
            if name == "search_knowledge" and res.get("facts"):
                chains = {p: s for p in sorted(_codes(text)) if (s := _final_replacement(p, replaced))}
                if soft_refused or chains:
                    shown = {"facts": res["facts"], "sources": res.get("sources", [])}
                    if chains:
                        shown["final_replacement"] = chains
                    if soft_refused:
                        shown["note"] = "Готового ответа нет. Определи ответ по фактам."
                    else:
                        shown["answer"] = res.get("answer")
            messages.append(tool_message(call, shown))

            if "error" in res:
                if "не найден" in str(res["error"]).lower():
                    not_found_seen = True
                continue
            ok_results += 1
            if name == "search_knowledge" and res.get("refused") and not res.get("facts"):
                kb_refused = True
            if is_search and res.get("answer") and not soft_refused:
                knowledge.append(str(res["answer"]))
            if name == "create_service_order" and (oid := _order_id(res)):
                order_ids.append(oid)