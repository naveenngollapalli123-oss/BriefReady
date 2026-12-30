"""Deterministic validation, HTML entity decoding, and verbatim quote grounding.

Before any AI output is returned to the browser, this module:
1. Decodes stray HTML character entities emitted by the LLM into plain UTF-8 text
   (XSS safety is preserved because the frontend renders strictly with `textContent`).
2. Verifies that every evidence quote exists verbatim in the original client request.
3. Downgrades tentative deliverables (such as undecided copywriting or photography)
   and unverified claims instead of trusting the LLM blindly.
4. Enforces cross-section consistency and removes duplicate missing/question items.
5. Records exact, transparent adjustment entries explaining every item that failed
   verification or was downgraded.
"""

from __future__ import annotations

import html
import re

from typing import Any

from pydantic import BaseModel

from backend.schemas import (
    TO_BE_CONFIRMED,
    AnalyseResponse,
    GeminiAnalysisPayload,
    GeminiClientQuestion,
    GeminiInputAssessment,
    GeminiMissingItem,
    GeminiProjectBrief,
    QuoteVerificationStats,
    VerificationAdjustment,
    VerifiedConfirmedItem,
    VerifiedDeliverableItem,
    VerifiedRejectedItem,
    VerifiedUnclearItem,
)

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
NONE_EXPLICITLY_STATED = "None explicitly stated"

# Matches numeric HTML entities (decimal or hex, upper/lowercase x, optional semicolon)
# and named entities WITH a trailing semicolon (avoids corrupting query params like `&copy=2`).
HTML_ENTITY_RE = re.compile(
    r"&(?:#\d+;?|#[xX][0-9a-fA-F]+;?|[a-zA-Z][a-zA-Z0-9]+;)"
)
MAX_ENTITY_DECODE_PASSES = 5
ELLIPSIS_RE = re.compile(r"(\.\.\.|…)")
NORMALIZE_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")

# Empty-section placeholder descriptions that Gemini occasionally emits in `explicitly_rejected`.
EMPTY_REJECTION_PLACEHOLDER_RE = re.compile(
    r"^(?:"
    r"none(?:\s+(?:explicitly\s+)?(?:stated|mentioned|specified|identified|noted|found|provided|listed))?|"
    r"nothing(?:\s+(?:explicitly\s+)?(?:rejected|excluded|stated|mentioned|specified))?|"
    r"n\s*a|not\s+applicable|"
    r"no\s+(?:explicit(?:ly)?\s+)?(?:exclusions?|rejections?|rejected\s+(?:items?|requirements?)|"
    r"excluded\s+(?:items?|requirements?)|out\s+of\s+scope\s+items?)"
    r"(?:\s+(?:were\s+)?(?:explicitly\s+)?(?:stated|mentioned|specified|identified|found|noted|rejected|excluded))?|"
    r"no\s+(?:requirements?|items?)\s+(?:were\s+)?(?:explicitly\s+)?(?:rejected|excluded)"
    r")$",
    re.IGNORECASE,
)

# Unmistakable hedging / deferral phrasing in a quote that prevents marking a deliverable confirmed.
PENDING_QUOTE_RE = re.compile(
    r"\b("
    r"not\s+sure|unsure|maybe|might|possibly|whether|if\s+needed|if\s+necessary|"
    r"undecided|haven['’]t\s+decided|havent\s+decided|still\s+deciding|to\s+be\s+decided|"
    r"to\s+be\s+confirmed|tbd|tbc|phase\s*2|later\s+phase|in\s+the\s+future|"
    r"optional|potentially|depending\s+on|we['’]ll\s+see|don['’]t\s+know|"
    r"need\s+to\s+decide|need\s+to\s+check|could\s+we|would\s+you\s+also|"
    r"do\s+you\s+(?:also\s+)?(?:do|offer|provide|handle)|can\s+you\s+also\s+(?:help|do|provide)"
    r")\b",
    re.IGNORECASE,
)

# Content/media deliverables that require especially explicit client commitment.
CONTENT_MEDIA_RE = re.compile(
    r"\b(copywriting|copy\s+writing|photography|photos|photo\s+shoot|photoshoot|stock\s+photos|content\s+creation|content\s+writing)\b",
    re.IGNORECASE,
)

# Check each optional content/media service individually so mentioning one
# (for example, photography) never justifies adding another (for example, copywriting).
OPTIONAL_CONTENT_MEDIA_SERVICES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("copywriting", re.compile(r"\b(?:copywriting|copy\s+writing)\b", re.IGNORECASE)),
    (
        "photography",
        re.compile(r"\b(?:photography|photos?|photo\s+shoots?|photoshoots?|stock\s+photos?)\b", re.IGNORECASE),
    ),
    ("content creation", re.compile(r"\bcontent\s+creation\b", re.IGNORECASE)),
    ("content writing", re.compile(r"\bcontent\s+writing\b", re.IGNORECASE)),
)


def decode_html_entities(text: str) -> str:
    """Decode single-, double-, or multi-encoded HTML entities into plain text.

    Handles hex entities (`&#x20;`, `&#x4D;`, `&#X41;`), decimal entities (`&#32;`),
    missing-semicolon numeric entities (`&#x20`), and named entities with semicolons
    (`&amp;`, `&nbsp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`).

    Safe to display because the frontend renders strictly with `textContent` /
    `createTextNode` and never injects AI strings via `innerHTML`.
    """
    if not text or "&" not in text:
        return text or ""

    cleaned = text
    for _ in range(MAX_ENTITY_DECODE_PASSES):
        decoded = HTML_ENTITY_RE.sub(lambda m: html.unescape(m.group(0)), cleaned)
        if decoded == cleaned:
            break
        cleaned = decoded

    return cleaned.replace("\u00a0", " ")


def _is_empty_rejection_placeholder(item_text: str, evidence_quote: str) -> bool:
    """Return True when Gemini emitted a placeholder instead of a real exclusion."""
    norm_item = _normalize_key(item_text)
    norm_quote = _normalize_key(evidence_quote)
    if norm_item and EMPTY_REJECTION_PLACEHOLDER_RE.match(norm_item):
        return True
    if not norm_item and norm_quote and EMPTY_REJECTION_PLACEHOLDER_RE.match(norm_quote):
        return True
    return False


def _decode_ai_strings_in_model(
    model: BaseModel,
    skip_fields: frozenset[str] = frozenset(),
) -> BaseModel:
    """Recursively decode HTML entities on all user-visible string fields of a model.

    Always preserves exact source text fields listed in `skip_fields`
    (such as `original_request` and verified `evidence_quote` slices).
    """

    def _walk(value: Any, field_name: str = "") -> Any:
        if field_name in skip_fields:
            return value
        if isinstance(value, str):
            return decode_html_entities(value).strip()
        if isinstance(value, list):
            return [_walk(entry) for entry in value]
        if isinstance(value, dict):
            return {k: _walk(v, k) for k, v in value.items()}
        if isinstance(value, BaseModel):
            updates = {
                name: _walk(getattr(value, name), name)
                for name in type(value).model_fields
            }
            return value.model_copy(update=updates)
        return value

    return _walk(model)


def _strip_surrounding_quotes(text: str) -> str:
    """Remove accidental wrapping quotation marks added by an LLM."""
    cleaned = text.strip()
    quote_pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]
    while len(cleaned) >= 2:
        matched = False
        for left, right in quote_pairs:
            if cleaned.startswith(left) and cleaned.endswith(right):
                cleaned = cleaned[1:-1].strip()
                matched = True
                break
        if not matched:
            break
    return cleaned


def _normalize_key(text: str) -> str:
    lowered = decode_html_entities(text).lower()
    stripped = NORMALIZE_PUNCT_RE.sub(" ", lowered)
    return " ".join(stripped.split())


def _match_quote_slice(candidate: str, original_request: str) -> str | None:
    if len(candidate) < 2:
        return None

    # 1. Exact character-for-character match.
    if candidate in original_request:
        return candidate

    # 2. Case-sensitive whitespace-normalized match mapped back to original slice.
    tokens = candidate.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, original_request)
    if match:
        return match.group(0)

    return None


def find_verbatim_quote(quote: str, original_request: str) -> str | None:
    """Return the exact substring from `original_request` if matched, else None."""
    matched, _ = _find_verbatim_quote_with_meta(quote, original_request)
    return matched


def _find_verbatim_quote_with_meta(quote: str, original_request: str) -> tuple[str | None, bool]:
    """Match a quote against `original_request`, decoding LLM HTML entities if needed.

    Returns `(matched_slice_or_none, used_entity_decoding)`.
    """
    if not quote or not original_request:
        return None, False

    raw_candidate = _strip_surrounding_quotes(quote)
    direct_match = _match_quote_slice(raw_candidate, original_request)
    if direct_match:
        return direct_match, False

    if HTML_ENTITY_RE.search(raw_candidate):
        decoded_candidate = _strip_surrounding_quotes(decode_html_entities(raw_candidate))
        decoded_match = _match_quote_slice(decoded_candidate, original_request)
        if decoded_match:
            return decoded_match, True

    return None, False


def _explain_quote_mismatch(raw_quote: str) -> str:
    decoded = decode_html_entities(raw_quote).strip()
    if not decoded:
        return "No supporting quotation was provided by the AI."
    if ELLIPSIS_RE.search(decoded):
        return (
            "The quote appears to shorten or combine text using an ellipsis ('...'), "
            "so it could not be verified as a single verbatim substring."
        )
    if HTML_ENTITY_RE.search(raw_quote):
        return (
            "The quote contained HTML entities and still did not match any exact text "
            "in the original project request after decoding."
        )
    return (
        "The quoted text did not appear verbatim in the original project request "
        "(it may be paraphrased, reworded, or truncated)."
    )


def _is_unmentioned_optional_service(name: str, original_request: str) -> bool:
    """Return True if a deliverable references an optional content/media service not mentioned in the request."""
    matched_services = [
        pattern
        for _, pattern in OPTIONAL_CONTENT_MEDIA_SERVICES
        if pattern.search(name)
    ]
    if not matched_services:
        return False
    return any(not pattern.search(original_request) for pattern in matched_services)


def _is_tentative_deliverable(name: str, quote: str, notes: str) -> str | None:
    """Return a plain-language reason if a deliverable quote reflects a pending decision."""
    if PENDING_QUOTE_RE.search(quote):
        return (
            "The supporting quote expresses uncertainty or a future/pending decision, "
            "so this cannot be listed as an agreed deliverable yet."
        )

    if CONTENT_MEDIA_RE.search(name):
        combined = f"{quote} {notes}"
        if "?" in quote or PENDING_QUOTE_RE.search(combined):
            return (
                "Content copywriting/photography is currently a pending decision rather "
                "than an explicitly confirmed deliverable."
            )

    return None


def _clean_text(value: str, fallback: str) -> str:
    cleaned = decode_html_entities(value).strip()
    return cleaned if cleaned else fallback


def _clean_list(values: list[str], fallback: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        item = decode_html_entities(raw).strip()
        if not item:
            continue
        key = _normalize_key(item) or item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result if result else [fallback]


def _normalize_brief(brief: GeminiProjectBrief) -> GeminiProjectBrief:
    """Decode entities and ensure blank or unresolved brief fields say 'To be confirmed'."""
    return GeminiProjectBrief(
        project_title=_clean_text(brief.project_title, TO_BE_CONFIRMED),
        overview=_clean_text(brief.overview, TO_BE_CONFIRMED),
        objectives=_clean_list(brief.objectives, TO_BE_CONFIRMED),
        target_audience=_clean_text(brief.target_audience, TO_BE_CONFIRMED),
        confirmed_scope=_clean_list(brief.confirmed_scope, TO_BE_CONFIRMED),
        out_of_scope=_clean_list(brief.out_of_scope, NONE_EXPLICITLY_STATED),
        deliverables_summary=_clean_list(brief.deliverables_summary, TO_BE_CONFIRMED),
        timeline=_clean_text(brief.timeline, TO_BE_CONFIRMED),
        budget=_clean_text(brief.budget, TO_BE_CONFIRMED),
        constraints_and_preferences=_clean_list(
            brief.constraints_and_preferences, TO_BE_CONFIRMED
        ),
        open_items=_clean_list(brief.open_items, TO_BE_CONFIRMED),
    )


def _matches_any_key(text: str, keys: set[str]) -> bool:
    item_key = _normalize_key(text)
    if not item_key:
        return False

    return any(
        key and (
            item_key == key
            or f" {key} " in f" {item_key} "
            or f" {item_key} " in f" {key} "
        )
        for key in keys
    )

def validate_and_enrich(
    payload: GeminiAnalysisPayload,
    original_request: str,
    model_used: str,
    min_meaningful_words: int = 12,
) -> AnalyseResponse:
    """Validate Gemini's structured output against the original request text."""
    warnings: list[str] = []
    adjustments: list[VerificationAdjustment] = []
    total_quotes = 0
    verified_quotes = 0
    downgraded_or_removed = 0
    entity_decoded_quote_count = 0

    confirmed: list[VerifiedConfirmedItem] = []
    unclear: list[VerifiedUnclearItem] = []
    explicitly_rejected: list[VerifiedRejectedItem] = []
    deliverables: list[VerifiedDeliverableItem] = []

    seen_confirmed_keys: set[str] = set()
    seen_unclear_keys: set[str] = set()
    seen_rejected_keys: set[str] = set()
    seen_deliverable_keys: dict[str, int] = {}

    # 1. Verify CONFIRMED items — never allow unverified quotes in Confirmed.
    for item in payload.confirmed:
        req_text = _clean_text(item.requirement, "")
        if not req_text:
            continue
        req_key = _normalize_key(req_text)
        if req_key in seen_confirmed_keys:
            continue
        seen_confirmed_keys.add(req_key)

        total_quotes += 1
        matched_quote, used_decode = _find_verbatim_quote_with_meta(
            item.evidence_quote, original_request
        )
        if matched_quote:
            verified_quotes += 1
            if used_decode:
                entity_decoded_quote_count += 1
            confirmed.append(
                VerifiedConfirmedItem(
                    requirement=req_text,
                    category=_clean_text(item.category, "General"),
                    evidence_quote=matched_quote,
                    quote_verified=True,
                )
            )
        else:
            reason = _explain_quote_mismatch(item.evidence_quote)
            downgraded_or_removed += 1
            adjustments.append(
                VerificationAdjustment(
                    section="confirmed",
                    item=req_text,
                    submitted_quote=decode_html_entities(item.evidence_quote).strip(),
                    action="moved_to_unclear",
                    reason=reason,
                )
            )
            warnings.append(
                f"Moved confirmed item \"{req_text}\" to Unclear: {reason}"
            )
            if req_key not in seen_unclear_keys:
                seen_unclear_keys.add(req_key)
                unclear.append(
                    VerifiedUnclearItem(
                        statement=req_text,
                        evidence_quote="",
                        explanation=(
                            "The AI marked this as confirmed, but BriefReady could not verify an "
                            "exact supporting quotation in your original request. Confirm with the "
                            "client before treating it as agreed."
                        ),
                        clarification_needed="Verify whether the client explicitly requested this.",
                        quote_verified=False,
                    )
                )

    # 2. Verify UNCLEAR items — retain explanation, flag quote verification accurately.
    for item in payload.unclear:
        statement = _clean_text(item.statement, "")
        explanation = _clean_text(item.explanation, "")
        if not statement or not explanation:
            continue
        stmt_key = _normalize_key(statement)
        if stmt_key in seen_unclear_keys:
            continue
        seen_unclear_keys.add(stmt_key)

        matched_quote = None
        if item.evidence_quote.strip():
            total_quotes += 1
            matched_quote, used_decode = _find_verbatim_quote_with_meta(
                item.evidence_quote, original_request
            )
            if matched_quote:
                verified_quotes += 1
                if used_decode:
                    entity_decoded_quote_count += 1
            else:
                reason = _explain_quote_mismatch(item.evidence_quote)
                downgraded_or_removed += 1
                adjustments.append(
                    VerificationAdjustment(
                        section="unclear",
                        item=statement,
                        submitted_quote=decode_html_entities(item.evidence_quote).strip(),
                        action="quote_removed",
                        reason=reason,
                    )
                )
                warnings.append(
                    f"Removed unverified quote for unclear item \"{statement}\": {reason}"
                )
        unclear.append(
            VerifiedUnclearItem(
                statement=statement,
                evidence_quote=matched_quote or "",
                explanation=explanation,
                clarification_needed=_clean_text(
                    item.clarification_needed, "Ask the client to clarify this requirement."
                ),
                quote_verified=bool(matched_quote),
            )
        )

    # 3. Verify EXPLICITLY REJECTED items — strict proof required for real exclusions.
    # Skip empty-section placeholder descriptions (e.g. "None explicitly stated").
    for item in payload.explicitly_rejected:
        rejected_text = _clean_text(item.item, "")
        raw_quote = item.evidence_quote or ""
        if _is_empty_rejection_placeholder(rejected_text, raw_quote):
            continue
        if not rejected_text:
            continue
        rej_key = _normalize_key(rejected_text)
        if rej_key in seen_rejected_keys:
            continue
        seen_rejected_keys.add(rej_key)

        total_quotes += 1
        matched_quote, used_decode = _find_verbatim_quote_with_meta(
            item.evidence_quote, original_request
        )
        if matched_quote:
            verified_quotes += 1
            if used_decode:
                entity_decoded_quote_count += 1
            explicitly_rejected.append(
                VerifiedRejectedItem(
                    item=rejected_text,
                    evidence_quote=matched_quote,
                    notes=_clean_text(item.notes, ""),
                    quote_verified=True,
                )
            )
        else:
            reason = _explain_quote_mismatch(item.evidence_quote)
            downgraded_or_removed += 1
            adjustments.append(
                VerificationAdjustment(
                    section="explicitly_rejected",
                    item=rejected_text,
                    submitted_quote=decode_html_entities(item.evidence_quote).strip(),
                    action="excluded",
                    reason=reason,
                )
            )
            warnings.append(
                f"Excluded unverified rejection \"{rejected_text}\": {reason}"
            )

    # 4. Verify DELIVERABLES checklist — 'confirmed' requires exact quote & non-tentative wording.
    for item in payload.deliverables_checklist:
        name = _clean_text(item.item, "")
        if not name:
            continue
        # Drop AI-invented optional content/media services not mentioned anywhere in the original request.
        if _is_unmentioned_optional_service(name, original_request):
            continue
        notes = _clean_text(item.notes, "")
        deliv_key = _normalize_key(name)
        status = item.status
        matched_quote = None

        if status == "confirmed":
            total_quotes += 1
            matched_quote, used_decode = _find_verbatim_quote_with_meta(
                item.evidence_quote, original_request
            )
            if not matched_quote:
                status = "to_be_confirmed"
                reason = _explain_quote_mismatch(item.evidence_quote)
                downgraded_or_removed += 1
                adjustments.append(
                    VerificationAdjustment(
                        section="deliverable",
                        item=name,
                        submitted_quote=decode_html_entities(item.evidence_quote).strip(),
                        action="downgraded_to_tbc",
                        reason=reason,
                    )
                )
                warnings.append(
                    f"Changed deliverable \"{name}\" to 'To be confirmed': {reason}"
                )
            else:
                tentative_reason = _is_tentative_deliverable(name, matched_quote, notes)
                if tentative_reason:
                    # Keep the verbatim quote mismatch honest: not counted as a verified agreed deliverable.
                    status = "to_be_confirmed"
                    matched_quote = None
                    downgraded_or_removed += 1
                    adjustments.append(
                        VerificationAdjustment(
                            section="deliverable",
                            item=name,
                            submitted_quote=decode_html_entities(item.evidence_quote).strip(),
                            action="downgraded_to_tbc",
                            reason=tentative_reason,
                        )
                    )
                    warnings.append(
                        f"Changed deliverable \"{name}\" to 'To be confirmed': {tentative_reason}"
                    )
                else:
                    verified_quotes += 1
                    if used_decode:
                        entity_decoded_quote_count += 1
        elif item.evidence_quote.strip():
            # Retain quote only if it matches verbatim (informational, not counted as confirmed proof).
            matched_quote, _ = _find_verbatim_quote_with_meta(
                item.evidence_quote, original_request
            )

        if deliv_key in seen_deliverable_keys:
            # Prefer a verified confirmed version only if already confirmed; avoid duplicates.
            existing_idx = seen_deliverable_keys[deliv_key]
            existing = deliverables[existing_idx]
            if existing.status == "to_be_confirmed" and status == "confirmed":
                deliverables[existing_idx] = VerifiedDeliverableItem(
                    item=name,
                    status=status,
                    evidence_quote=matched_quote or "",
                    notes=notes,
                    quote_verified=bool(matched_quote),
                )
            continue

        seen_deliverable_keys[deliv_key] = len(deliverables)
        deliverables.append(
            VerifiedDeliverableItem(
                item=name,
                status=status,
                evidence_quote=matched_quote or "",
                notes=notes,
                quote_verified=bool(matched_quote),
            )
        )   
  

    # 5. Clean, deduplicate, and prioritise missing decisions & client questions.
    rejected_keys = {_normalize_key(r.item) for r in explicitly_rejected if _normalize_key(r.item)}
    # Remove deliverables that are explicitly rejected by the client.
    # They belong only in the out-of-scope section, never in pending scope.
    deliverables = [
        d for d in deliverables
        if not _matches_any_key(d.item, rejected_keys)
    ]

    raw_missing = [
        GeminiMissingItem(
            topic=_clean_text(m.topic, ""),
            description=_clean_text(m.description, ""),
            impact=_clean_text(m.impact, ""),
            priority=m.priority,
        )
        for m in payload.missing
    ]
    raw_missing = [m for m in raw_missing if m.topic and m.description]
    raw_missing.sort(key=lambda m: PRIORITY_ORDER.get(m.priority, 99))

    missing: list[GeminiMissingItem] = []
    seen_missing_topics: set[str] = set()
    for m in raw_missing:
        topic_key = _normalize_key(m.topic)
        if not topic_key or topic_key in seen_missing_topics:
            continue
        if _matches_any_key(m.topic, rejected_keys):
            # Preserve strict separation: explicitly rejected items are not "missing".
            continue
        seen_missing_topics.add(topic_key)
        missing.append(m)

    raw_questions = [
        GeminiClientQuestion(
            priority=q.priority,
            topic=_clean_text(q.topic, ""),
            question=_clean_text(q.question, ""),
            reason=_clean_text(q.reason, ""),
        )
        for q in payload.client_questions
    ]
    raw_questions = [q for q in raw_questions if q.question]
    raw_questions.sort(key=lambda q: PRIORITY_ORDER.get(q.priority, 99))

    questions: list[GeminiClientQuestion] = []
    seen_question_keys: set[str] = set()

    for q in raw_questions:
        # Never ask questions about explicitly excluded items.
        if (
            _matches_any_key(q.topic, rejected_keys)
            or _matches_any_key(q.question, rejected_keys)
        ):
            continue

        q_key = _normalize_key(q.question)
        if not q_key or q_key in seen_question_keys:
            continue

        seen_question_keys.add(q_key)
        questions.append(q)
    # 6. Normalise brief and keep it strictly consistent with verified findings.
    brief = _normalize_brief(payload.project_brief)
    if explicitly_rejected:
        brief.out_of_scope = [r.item for r in explicitly_rejected]
    else:
        brief.out_of_scope = [NONE_EXPLICITLY_STATED]

    pending_deliverables = [d for d in deliverables if d.status == "to_be_confirmed"]
    pending_deliv_keys = {_normalize_key(d.item) for d in pending_deliverables if _normalize_key(d.item)}
    excluded_from_confirmed_keys = rejected_keys | pending_deliv_keys

    if not confirmed:
        brief.confirmed_scope = [TO_BE_CONFIRMED]
        brief.objectives = [TO_BE_CONFIRMED]
    else:
        filtered_scope = [
            entry
            for entry in brief.confirmed_scope
            if not _matches_any_key(entry, excluded_from_confirmed_keys)
        ]
        brief.confirmed_scope = filtered_scope if filtered_scope else [TO_BE_CONFIRMED]

    filtered_deliverables_summary = [
        entry
        for entry in brief.deliverables_summary
        if not _matches_any_key(entry, excluded_from_confirmed_keys)
    ]
    if filtered_deliverables_summary:
        brief.deliverables_summary = filtered_deliverables_summary
    else:
        confirmed_deliv_names = [d.item for d in deliverables if d.status == "confirmed"]
        brief.deliverables_summary = confirmed_deliv_names if confirmed_deliv_names else [TO_BE_CONFIRMED]

    # Ensure pending deliverables appear in open items without repeating existing entries.
    existing_open_keys = {_normalize_key(o) for o in brief.open_items if _normalize_key(o)}
    open_items = [
    o for o in brief.open_items
    if _normalize_key(o) != _normalize_key(TO_BE_CONFIRMED)
    and not _matches_any_key(o, rejected_keys)
]
    for pending in pending_deliverables:
        p_key = _normalize_key(pending.item)
        if p_key and not any(p_key in ek for ek in existing_open_keys):
            open_items.append(f"Confirm whether '{pending.item}' is included in scope")
            existing_open_keys.add(p_key)
    brief.open_items = open_items if open_items else [TO_BE_CONFIRMED]

    # 7. Decode entities in assessment and run conservative check for very short inputs.
    assessment = GeminiInputAssessment(
        is_too_short_or_vague=payload.input_assessment.is_too_short_or_vague,
        clarity_score=payload.input_assessment.clarity_score,
        summary=_clean_text(payload.input_assessment.summary, "Analysis summary unavailable."),
        cannot_be_determined=_clean_list(payload.input_assessment.cannot_be_determined, "")
        if payload.input_assessment.cannot_be_determined
        else [],
    )
    assessment.cannot_be_determined = [x for x in assessment.cannot_be_determined if x]

    word_count = len(original_request.split())
    if word_count < min_meaningful_words and not assessment.is_too_short_or_vague:
        assessment.is_too_short_or_vague = True
        assessment.clarity_score = "low"
        if not assessment.cannot_be_determined:
            assessment.cannot_be_determined = [
                "Full project scope and specific deliverables",
                "Target audience and success criteria",
                "Timeline, budget, and technical constraints",
            ]
        warnings.append(
            f"Input is very short ({word_count} words); most project details remain to be confirmed."
        )

    if entity_decoded_quote_count > 0:
        warnings.append(
            f"Decoded HTML entities emitted by the AI in {entity_decoded_quote_count} "
            f"{'quote' if entity_decoded_quote_count == 1 else 'quotes'} before verifying verbatim "
            "against the original request."
        )

    unique_warnings = list(dict.fromkeys(warnings))

    response = AnalyseResponse(
        original_request=original_request,
        model_used=model_used,
        input_assessment=assessment,
        confirmed=confirmed,
        unclear=unclear,
        missing=missing,
        explicitly_rejected=explicitly_rejected,
        project_brief=brief,
        deliverables_checklist=deliverables,
        client_questions=questions,
        validation_warnings=unique_warnings,
        quote_verification=QuoteVerificationStats(
            total_quotes_checked=total_quotes,
            verified_quotes=verified_quotes,
            downgraded_or_removed=downgraded_or_removed,
            adjustments=adjustments,
        ),
    )

    # Centralized final safety pass: decode HTML entities across every AI-generated
    # display field (nested objects, lists, warnings, adjustments) while preserving
    # `original_request` and verified `evidence_quote` slices byte-for-byte.
    return _decode_ai_strings_in_model(
        response,
        skip_fields=frozenset({"original_request", "evidence_quote"}),
    )
