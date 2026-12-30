"""Unit tests for BriefReady backend validation, config, and routes.

Runs with Python's built-in unittest:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from google.genai import errors as genai_errors

from backend.config import Settings, is_api_key_configured
from backend.gemini_service import (
    AIProviderError,
    _build_client,
    _extract_retry_delay_seconds,
    _redact_secrets,
    analyse_with_gemini,
)
from backend.main import analyse_project
from backend.schemas import (
    AnalyseRequest,
    GeminiAnalysisPayload,
    GeminiConfirmedItem,
    GeminiDeliverableItem,
    GeminiInputAssessment,
    GeminiMissingItem,
    GeminiProjectBrief,
    GeminiRejectedItem,
    GeminiUnclearItem,
    GeminiClientQuestion,
)
from backend.validator import decode_html_entities, find_verbatim_quote, validate_and_enrich


SAMPLE_REQUEST = (
    "We need a clean, modern website for our dental clinic with an appointment form "
    "and mobile support. We do NOT need a blog. Looking to launch soon."
)


def make_sample_payload() -> GeminiAnalysisPayload:
    return GeminiAnalysisPayload(
        input_assessment=GeminiInputAssessment(
            is_too_short_or_vague=False,
            clarity_score="medium",
            summary="Core website goal and exclusion are stated, but timeline and budget are unresolved.",
            cannot_be_determined=[],
        ),
        confirmed=[
            GeminiConfirmedItem(
                requirement="Appointment form on the website",
                category="Feature",
                evidence_quote="with an appointment form",
            ),
            GeminiConfirmedItem(
                requirement="Invented payment gateway",
                category="Feature",
                evidence_quote="Stripe checkout integration",  # intentionally fake quote
            ),
        ],
        unclear=[
            GeminiUnclearItem(
                statement="Clean, modern aesthetic",
                evidence_quote="clean, modern website",
                explanation="Subjective wording with no brand examples.",
                clarification_needed="Share 2–3 reference websites.",
            ),
            GeminiUnclearItem(
                statement="Launch timing",
                evidence_quote="launch soon",
                explanation="'Soon' is not a concrete date.",
                clarification_needed="Specify target launch date.",
            ),
        ],
        missing=[
            GeminiMissingItem(
                topic="Timeline",
                description="No target launch date is given.",
                impact="Cannot schedule milestones or availability.",
                priority="low",
            ),
            GeminiMissingItem(
                topic="Budget",
                description="No budget range is provided.",
                impact="Determines feasible scope and tooling.",
                priority="high",
            ),
        ],
        explicitly_rejected=[
            GeminiRejectedItem(
                item="Blog section",
                evidence_quote="We do NOT need a blog.",
                notes="Explicitly excluded by the client.",
            ),
            GeminiRejectedItem(
                item="Hallucinated exclusion",
                evidence_quote="No SEO needed",  # intentionally fake quote
                notes="",
            ),
        ],
        project_brief=GeminiProjectBrief(
            project_title="Dental Clinic Website",
            overview="Website for a dental clinic with an appointment form and mobile support.",
            objectives=[],
            target_audience="",
            confirmed_scope=["Appointment form", "Mobile support"],
            out_of_scope=[],
            deliverables_summary=["Website"],
            timeline="",
            budget="",
            constraints_and_preferences=[],
            open_items=["Confirm budget and launch date"],
        ),
        deliverables_checklist=[
            GeminiDeliverableItem(
                item="Responsive website",
                status="confirmed",
                evidence_quote="mobile support",
                notes="",
            ),
            GeminiDeliverableItem(
                item="Logo redesign",
                status="confirmed",
                evidence_quote="full brand identity",  # intentionally fake quote
                notes="Should be downgraded to to_be_confirmed.",
            ),
        ],
        client_questions=[
            GeminiClientQuestion(
                priority="low",
                topic="References",
                question="Are there two sites you like?",
                reason="Clarifies 'clean, modern'.",
            ),
            GeminiClientQuestion(
                priority="high",
                topic="Budget",
                question="What is your target budget range?",
                reason="Aligns scope before quoting.",
            ),
        ],
    )


class TestConfig(unittest.TestCase):
    def test_placeholder_key_is_not_configured(self):
        self.assertFalse(
            is_api_key_configured(Settings(gemini_api_key="your_gemini_api_key_here"))
        )
        self.assertFalse(is_api_key_configured(Settings(gemini_api_key="")))
        self.assertFalse(is_api_key_configured(Settings(gemini_api_key="short")))

    def test_real_looking_key_is_configured(self):
        self.assertTrue(
            is_api_key_configured(
                Settings(gemini_api_key="AIzaSyDummyKeyValueForUnitTestOnly12345")
            )
        )


class TestRequestSchema(unittest.TestCase):
    def test_empty_request_rejected(self):
        with self.assertRaises(ValueError):
            AnalyseRequest(project_request="   ")

    def test_valid_request_trimmed(self):
        req = AnalyseRequest(project_request="  Need a landing page.  ")
        self.assertEqual(req.project_request, "Need a landing page.")


class TestQuoteVerification(unittest.TestCase):
    def test_exact_match_and_wrapping_quotes(self):
        self.assertEqual(
            find_verbatim_quote('"with an appointment form"', SAMPLE_REQUEST),
            "with an appointment form",
        )
        self.assertIsNone(
            find_verbatim_quote("Stripe checkout integration", SAMPLE_REQUEST)
        )

    def test_whitespace_normalization_returns_original_slice(self):
        text = "We need\n  an   appointment form."
        self.assertEqual(
            find_verbatim_quote("an appointment form.", text),
            "an   appointment form.",
        )


class TestValidator(unittest.TestCase):
    def test_downgrades_and_removes_unverified_quotes(self):
        result = validate_and_enrich(
            payload=make_sample_payload(),
            original_request=SAMPLE_REQUEST,
            model_used="gemini-test",
        )

        # Only the verified confirmed item remains confirmed.
        self.assertEqual(len(result.confirmed), 1)
        self.assertEqual(result.confirmed[0].requirement, "Appointment form on the website")
        self.assertTrue(result.confirmed[0].quote_verified)

        # Fake confirmed item was moved to unclear instead of silently trusted.
        self.assertTrue(
            any("Invented payment gateway" in item.statement for item in result.unclear)
        )

        # Only verified explicit rejection remains.
        self.assertEqual(len(result.explicitly_rejected), 1)
        self.assertEqual(result.explicitly_rejected[0].item, "Blog section")

        # Brief out_of_scope matches verified rejections; blank fields say To be confirmed.
        self.assertEqual(result.project_brief.out_of_scope, ["Blog section"])
        self.assertEqual(result.project_brief.budget, "To be confirmed")
        self.assertEqual(result.project_brief.timeline, "To be confirmed")
        self.assertEqual(result.project_brief.target_audience, "To be confirmed")
        self.assertEqual(result.project_brief.objectives, ["To be confirmed"])

        # Unverified confirmed deliverable is downgraded to to_be_confirmed.
        deliv_map = {d.item: d for d in result.deliverables_checklist}
        self.assertEqual(deliv_map["Responsive website"].status, "confirmed")
        self.assertEqual(deliv_map["Logo redesign"].status, "to_be_confirmed")

        # Missing & questions sorted high -> medium -> low.
        self.assertEqual(result.missing[0].priority, "high")
        self.assertEqual(result.client_questions[0].priority, "high")

        # Guardrail stats & warnings recorded.
        self.assertGreaterEqual(result.quote_verification.downgraded_or_removed, 3)
        self.assertGreaterEqual(len(result.validation_warnings), 3)

    def test_short_request_flagged_automatically(self):
        payload = make_sample_payload()
        result = validate_and_enrich(
            payload=payload,
            original_request="Need a website ASAP.",
            model_used="gemini-test",
            min_meaningful_words=12,
        )
        self.assertTrue(result.input_assessment.is_too_short_or_vague)
        self.assertEqual(result.input_assessment.clarity_score, "low")

    def test_html_entities_are_decoded_in_ai_output_without_mutating_original(self):
        original = "We need a clean site with an appointment form & mobile support."
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="medium",
                summary="Client&#x20;wants&#x20;&#x41;&#x52;-free&#x20;clean&#x20;site&#x20;&amp;&#x20;form.",
                cannot_be_determined=["Target&nbsp;audience"],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="&#x41;ppointment&#x20;form&#x20;&amp;&#x20;mobile&#x20;support",
                    category="&#x52;equirement",
                    evidence_quote="with&#x20;an&#x20;appointment&#x20;form",
                ),
            ],
            unclear=[],
            missing=[
                GeminiMissingItem(
                    topic="Budget&amp;#x20;range",
                    description="No&#x20;budget&#x20;mentioned.",
                    impact="Cannot&#x20;quote.",
                    priority="high",
                ),
            ],
            explicitly_rejected=[],
            project_brief=GeminiProjectBrief(
                project_title="&#x41;&#x52;&#x20;Clinic&#x20;Site",
                overview="Clean&#x20;site&#x20;&lt;b&gt;draft&lt;/b&gt;.",
                objectives=["Launch&#x20;site"],
                target_audience="To&#x20;be&#x20;confirmed",
                confirmed_scope=["Appointment&#x20;form"],
                out_of_scope=[],
                deliverables_summary=["Website"],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=[],
                open_items=["Confirm&#x20;budget"],
            ),
            deliverables_checklist=[],
            client_questions=[
                GeminiClientQuestion(
                    priority="high",
                    topic="Budget",
                    question="What&#x20;is&#x20;your&#x20;budget&#x3f;",
                    reason="Clarifies&#x20;scope.",
                ),
            ],
        )

        self.assertEqual(decode_html_entities("&#x41;&#x52;&#x20;test"), "AR test")
        self.assertEqual(decode_html_entities("double&amp;#x20;space"), "double space")

        result = validate_and_enrich(payload, original, "gemini-test")
        self.assertEqual(result.original_request, original)
        self.assertEqual(result.input_assessment.summary, "Client wants AR-free clean site & form.")
        self.assertEqual(result.input_assessment.cannot_be_determined, ["Target audience"])
        self.assertEqual(result.confirmed[0].requirement, "Appointment form & mobile support")
        self.assertEqual(result.confirmed[0].category, "Requirement")
        self.assertEqual(result.confirmed[0].evidence_quote, "with an appointment form")
        self.assertEqual(result.missing[0].topic, "Budget range")
        self.assertEqual(result.project_brief.project_title, "AR Clinic Site")
        # Plain text preserved (frontend renders strictly with textContent, never innerHTML).
        self.assertEqual(result.project_brief.overview, "Clean site <b>draft</b>.")
        self.assertEqual(result.client_questions[0].question, "What is your budget?")
        # Transparently reports that AI emitted HTML entities inside a quote.
        self.assertTrue(any("HTML entities" in w for w in result.validation_warnings))

    def test_tentative_copywriting_and_photography_not_confirmed_deliverables(self):
        original = (
            "We need a home page and contact form. "
            "We're not sure if we need copywriting or photography yet."
        )
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="medium",
                summary="Home page and contact form are stated; content services are undecided.",
                cannot_be_determined=[],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="Home page and contact form",
                    category="Deliverable",
                    evidence_quote="home page and contact form",
                ),
            ],
            unclear=[],
            missing=[],
            explicitly_rejected=[],
            project_brief=GeminiProjectBrief(
                project_title="Business Website",
                overview="Website with home page and contact form.",
                objectives=["Launch website"],
                target_audience="To be confirmed",
                confirmed_scope=["Home page", "Copywriting"],
                out_of_scope=[],
                deliverables_summary=["Home page", "Copywriting", "Photography"],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=[],
                open_items=[],
            ),
            deliverables_checklist=[
                GeminiDeliverableItem(
                    item="Home page",
                    status="confirmed",
                    evidence_quote="home page",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="Copywriting",
                    status="confirmed",
                    evidence_quote="not sure if we need copywriting or photography yet",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="Photography",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="Pending client decision.",
                ),
            ],
            client_questions=[],
        )

        result = validate_and_enrich(payload, original, "gemini-test")
        deliv_map = {d.item: d for d in result.deliverables_checklist}
        self.assertEqual(deliv_map["Home page"].status, "confirmed")
        self.assertEqual(deliv_map["Copywriting"].status, "to_be_confirmed")
        self.assertEqual(deliv_map["Photography"].status, "to_be_confirmed")

        # Never leave pending deliverables inside confirmed brief scope/summary.
        self.assertNotIn("Copywriting", result.project_brief.confirmed_scope)
        self.assertNotIn("Copywriting", result.project_brief.deliverables_summary)
        self.assertNotIn("Photography", result.project_brief.deliverables_summary)
        self.assertTrue(any("Copywriting" in o for o in result.project_brief.open_items))
        self.assertTrue(any("Photography" in o for o in result.project_brief.open_items))

        # Adjustment is logged honestly with no inflated verification count.
        self.assertEqual(result.quote_verification.total_quotes_checked, 3)
        self.assertEqual(result.quote_verification.verified_quotes, 2)
        self.assertEqual(result.quote_verification.downgraded_or_removed, 1)
        self.assertEqual(len(result.quote_verification.adjustments), 1)
        adj = result.quote_verification.adjustments[0]
        self.assertEqual(adj.section, "deliverable")
        self.assertEqual(adj.item, "Copywriting")
        self.assertEqual(adj.action, "downgraded_to_tbc")

    def test_cross_section_consistency_and_ellipsis_mismatch_transparency(self):
        original = "We need a landing page for our workshop. We do not want a blog."
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="medium",
                summary="Landing page requested without a blog.",
                cannot_be_determined=[],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="Workshop landing page",
                    category="Deliverable",
                    evidence_quote="We need a landing page... workshop",  # ellipsis mismatch
                ),
            ],
            unclear=[],
            missing=[
                GeminiMissingItem(
                    topic="Budget",
                    description="No budget stated.",
                    impact="Low detail",
                    priority="low",
                ),
                GeminiMissingItem(
                    topic="budget",
                    description="No budget range stated.",
                    impact="Needed before quoting.",
                    priority="high",
                ),
                GeminiMissingItem(
                    topic="Blog",
                    description="Should not appear because client explicitly rejected it.",
                    impact="Contradiction test.",
                    priority="medium",
                ),
            ],
            explicitly_rejected=[
                GeminiRejectedItem(
                    item="Blog",
                    evidence_quote="We do not want a blog.",
                    notes="Explicitly excluded.",
                ),
            ],
            project_brief=GeminiProjectBrief(
                project_title="Workshop Landing Page",
                overview="Landing page.",
                objectives=["Launch"],
                target_audience="To be confirmed",
                confirmed_scope=["Landing page", "Blog"],
                out_of_scope=[],
                deliverables_summary=["Landing page", "Blog"],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=[],
                open_items=[],
            ),
            deliverables_checklist=[],
            client_questions=[
                GeminiClientQuestion(
                    priority="low",
                    topic="Budget",
                    question="What is your budget?",
                    reason="Clarifies scope.",
                ),
                GeminiClientQuestion(
                    priority="high",
                    topic="Budget",
                    question="What is your budget?",
                    reason="High priority duplicate.",
                ),
            ],
        )

        result = validate_and_enrich(payload, original, "gemini-test")
        # Duplicate missing topic collapsed, keeping higher priority; rejected item excluded.
        self.assertEqual([m.topic for m in result.missing], ["budget"])
        self.assertEqual(result.missing[0].priority, "high")
        # Duplicate question collapsed, keeping higher priority.
        self.assertEqual(len(result.client_questions), 1)
        self.assertEqual(result.client_questions[0].priority, "high")
        # Explicitly rejected item stays strictly out of confirmed scope / summary.
        self.assertEqual(result.project_brief.out_of_scope, ["Blog"])
        self.assertNotIn("Blog", result.project_brief.confirmed_scope)
        self.assertNotIn("Blog", result.project_brief.deliverables_summary)
        # Ellipsis quote mismatch explained honestly in adjustments.
        self.assertEqual(result.quote_verification.total_quotes_checked, 2)
        self.assertEqual(result.quote_verification.verified_quotes, 1)
        self.assertEqual(len(result.quote_verification.adjustments), 1)
        self.assertIn("ellipsis", result.quote_verification.adjustments[0].reason.lower())

    def test_explicitly_rejected_items_never_appear_as_deliverables_or_open_items(self):
        original = (
            "Pine Street Roasters needs a website with a home page, "
            "an about page explaining their roasting story, and a wholesale "
            "inquiry form for local cafes. The site must be mobile-friendly. "
            "A blog and online store/checkout are explicitly excluded from this phase."
        )

        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="high",
                summary="Website requirements and exclusions are specified.",
                cannot_be_determined=[],
            ),
            confirmed=[],
            unclear=[],
            missing=[
                GeminiMissingItem(
                    topic="Blog",
                    description="Blog requirements are not needed.",
                    impact="Should not be treated as pending.",
                    priority="medium",
                ),
                GeminiMissingItem(
                    topic="Online store",
                    description="Store requirements are not needed.",
                    impact="Should not be treated as pending.",
                    priority="medium",
                ),
            ],
            explicitly_rejected=[
                GeminiRejectedItem(
                    item="Blog",
                    evidence_quote="A blog",
                    notes="Explicitly excluded from this phase.",
                ),
                GeminiRejectedItem(
                    item="Online store",
                    evidence_quote="online store/checkout",
                    notes="Explicitly excluded from this phase.",
                ),
            ],
            project_brief=GeminiProjectBrief(
                project_title="Pine Street Roasters Website",
                overview="Website for a specialty coffee roastery.",
                objectives=["Launch website"],
                target_audience="Local cafes",
                confirmed_scope=["Home page", "About page", "Blog"],
                out_of_scope=[],
                deliverables_summary=[
                    "Home page",
                    "About page",
                    "Blog",
                    "Online store / checkout",
                ],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=["Mobile-friendly"],
                open_items=[
                    "Confirm blog requirements",
                    "Decide on online store",
                ],
            ),
            deliverables_checklist=[
                GeminiDeliverableItem(
                    item="Home page",
                    status="confirmed",
                    evidence_quote="a home page",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="About page",
                    status="confirmed",
                    evidence_quote="an about page",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="Wholesale inquiry form",
                    status="confirmed",
                    evidence_quote="a wholesale inquiry form",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="Blog",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="Online store / checkout",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="",
                ),
            ],
            client_questions=[
                GeminiClientQuestion(
                    priority="medium",
                    topic="Blog",
                    question="Do you need a blog?",
                    reason="Should not ask about an explicitly excluded item.",
                ),
                GeminiClientQuestion(
                    priority="medium",
                    topic="Online store",
                    question="Do you need an online store?",
                    reason="Should not ask about an explicitly excluded item.",
                ),
            ],
        )

        result = validate_and_enrich(payload, original, "gemini-test")

        deliverable_names = [
            d.item.lower() for d in result.deliverables_checklist
        ]

        # Explicit exclusions must not appear in the deliverables checklist.
        self.assertFalse(any("blog" in name for name in deliverable_names))
        self.assertFalse(any("online store" in name for name in deliverable_names))

        # They must remain in the explicit exclusions section.
        self.assertEqual(
            [r.item for r in result.explicitly_rejected],
            ["Blog", "Online store"],
        )

        # They must not appear as missing decisions or client questions.
        self.assertFalse(any("blog" in m.topic.lower() for m in result.missing))
        self.assertFalse(any("online store" in m.topic.lower() for m in result.missing))
        self.assertFalse(any("blog" in q.topic.lower() for q in result.client_questions))
        self.assertFalse(any("online store" in q.topic.lower() for q in result.client_questions))

        # They must not appear in pending open items or confirmed scope.
        self.assertFalse(any("blog" in item.lower() for item in result.project_brief.open_items))
        self.assertFalse(any("online store" in item.lower() for item in result.project_brief.open_items))
        self.assertFalse(any("blog" in item.lower() for item in result.project_brief.confirmed_scope))
        self.assertFalse(any("online store" in item.lower() for item in result.project_brief.confirmed_scope))


    def test_decode_html_entities_single_double_triple_uppercase_and_missing_semi(self):
        self.assertEqual(decode_html_entities("&#x20;&#x4D;&#x41;&#x50;"), " MAP")
        self.assertEqual(decode_html_entities("&#X4D;&#X41;&#X50;"), "MAP")
        self.assertEqual(decode_html_entities("&#x20test"), " test")
        self.assertEqual(decode_html_entities("&amp;#x20;&amp;#x4D;&#x41;&#x50;"), " MAP")
        self.assertEqual(decode_html_entities("&amp;amp;#x20;&amp;amp;#x4D;"), " M")
        # Query parameter with `&copy=` must NOT be corrupted into copyright symbol.
        self.assertEqual(
            decode_html_entities("https://example.com?a=1&copy=2"),
            "https://example.com?a=1&copy=2",
        )

    def test_empty_rejection_placeholders_do_not_trigger_false_adjustments(self):
        original = "We need a simple portfolio website with a contact form."
        placeholders = [
            ("None explicitly stated", "None explicitly stated"),
            ("None", ""),
            ("N/A", "N/A"),
            ("No explicit exclusions", "No explicit exclusions stated"),
            ("No requirements were explicitly rejected", ""),
        ]
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="medium",
                summary="Portfolio site requested.",
                cannot_be_determined=[],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="Portfolio website with a contact form",
                    category="Deliverable",
                    evidence_quote="portfolio website with a contact form",
                ),
            ],
            unclear=[],
            missing=[],
            explicitly_rejected=[
                GeminiRejectedItem(item=item, evidence_quote=quote, notes="Empty section.")
                for item, quote in placeholders
            ]
            + [
                GeminiRejectedItem(
                    item="Mobile app",
                    evidence_quote="No mobile app needed",  # genuinely unverified real item
                    notes="",
                )
            ],
            project_brief=GeminiProjectBrief(
                project_title="Portfolio Website",
                overview="Simple portfolio website with a contact form.",
                objectives=["Showcase work"],
                target_audience="To be confirmed",
                confirmed_scope=["Portfolio website", "Contact form"],
                out_of_scope=["None explicitly stated"],
                deliverables_summary=["Portfolio website"],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=[],
                open_items=["Confirm timeline and budget"],
            ),
            deliverables_checklist=[],
            client_questions=[],
        )

        result = validate_and_enrich(payload, original, "gemini-test")
        # None of the placeholder items appear in rejected or adjustments.
        self.assertEqual(result.explicitly_rejected, [])
        self.assertEqual(result.project_brief.out_of_scope, ["None explicitly stated"])
        # Only 2 real quotes checked: 1 confirmed (verified) + 1 real unverified exclusion.
        self.assertEqual(result.quote_verification.total_quotes_checked, 2)
        self.assertEqual(result.quote_verification.verified_quotes, 1)
        self.assertEqual(result.quote_verification.downgraded_or_removed, 1)
        self.assertEqual(len(result.quote_verification.adjustments), 1)
        self.assertEqual(result.quote_verification.adjustments[0].item, "Mobile app")
        self.assertEqual(result.quote_verification.adjustments[0].action, "excluded")

    def test_api_analyse_json_decodes_all_nested_ai_fields_and_preserves_original_request(self):
        try:
            from fastapi.testclient import TestClient
            from backend.main import app
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"TestClient unavailable: {exc}")

        # Original request intentionally contains literal `&#x20;` to prove it is never mutated.
        original = "Need a site with contact form ASAP. Literal token: &#x20;"
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="low",
                summary="Timeline&#x20;says&#x20;&#x4D;&#x41;&#x50;&#x20;ASAP.",
                cannot_be_determined=["Budget&amp;#x20;range"],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="Contact&#x20;form",
                    category="&#x46;eature",
                    evidence_quote="contact form",
                ),
            ],
            unclear=[
                GeminiUnclearItem(
                    statement="ASAP&#x20;timeline",
                    evidence_quote="ASAP",
                    explanation="&#x4D;issing&#x20;&#x41;&#x50;&#x20;exact&#x20;date.",
                    clarification_needed="Share&#x20;target&#x20;&amp;#x4D;&#x41;&#x50;&#x20;date.",
                ),
            ],
            missing=[
                GeminiMissingItem(
                    topic="Budget",
                    description="No&#x20;budget&#x20;given.",
                    impact="Why&#x20;it&#x20;matters:&#x20;&#x4D;&#x41;&#x50;&#x20;scope.",
                    priority="high",
                ),
            ],
            explicitly_rejected=[
                GeminiRejectedItem(
                    item="None explicitly stated",
                    evidence_quote="None explicitly stated",
                    notes="",
                ),
            ],
            project_brief=GeminiProjectBrief(
                project_title="Site&#x20;for&#x20;&#x4D;&#x41;&#x50;",
                overview="Draft&#x20;&lt;script&gt;alert(1)&lt;/script&gt;.",
                objectives=["Launch&#x20;site"],
                target_audience="To&#x20;be&#x20;confirmed",
                confirmed_scope=["Contact&#x20;form"],
                out_of_scope=[],
                deliverables_summary=["Contact&#x20;form"],
                timeline="To&#x20;be&#x20;confirmed",
                budget="To&#x20;be&#x20;confirmed",
                constraints_and_preferences=["Keep&#x20;simple"],
                open_items=["Confirm&#x20;deadline"],
            ),
            deliverables_checklist=[
                GeminiDeliverableItem(
                    item="Contact&#x20;form",
                    status="confirmed",
                    evidence_quote="contact form",
                    notes="Agreed&#x20;item.",
                ),
            ],
            client_questions=[
                GeminiClientQuestion(
                    priority="high",
                    topic="Timeline",
                    question="When&#x20;is&#x20;&#x4D;&#x41;&#x50;&#x20;launch?",
                    reason="Clarifies&#x20;ASAP.",
                ),
            ],
        )

        settings = make_test_settings()
        with patch("backend.main.get_settings", return_value=settings), \
             patch("backend.main.is_api_key_configured", return_value=True), \
             patch("backend.main.analyse_with_gemini", return_value=payload):
            client = TestClient(app)
            resp = client.post("/api/analyse", json={"project_request": original})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        # Original request must remain untouched verbatim.
        self.assertEqual(body["original_request"], original)
        # All AI-generated fields (nested objects, lists, descriptions) must be clean plain text.
        self.assertEqual(body["input_assessment"]["summary"], "Timeline says MAP ASAP.")
        self.assertEqual(body["input_assessment"]["cannot_be_determined"], ["Budget range"])
        self.assertEqual(body["unclear"][0]["explanation"], "Missing AP exact date.")
        self.assertEqual(body["unclear"][0]["clarification_needed"], "Share target MAP date.")
        self.assertEqual(body["missing"][0]["impact"], "Why it matters: MAP scope.")
        self.assertEqual(body["project_brief"]["project_title"], "Site for MAP")
        self.assertEqual(body["project_brief"]["overview"], "Draft <script>alert(1)</script>.")
        self.assertEqual(body["client_questions"][0]["question"], "When is MAP launch?")
        self.assertEqual(body["deliverables_checklist"][0]["notes"], "Agreed item.")

        # No stray HTML entity in any AI-generated field of the API JSON.
        ai_only = {k: v for k, v in body.items() if k not in ("original_request",)}
        self.assertNotIn("&#x", str(ai_only))

        # No false adjustment from "None explicitly stated".
        self.assertEqual(body["explicitly_rejected"], [])
        self.assertEqual(body["quote_verification"]["total_quotes_checked"], 3)
        self.assertEqual(body["quote_verification"]["verified_quotes"], 3)
        self.assertEqual(body["quote_verification"]["downgraded_or_removed"], 0)
        self.assertEqual(body["quote_verification"]["adjustments"], [])

    def test_exact_browser_entity_examples_decoded_in_raw_api_json(self):
        try:
            from fastapi.testclient import TestClient
            from backend.main import app
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"TestClient unavailable: {exc}")

        # Exact examples reported from live browser testing + multi-layer/decimal/missing-semi.
        original = "We need a modern website with examples and a clear budget. Keep literal &#x4D; here."
        payload = GeminiAnalysisPayload.model_validate(
            {
                "input_assessment": {
                    "is_too_short_or_vague": False,
                    "clarity_score": "medium",
                    "summary": "&#32;&#X4D;odern website requested.",
                    "cannot_be_determined": ["&amp;amp;#x20;Budget"],
                },
                "confirmed": [
                    {
                        "requirement": "&#x4D;odern&#x20website",
                        "category": "&#x44;esign",
                        "evidence_quote": "modern website",
                    }
                ],
                "unclear": [
                    {
                        "statement": "Modern website",
                        "evidence_quote": "modern website",
                        "explanation": "&#x20; &#x4D;odern is subjective...",
                        "clarification_needed": "&#x20; &#x45;xamples of websites...",
                    }
                ],
                "missing": [
                    {
                        "topic": "Budget",
                        "description": "&#38;#x4E;o budget provided.",
                        "impact": "&#x20; &#x43;rucial for determining...",
                        "priority": "high",
                    }
                ],
                "explicitly_rejected": [],
                "project_brief": {
                    "project_title": "&#x4D;odern Website",
                    "overview": "&#x20; &#x4D;odern is subjective...",
                    "objectives": ["&#x20; &#x45;xamples of websites..."],
                    "target_audience": "To be confirmed",
                    "confirmed_scope": ["Website"],
                    "out_of_scope": [],
                    "deliverables_summary": ["Website"],
                    "timeline": "To be confirmed",
                    "budget": "To be confirmed",
                    "constraints_and_preferences": ["&#x20; &#x43;rucial for determining..."],
                    "open_items": ["&amp;#x20;&amp;#x43;larify budget"],
                },
                "deliverables_checklist": [
                    {
                        "item": "Website",
                        "status": "confirmed",
                        "evidence_quote": "modern website",
                        "notes": "&#x20; &#x45;xamples needed.",
                    }
                ],
                "client_questions": [
                    {
                        "priority": "high",
                        "topic": "Style",
                        "question": "&#x20; &#x45;xamples of websites you like?",
                        "reason": "&#x20; &#x43;rucial for determining scope.",
                    }
                ],
            }
        )

        settings = make_test_settings()
        with patch("backend.main.get_settings", return_value=settings), \
             patch("backend.main.is_api_key_configured", return_value=True), \
             patch("backend.main.analyse_with_gemini", return_value=payload):
            client = TestClient(app)
            resp = client.post("/api/analyse", json={"project_request": original})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        # Verify exact strings from the live browser report are cleanly decoded & trimmed.
        self.assertEqual(body["unclear"][0]["explanation"], "Modern is subjective...")
        self.assertEqual(body["unclear"][0]["clarification_needed"], "Examples of websites...")
        self.assertEqual(body["missing"][0]["impact"], "Crucial for determining...")
        self.assertEqual(body["missing"][0]["description"], "No budget provided.")
        self.assertEqual(body["input_assessment"]["summary"], "Modern website requested.")
        self.assertEqual(body["input_assessment"]["cannot_be_determined"], ["Budget"])
        self.assertEqual(body["confirmed"][0]["requirement"], "Modern website")
        self.assertEqual(body["project_brief"]["overview"], "Modern is subjective...")
        self.assertEqual(body["project_brief"]["objectives"], ["Examples of websites..."])
        self.assertEqual(body["project_brief"]["open_items"], ["Clarify budget"])
        self.assertEqual(body["deliverables_checklist"][0]["notes"], "Examples needed.")
        self.assertEqual(body["client_questions"][0]["question"], "Examples of websites you like?")
        self.assertEqual(body["client_questions"][0]["reason"], "Crucial for determining scope.")

        # Verify source text is untouched while raw serialized JSON has no AI entities.
        self.assertEqual(body["original_request"], original)
        ai_only = {k: v for k, v in body.items() if k != "original_request"}
        self.assertNotIn("&#", str(ai_only))
        self.assertNotIn("&amp;", str(ai_only))
        self.assertEqual(body["confirmed"][0]["evidence_quote"], "modern website")
        self.assertEqual(body["quote_verification"]["verified_quotes"], 3)
        self.assertEqual(body["quote_verification"]["total_quotes_checked"], 3)

    def test_unrequested_optional_content_media_services_removed(self):
        original = "We need a wholesale inquiry form and an about page for our roastery."
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="medium",
                summary="Wholesale inquiry form and about page requested.",
                cannot_be_determined=[],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="Wholesale inquiry form",
                    category="Feature",
                    evidence_quote="wholesale inquiry form",
                ),
            ],
            unclear=[],
            missing=[],
            explicitly_rejected=[],
            project_brief=GeminiProjectBrief(
                project_title="Roastery Website",
                overview="Website with wholesale inquiry form and about page.",
                objectives=["Launch website"],
                target_audience="Local cafes",
                confirmed_scope=["Wholesale inquiry form", "About page"],
                out_of_scope=[],
                deliverables_summary=["Wholesale inquiry form"],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=[],
                open_items=[],
            ),
            deliverables_checklist=[
                GeminiDeliverableItem(
                    item="Wholesale inquiry form",
                    status="to_be_confirmed",
                    evidence_quote="wholesale inquiry form",
                    notes="Form fields are not specified yet.",
                ),
                GeminiDeliverableItem(
                    item="Copywriting",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="AI guessed optional service.",
                ),
                GeminiDeliverableItem(
                    item="Photography / photo shoot",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="AI guessed optional service.",
                ),
                GeminiDeliverableItem(
                    item="Content creation",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="AI guessed optional service.",
                ),
                GeminiDeliverableItem(
                    item="Content writing",
                    status="confirmed",
                    evidence_quote="about page",
                    notes="Should still be dropped because content writing is not mentioned.",
                ),
            ],
            client_questions=[],
        )

        result = validate_and_enrich(payload, original, "gemini-test")
        names = [d.item for d in result.deliverables_checklist]
        # Genuinely requested deliverable stays in the checklist even when pending.
        self.assertEqual(names, ["Wholesale inquiry form"])
        self.assertEqual(result.deliverables_checklist[0].status, "to_be_confirmed")

    def test_mentioning_one_optional_service_does_not_allow_another(self):
        original = (
            "We need a home page and a wholesale inquiry form. "
            "We are still deciding on photography for the site."
        )
        payload = GeminiAnalysisPayload(
            input_assessment=GeminiInputAssessment(
                is_too_short_or_vague=False,
                clarity_score="medium",
                summary="Home page and form requested; photography is undecided.",
                cannot_be_determined=[],
            ),
            confirmed=[
                GeminiConfirmedItem(
                    requirement="Wholesale inquiry form",
                    category="Feature",
                    evidence_quote="wholesale inquiry form",
                ),
            ],
            unclear=[],
            missing=[],
            explicitly_rejected=[],
            project_brief=GeminiProjectBrief(
                project_title="Business Website",
                overview="Website with home page and wholesale inquiry form.",
                objectives=["Launch website"],
                target_audience="To be confirmed",
                confirmed_scope=["Home page", "Wholesale inquiry form"],
                out_of_scope=[],
                deliverables_summary=["Home page", "Wholesale inquiry form"],
                timeline="To be confirmed",
                budget="To be confirmed",
                constraints_and_preferences=[],
                open_items=[],
            ),
            deliverables_checklist=[
                GeminiDeliverableItem(
                    item="Wholesale inquiry form",
                    status="confirmed",
                    evidence_quote="wholesale inquiry form",
                    notes="",
                ),
                GeminiDeliverableItem(
                    item="Photography",
                    status="to_be_confirmed",
                    evidence_quote="still deciding on photography",
                    notes="Mentioned as undecided.",
                ),
                GeminiDeliverableItem(
                    item="Copywriting",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="Not mentioned in original request.",
                ),
                GeminiDeliverableItem(
                    item="Copywriting & Photography",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="Bundles unmentioned copywriting with mentioned photography.",
                ),
                GeminiDeliverableItem(
                    item="Content writing",
                    status="to_be_confirmed",
                    evidence_quote="",
                    notes="Not mentioned in original request.",
                ),
            ],
            client_questions=[],
        )

        result = validate_and_enrich(payload, original, "gemini-test")
        deliv_map = {d.item: d for d in result.deliverables_checklist}
        self.assertEqual(
            list(deliv_map.keys()),
            ["Wholesale inquiry form", "Photography"],
        )
        self.assertEqual(deliv_map["Wholesale inquiry form"].status, "confirmed")
        self.assertEqual(deliv_map["Photography"].status, "to_be_confirmed")


def make_api_error(
    code: int,
    status: str,
    message: str,
    details: list[dict] | None = None,
    headers: dict[str, str] | None = None,
) -> genai_errors.APIError:
    error_body: dict = {
        "error": {
            "code": code,
            "status": status,
            "message": message,
        }
    }
    if details is not None:
        error_body["error"]["details"] = details
    fake_response = SimpleNamespace(headers=headers) if headers is not None else None
    return genai_errors.APIError(code, error_body, response=fake_response)


def make_test_settings() -> Settings:
    return Settings(
        gemini_api_key="AIzaSyDummyKeyValueForUnitTestOnly12345",
        gemini_model="gemini-3.5-flash-lite",
        gemini_max_attempts=3,
        gemini_retry_base_delay=1.0,
        gemini_retry_max_delay=8.0,
        gemini_retry_jitter=0.5,
        gemini_max_rate_limit_wait=15.0,
    )


class TestGeminiRetryHandling(unittest.TestCase):
    def _mock_client(self, side_effects):
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = side_effects
        return fake_client

    def test_sdk_internal_retries_are_disabled(self):
        with patch("backend.gemini_service.genai.Client") as mock_ctor:
            _build_client("AIzaSyDummyKeyValueForUnitTestOnly12345")
            mock_ctor.assert_called_once()
            http_options = mock_ctor.call_args.kwargs["http_options"]
            self.assertEqual(http_options.retry_options.attempts, 1)

    def test_successful_first_attempt(self):
        payload = make_sample_payload()
        fake_client = self._mock_client([SimpleNamespace(parsed=payload)])

        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            result = analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertIs(result, payload)
        self.assertEqual(fake_client.models.generate_content.call_count, 1)
        mock_sleep.assert_not_called()

    def test_first_attempt_503_second_attempt_succeeds(self):
        payload = make_sample_payload()
        err_503 = make_api_error(
            503,
            "UNAVAILABLE",
            "This model is currently experiencing high demand. Spikes in demand are usually temporary.",
        )
        fake_client = self._mock_client([err_503, SimpleNamespace(parsed=payload)])

        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.random.uniform", return_value=0.25), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            result = analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertIs(result, payload)
        self.assertEqual(fake_client.models.generate_content.call_count, 2)
        mock_sleep.assert_called_once_with(1.25)

    def test_all_three_attempts_return_503(self):
        err_503 = make_api_error(
            503,
            "UNAVAILABLE",
            "This model is currently experiencing high demand.",
        )
        fake_client = self._mock_client([err_503, err_503, err_503])

        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.random.uniform", return_value=0.1), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            with self.assertRaises(AIProviderError) as ctx:
                analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.error_code, "AI_TEMPORARILY_UNAVAILABLE")
        self.assertEqual(ctx.exception.attempts_made, 3)
        self.assertEqual(fake_client.models.generate_content.call_count, 3)
        # Exponential backoff: 1.0 + 0.1, then 2.0 + 0.1.
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [1.1, 2.1])

    def test_504_and_transient_network_errors_retry(self):
        payload = make_sample_payload()
        err_504 = make_api_error(504, "DEADLINE_EXCEEDED", "Gateway timeout")
        fake_client = self._mock_client([err_504, ConnectionError("reset"), SimpleNamespace(parsed=payload)])

        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.random.uniform", return_value=0.0), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            result = analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertIs(result, payload)
        self.assertEqual(fake_client.models.generate_content.call_count, 3)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [1.0, 2.0])

    def test_permanent_api_errors_do_not_retry(self):
        cases = [
            (400, "INVALID_ARGUMENT", "Bad request", "AI_INVALID_REQUEST"),
            (401, "UNAUTHENTICATED", "API key invalid", "AI_AUTH_ERROR"),
            (403, "PERMISSION_DENIED", "Permission denied", "AI_AUTH_ERROR"),
            (404, "NOT_FOUND", "Model not found", "AI_MODEL_NOT_FOUND"),
        ]
        for code, grpc_status, msg, expected_error_code in cases:
            with self.subTest(code=code):
                err = make_api_error(code, grpc_status, msg)
                fake_client = self._mock_client([err])

                with patch("backend.gemini_service._build_client", return_value=fake_client), \
                     patch("backend.gemini_service.time.sleep") as mock_sleep:
                    with self.assertRaises(AIProviderError) as ctx:
                        analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

                self.assertEqual(ctx.exception.status_code, 502)
                self.assertEqual(ctx.exception.error_code, expected_error_code)
                self.assertEqual(ctx.exception.attempts_made, 1)
                self.assertEqual(fake_client.models.generate_content.call_count, 1)
                mock_sleep.assert_not_called()

    def test_rate_limit_respects_retry_info_and_succeeds(self):
        payload = make_sample_payload()
        err_429 = make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Rate limit hit",
            details=[
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "3s",
                }
            ],
        )
        fake_client = self._mock_client([err_429, SimpleNamespace(parsed=payload)])

        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.random.uniform", return_value=0.2), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            result = analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertIs(result, payload)
        self.assertEqual(fake_client.models.generate_content.call_count, 2)
        mock_sleep.assert_called_once_with(3.2)

    def test_rate_limit_respects_retry_after_header(self):
        err_429 = make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Too many requests",
            headers={"Retry-After": "2"},
        )
        self.assertEqual(_extract_retry_delay_seconds(err_429), 2.0)

        fake_client = self._mock_client([err_429, err_429, err_429])
        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.random.uniform", return_value=0.0), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            with self.assertRaises(AIProviderError) as ctx:
                analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.error_code, "AI_RATE_LIMITED")
        self.assertEqual(ctx.exception.retry_after_seconds, 2)
        self.assertEqual(ctx.exception.attempts_made, 3)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [2.0, 2.0])

    def test_rate_limit_long_delay_fails_fast(self):
        err_429 = make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Too many requests",
            details=[
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "45s",
                }
            ],
        )
        fake_client = self._mock_client([err_429])
        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            with self.assertRaises(AIProviderError) as ctx:
                analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.error_code, "AI_RATE_LIMITED")
        self.assertEqual(ctx.exception.retry_after_seconds, 45)
        self.assertEqual(ctx.exception.attempts_made, 1)
        self.assertEqual(fake_client.models.generate_content.call_count, 1)
        mock_sleep.assert_not_called()

    def test_rate_limit_hard_quota_fails_fast(self):
        err_429 = make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "You exceeded your current quota, please check your plan and billing details.",
        )
        fake_client = self._mock_client([err_429])
        with patch("backend.gemini_service._build_client", return_value=fake_client), \
             patch("backend.gemini_service.time.sleep") as mock_sleep:
            with self.assertRaises(AIProviderError) as ctx:
                analyse_with_gemini(SAMPLE_REQUEST, make_test_settings())

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.error_code, "AI_RATE_LIMITED")
        self.assertEqual(fake_client.models.generate_content.call_count, 1)
        mock_sleep.assert_not_called()

    def test_secret_redaction_strips_api_key(self):
        secret = "AIzaSySecretKeyShouldNeverLeak987654"
        raw = f"Request failed for {secret} at https://example.com?key={secret}&foo=bar"
        sanitized = _redact_secrets(raw, secret)
        self.assertNotIn(secret, sanitized)
        self.assertIn("[REDACTED]", sanitized)


class TestFastAPIRoutes(unittest.TestCase):
    def test_analyse_route_returns_503_for_temporary_overload(self):
        settings = make_test_settings()
        overload_error = AIProviderError(
            "Gemini is temporarily unavailable due to high demand.",
            status_code=503,
            error_code="AI_TEMPORARILY_UNAVAILABLE",
            attempts_made=3,
        )
        with patch("backend.main.get_settings", return_value=settings), \
             patch("backend.main.is_api_key_configured", return_value=True), \
             patch("backend.main.analyse_with_gemini", side_effect=overload_error):
            with self.assertRaises(HTTPException) as ctx:
                analyse_project(AnalyseRequest(project_request=SAMPLE_REQUEST))

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.detail["error_code"], "AI_TEMPORARILY_UNAVAILABLE")

    def test_analyse_route_returns_429_and_retry_after_header(self):
        settings = make_test_settings()
        rate_error = AIProviderError(
            "Gemini rate limit reached.",
            status_code=429,
            error_code="AI_RATE_LIMITED",
            retry_after_seconds=12,
            attempts_made=3,
        )
        with patch("backend.main.get_settings", return_value=settings), \
             patch("backend.main.is_api_key_configured", return_value=True), \
             patch("backend.main.analyse_with_gemini", side_effect=rate_error):
            with self.assertRaises(HTTPException) as ctx:
                analyse_project(AnalyseRequest(project_request=SAMPLE_REQUEST))

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.detail["error_code"], "AI_RATE_LIMITED")
        self.assertEqual(ctx.exception.detail["retry_after_seconds"], 12)
        self.assertEqual(ctx.exception.headers["Retry-After"], "12")

    def test_health_and_unconfigured_analyse(self):
        try:
            from fastapi.testclient import TestClient
            from backend.main import app
        except Exception as exc:  # pragma: no cover - optional httpx dependency
            self.skipTest(f"TestClient unavailable: {exc}")

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            client = TestClient(app)
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            body = health.json()
            self.assertFalse(body["ai_configured"])
            self.assertEqual(body["app"], "BriefReady")

            analyse = client.post(
                "/api/analyse",
                json={"project_request": SAMPLE_REQUEST},
            )
            self.assertEqual(analyse.status_code, 503)
            self.assertEqual(analyse.json()["error_code"], "API_KEY_NOT_CONFIGURED")


if __name__ == "__main__":
    unittest.main()
