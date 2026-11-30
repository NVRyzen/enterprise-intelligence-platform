from eip.guardrails.citations import quote_supported, validate_citations
from eip.guardrails.hallucination import lexical_faithfulness
from eip.guardrails.output import apply_output_guardrails
from eip.security.principal import Clearance
from tests.conftest import make_principal

SOURCES = {"D1": "Passwords must be at least 14 characters long and must not be reused."}


def test_valid_citation():
    r = validate_citations(
        "Passwords need 14+ characters [1].",
        [{"marker": 1, "source_id": "D1", "quote": "at least 14 characters long"}],
        SOURCES,
    )
    assert r.ok and r.accuracy == 1.0


def test_invalid_citations_detected():
    r = validate_citations(
        "Claim [1]. Other [2]. Third [3].",
        [
            {"marker": 1, "source_id": "D9", "quote": "anything"},
            {"marker": 2, "source_id": "D1", "quote": "passwords must be 30 characters"},
        ],
        SOURCES,
    )
    assert r.valid == 0 and r.dangling_markers == [3] and r.accuracy == 0.0


def test_fuzzy_quote_tolerates_whitespace_and_minor_edits():
    assert quote_supported("Passwords must be at least 14  characters", SOURCES["D1"])
    assert not quote_supported("Usernames must be at least 99 symbols", SOURCES["D1"])


def test_lexical_faithfulness_flags_unsupported_sentence():
    res = lexical_faithfulness(
        "Passwords must be at least 14 characters. Quantum unicorns govern payroll schedules.",
        SOURCES,
    )
    assert res.score == 0.5 and len(res.unsupported) == 1


def test_output_pii_redaction_depends_on_permission():
    text = "Contact jane.doe@acme.example"
    viewer = make_principal(roles=["viewer"], clearance=Clearance.INTERNAL)
    out, report = apply_output_guardrails(viewer, text)
    assert "jane.doe" not in out and report["pii_redacted"] == {"email": 1}
    out, _ = apply_output_guardrails(make_principal(roles=["compliance"]), text)
    assert "jane.doe" in out
