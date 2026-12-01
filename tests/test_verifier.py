"""Tests for the Verifier layer (Stage 5 verification)."""

import pytest

from packages.shared_schemas.schemas import NodeResult
from api.app.verification import Verifier, VerificationCheck, VerificationResult


def test_arithmetic_verification_passes():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="deterministic",
            output={"result": 8, "expression": "2 + 2 * 3"},
        )
    }
    vr_list = v.verify("arithmetic", results)
    assert len(vr_list) == 1
    vr = vr_list[0]
    assert vr.passed is True
    assert vr.node_id == "n1"
    check_names = [c.name for c in vr.checks]
    assert "schema" in check_names
    assert "arithmetic" in check_names


def test_arithmetic_verification_fails_on_wrong_result():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="deterministic",
            output={"result": 99, "expression": "2 + 2 * 3"},
        )
    }
    vr_list = v.verify("arithmetic", results)
    vr = vr_list[0]
    assert vr.passed is False
    arith_check = [c for c in vr.checks if c.name == "arithmetic"][0]
    assert arith_check.passed is False
    assert arith_check.reason is not None


def test_schema_check_model_output():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={"text": "hello world"},
        )
    }
    vr_list = v.verify("general", results)
    vr = vr_list[0]
    assert vr.passed is True
    schema_check = [c for c in vr.checks if c.name == "schema"][0]
    assert schema_check.passed is True


def test_schema_check_missing_text():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={"not_text": "value"},
        )
    }
    vr_list = v.verify("general", results)
    vr = vr_list[0]
    assert vr.passed is False
    schema_check = [c for c in vr.checks if c.name == "schema"][0]
    assert schema_check.passed is False


def test_source_support_check_with_sources():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={
                "text": "Neurons communicate via synapses to transmit signals.",
                "sources": [
                    {"source_id": "s1", "title": "Doc 1", "url": "http://example.com/1"},
                    {"source_id": "s2", "title": "Doc 2", "url": "http://example.com/2"},
                ],
                "passages": [{"snippet": "neurons communicate via synapses"}],
            },
        )
    }
    vr_list = v.verify("document_qa", results)
    vr = vr_list[0]
    assert vr.passed is True
    source_check = [c for c in vr.checks if c.name == "source_support"][0]
    assert source_check.passed is True


def test_source_support_check_missing_fields():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={
                "text": "answer",
                "sources": [{"source_id": "s1"}],  # missing title
            },
        )
    }
    vr_list = v.verify("document_qa", results)
    vr = vr_list[0]
    assert vr.passed is False


def test_document_grounding_check_passes():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={
                "text": "Neurons transmit signals via action potentials at synapses.",
                "passages": [
                    {
                        "snippet": "Neurons transmit signals via electrical impulses called action potentials.",
                        "source_id": "s1",
                    }
                ],
            },
        )
    }
    vr_list = v.verify("document_qa", results)
    vr = vr_list[0]
    grounding_check = [c for c in vr.checks if c.name == "document_grounding"][0]
    assert grounding_check.passed is True


def test_document_grounding_check_fails():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={
                "text": "The meaning of life is 42.",
                "passages": [
                    {
                        "snippet": "Neurons transmit signals via action potentials.",
                        "source_id": "s1",
                    }
                ],
            },
        )
    }
    vr_list = v.verify("document_qa", results)
    vr = vr_list[0]
    grounding_check = [c for c in vr.checks if c.name == "document_grounding"][0]
    assert grounding_check.passed is False


def test_consistency_check_no_conflict():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={"text": "The answer is 42."},
        ),
        "n2": NodeResult(
            node_id="n2",
            status="completed",
            provider="mock",
            output={"text": "The answer is 42."},
        ),
    }
    vr_list = v.verify("general", results)
    vr_n1 = [vr for vr in vr_list if vr.node_id == "n1"][0]
    consistency_check = [c for c in vr_n1.checks if c.name == "consistency"][0]
    assert consistency_check.passed is True


def test_consistency_check_detects_conflict():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="completed",
            provider="mock",
            output={"text": "The capital of France is Paris."},
        ),
        "n2": NodeResult(
            node_id="n2",
            status="completed",
            provider="mock",
            output={"text": "The capital of France is London."},
        ),
    }
    vr_list = v.verify("general", results)
    vr_n1 = [vr for vr in vr_list if vr.node_id == "n1"][0]
    consistency_check = [c for c in vr_n1.checks if c.name == "consistency"][0]
    assert consistency_check.passed is False


def test_skipped_node_not_verified():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="skipped",
            error="dependency failed",
        )
    }
    vr_list = v.verify("general", results)
    assert vr_list == []


def test_failed_node_not_verified():
    v = Verifier()
    results = {
        "n1": NodeResult(
            node_id="n1",
            status="failed",
            error="timeout",
        )
    }
    vr_list = v.verify("general", results)
    assert vr_list == []
