"""MedAgents Evidence Verification Engine (P1-4)."""

from src.verifiers.base import VerdictSchemaValidator, Verifier
from src.verifiers.consistency_checker import ConsistencyAndProvenanceChecker
from src.verifiers.engine import EvidenceVerificationEngine
from src.verifiers.kb_link_checker import KBLinkChecker
from src.verifiers.lab_interpreter import LabInterpreterVerifier
from src.verifiers.mnm_status_verifier import MNMStatusVerifier
from src.verifiers.models import (
    Citation,
    Claim,
    ClaimType,
    EvidenceVerificationOutcome,
    EvidenceVerificationReport,
    FindingVerificationRecord,
    UnverifiableReason,
    Verdict,
    VerdictResult,
)
from src.verifiers.optional_llm_judge import CitationJudgeBackend, OptionalCitationJudge

__all__ = [
    "Citation",
    "CitationJudgeBackend",
    "Claim",
    "ClaimType",
    "ConsistencyAndProvenanceChecker",
    "EvidenceVerificationEngine",
    "EvidenceVerificationOutcome",
    "EvidenceVerificationReport",
    "FindingVerificationRecord",
    "KBLinkChecker",
    "LabInterpreterVerifier",
    "MNMStatusVerifier",
    "OptionalCitationJudge",
    "UnverifiableReason",
    "Verdict",
    "VerdictResult",
    "VerdictSchemaValidator",
    "Verifier",
]
