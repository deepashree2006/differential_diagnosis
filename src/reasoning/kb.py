"""Read-only Knowledge Base loader and query interface for MedAgents Bayesian scoring."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jsonschema
import yaml

if TYPE_CHECKING:
    from src.safety.kb_rules import MustNotMissRuleSet
    from src.safety.models import MustNotMissConditionRule

from src.common.errors import SchemaValidationError, SourceUnavailableError
from src.common.models import Concept, PatientContext
from src.reasoning.models import (
    ConditionDefinition,
    FindingGroupDefinition,
    IllnessDayWindow,
    KBLikelihoodRatio,
    KBLocalLabRange,
    KBTestEntry,
    PriorEntry,
    SourceMetadata,
)


def _is_reviewed_approved(reviewed_by: list[str]) -> bool:
    """Return True ONLY when >= 2 named reviewers exist and none contain pending markers."""
    if len(reviewed_by) < 2:
        return False
    for reviewer in reviewed_by:
        upper = reviewer.strip().upper()
        if not upper or "PENDING" in upper or "NEEDS_" in upper or "UNREVIEWED" in upper:
            return False
    return True


def _extract_source_id(notes: str | None) -> str | None:
    if not notes:
        return None
    for part in notes.replace(";", " ").split():
        cleaned = part.strip(",.()")
        if cleaned.startswith("SRC-"):
            return cleaned
    return None


def _normalize_complaint(complaint: str) -> str:
    """Normalize complaint strings into lowercase underscore-separated tokens."""
    return "_".join(
        complaint.strip().lower().replace("-", " ").replace("_", " ").split()
    )


def _opt_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in {"null", "none", "n/a"}:
        return None
    return float(s)


def _opt_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if not s or s in {"null", "none", "n/a"}:
        return None
    if s in {"yes", "true", "1"}:
        return True
    if s in {"no", "false", "0"}:
        return False
    return None


class KnowledgeBase:
    """Strictly read-only medical Knowledge Base loaded from `kb/` or synthetic test fixtures."""

    def __init__(
        self,
        *,
        version: str,
        conditions: list[ConditionDefinition],
        priors: list[PriorEntry],
        likelihood_ratios: list[KBLikelihoodRatio],
        sources: dict[str, SourceMetadata] | None = None,
        finding_groups: list[FindingGroupDefinition] | None = None,
        test_entries: list[KBTestEntry] | None = None,
        local_lab_ranges: list[KBLocalLabRange] | None = None,
        must_not_miss_rules: dict[str, MustNotMissRuleSet] | None = None,
    ) -> None:
        self.version = version
        self._conditions_by_id: dict[str, ConditionDefinition] = {
            c.condition_id: c for c in conditions
        }
        self._conditions_by_code: dict[str, ConditionDefinition] = {
            c.snomed_ct: c for c in conditions
        }
        self._priors = list(priors)
        self._lrs = list(likelihood_ratios)
        self._sources = dict(sources or {})
        self._finding_groups = list(finding_groups or [])
        self._group_by_finding_code: dict[str, str] = {}
        for grp in self._finding_groups:
            for member in grp.member_findings:
                self._group_by_finding_code.setdefault(member.strip(), grp.group_id)
        self._test_entries = list(test_entries or [])
        self._local_lab_ranges = list(local_lab_ranges or [])
        self._lab_ranges_by_code: dict[str, list[KBLocalLabRange]] = {}
        for lr_range in self._local_lab_ranges:
            if lr_range.loinc_num.strip():
                self._lab_ranges_by_code.setdefault(lr_range.loinc_num.strip().lower(), []).append(
                    lr_range
                )
            if lr_range.test_code.strip():
                self._lab_ranges_by_code.setdefault(lr_range.test_code.strip().lower(), []).append(
                    lr_range
                )
        self._must_not_miss_by_alias: dict[str, MustNotMissRuleSet] = {}
        for alias, rule_set in (must_not_miss_rules or {}).items():
            norm_alias = _normalize_complaint(alias)
            if norm_alias:
                self._must_not_miss_by_alias[norm_alias] = rule_set
            if rule_set.presenting_complaint:
                norm_pc = _normalize_complaint(rule_set.presenting_complaint)
                if norm_pc:
                    self._must_not_miss_by_alias.setdefault(norm_pc, rule_set)
        self._lrs_by_finding: dict[tuple[str, str], list[KBLikelihoodRatio]] = {}
        self._combined_lrs_by_group: dict[str, list[KBLikelihoodRatio]] = {}
        for lr in self._lrs:
            if lr.is_group_combined:
                if lr.finding_group:
                    self._combined_lrs_by_group.setdefault(lr.finding_group, []).append(lr)
            else:
                self._lrs_by_finding.setdefault(
                    (lr.finding.system, lr.finding.code), []
                ).append(lr)
                if lr.finding_group:
                    self._group_by_finding_code.setdefault(
                        lr.finding.code.strip(), lr.finding_group
                    )

    @classmethod
    def from_fixtures(
        cls,
        *,
        version: str = "synthetic-test-kb-0.1",
        conditions: list[ConditionDefinition],
        priors: list[PriorEntry],
        likelihood_ratios: list[KBLikelihoodRatio],
        sources: dict[str, SourceMetadata] | None = None,
        local_lab_ranges: list[KBLocalLabRange] | None = None,
        must_not_miss_rules: dict[str, MustNotMissRuleSet] | None = None,
    ) -> KnowledgeBase:
        """Construct an in-memory KnowledgeBase strictly for deterministic synthetic tests."""
        return cls(
            version=version,
            conditions=conditions,
            priors=priors,
            likelihood_ratios=likelihood_ratios,
            sources=sources,
            local_lab_ranges=local_lab_ranges,
            must_not_miss_rules=must_not_miss_rules,
        )

    @classmethod
    def load(
        cls,
        kb_dir: Path | str,
        *,
        schema_path: Path | str | None = None,
        version: str = "kb-0.1",
    ) -> KnowledgeBase:
        """Load real Fever KB YAML/CSV tables read-only with JSON Schema validation."""
        root = Path(kb_dir)
        if not root.exists():
            raise SourceUnavailableError(f"Knowledge base directory not found: {root}")

        resolved_schema = (
            Path(schema_path)
            if schema_path
            else root.parent / "schemas" / "likelihood-ratio.schema.json"
        )
        if not resolved_schema.exists():
            raise SourceUnavailableError(
                f"Required likelihood-ratio schema not found: {resolved_schema}"
            )
        lr_schema = json.loads(resolved_schema.read_text(encoding="utf-8"))

        # 1. Source registry
        sources: dict[str, SourceMetadata] = {}
        reg_path = root / "sources" / "source_registry.csv"
        if reg_path.exists():
            with reg_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    sid = (row.get("source_id") or "").strip()
                    if sid:
                        sources[sid] = SourceMetadata(
                            source_id=sid,
                            title=row.get("title"),
                            citation=f"{row.get('organization_or_authors', '')} ({row.get('publication_year', '')})",
                            doi=row.get("url_or_doi"),
                            population_studied=row.get("population_studied"),
                            verification_status=(row.get("verification_status") or "SOURCE_VERIFIED").strip(),
                            clinically_approved=(row.get("verification_status") or "").strip().upper()
                            == "CLINICALLY_APPROVED",
                        )

        # 2. Study details mapped by lr_id
        study_details: dict[str, dict[str, Any]] = {}
        study_path = root / "evidence" / "lr_study_details.csv"
        if study_path.exists():
            with study_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    lr_id = (row.get("lr_id") or "").strip()
                    if lr_id:
                        study_details[lr_id] = dict(row)

        # 3. Conditions YAML
        conditions: list[ConditionDefinition] = []
        cond_dir = root / "conditions"
        if cond_dir.exists():
            for yaml_file in sorted(cond_dir.glob("*.yaml")):
                doc = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    continue
                ident = doc.get("condition_identification") or {}
                term = ident.get("standard_terminology") or {}
                review_str = str(doc.get("review_status") or "NEEDS_CLINICAL_REVIEW").upper()
                conditions.append(
                    ConditionDefinition(
                        condition_id=str(doc["condition_id"]),
                        name=str(ident.get("condition_name") or yaml_file.stem),
                        snomed_ct=str(term.get("snomed_ct") or doc["condition_id"]),
                        icd10_code=ident.get("icd10_code"),
                        source_ids=list(doc.get("source_ids") or []),
                        clinically_approved=(review_str == "CLINICALLY_APPROVED"),
                    )
                )

        # 4. Likelihood ratios YAML
        lr_entries: list[KBLikelihoodRatio] = []
        lr_path = root / "evidence" / "likelihood_ratios.yaml"
        if lr_path.exists():
            raw_list = yaml.safe_load(lr_path.read_text(encoding="utf-8"))
            if not isinstance(raw_list, list):
                raise SchemaValidationError("likelihood_ratios.yaml must contain a YAML list.")
            for raw_entry in raw_list:
                try:
                    jsonschema.validate(instance=raw_entry, schema=lr_schema)
                except jsonschema.ValidationError as exc:
                    raise SchemaValidationError(
                        f"KB LR entry '{raw_entry.get('id')}' failed schema validation: {exc.message}"
                    ) from exc

                lr_id = str(raw_entry["id"])
                detail = study_details.get(lr_id, {})
                src_block = raw_entry.get("source") or {}
                reviewed_by = [str(r) for r in (raw_entry.get("reviewed_by") or [])]
                source_id = detail.get("source_id") or _extract_source_id(raw_entry.get("notes"))

                vid = raw_entry.get("valid_illness_days")
                illness_window = (
                    IllnessDayWindow.model_validate(vid) if isinstance(vid, dict) else None
                )

                detail_approved = (
                    str(detail.get("review_status") or "").strip().upper() == "CLINICALLY_APPROVED"
                )
                lr_entries.append(
                    KBLikelihoodRatio(
                        id=lr_id,
                        disease=Concept.model_validate(raw_entry["disease"]),
                        finding=Concept.model_validate(raw_entry["finding"]),
                        finding_group=raw_entry.get("finding_group"),
                        is_group_combined=bool(raw_entry.get("is_group_combined", False)),
                        lr_positive=raw_entry.get("lr_positive"),
                        lr_negative=raw_entry.get("lr_negative"),
                        sensitivity=raw_entry.get("sensitivity"),
                        specificity=raw_entry.get("specificity"),
                        valid_illness_days=illness_window,
                        population=str(raw_entry["population"]),
                        source_id=source_id,
                        source_type=str(src_block["type"]),
                        citation=str(src_block["citation"]),
                        doi=src_block.get("doi"),
                        quality=raw_entry["quality"],
                        reviewed_by=reviewed_by,
                        clinically_approved=_is_reviewed_approved(reviewed_by) and detail_approved,
                        version=str(raw_entry.get("version") or version),
                        notes=raw_entry.get("notes"),
                        confidence_intervals=detail.get("confidence_intervals"),
                        geographic_setting=detail.get("geographic_setting"),
                        clinical_setting=detail.get("clinical_setting"),
                        limitations=detail.get("limitations"),
                    )
                )

        # 5. Optional priors.csv (remains absent until clinically approved)
        priors: list[PriorEntry] = []
        priors_path = root / "priors.csv"
        if priors_path.exists():
            with priors_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    raw_p = (row.get("prior") or "").strip()
                    p_val = None if raw_p.lower() in {"", "null", "none"} else float(raw_p)
                    review_ok = (row.get("review_status") or "").strip().upper() == "CLINICALLY_APPROVED"
                    priors.append(
                        PriorEntry(
                            condition_id=str(row.get("condition_id") or row.get("disease_name") or ""),
                            disease_code=row.get("disease_snomed"),
                            complaint=str(row.get("complaint") or "acute_fever"),
                            age_band=str(row.get("age_band") or "adult"),
                            season=str(row.get("season") or "any"),
                            region=str(row.get("region") or "india"),
                            clinical_setting=str(row.get("clinical_setting") or "OPD"),
                            prior=p_val,
                            source_id=str(row.get("source") or "UNKNOWN"),
                            citation=str(row.get("citation") or row.get("source") or ""),
                            clinically_approved=review_ok,
                            version=str(row.get("version") or version),
                        )
                    )

        # 6. Optional finding_groups.yaml
        finding_groups: list[FindingGroupDefinition] = []
        fg_path = root / "finding_groups.yaml"
        if fg_path.exists():
            fg_doc = yaml.safe_load(fg_path.read_text(encoding="utf-8"))
            raw_groups = (
                fg_doc.get("groups", []) if isinstance(fg_doc, dict) else (fg_doc or [])
            )
            for item in raw_groups:
                if isinstance(item, dict):
                    finding_groups.append(FindingGroupDefinition.model_validate(item))

        # 7. Optional tests.csv
        test_entries: list[KBTestEntry] = []
        tests_path = root / "tests.csv"
        if tests_path.exists():
            with tests_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    tcode = (row.get("test_code") or "").strip()
                    if not tcode:
                        continue
                    review_ok = (row.get("review_status") or "").strip().upper() == "CLINICALLY_APPROVED"
                    test_entries.append(
                        KBTestEntry(
                            test_code=tcode,
                            test_name=str(row.get("test_name") or tcode),
                            target_condition_id=str(row.get("target_condition_id") or ""),
                            target_disease=str(row.get("target_disease") or ""),
                            sensitivity=_opt_float(row.get("sensitivity")),
                            specificity=_opt_float(row.get("specificity")),
                            valid_days=(row.get("valid_days") or "").strip() or None,
                            cost_inr=_opt_float(row.get("cost_inr")),
                            invasiveness=(row.get("invasiveness") or "").strip() or None,
                            turnaround_hours=_opt_float(row.get("turnaround_hours")),
                            available_here=_opt_bool(row.get("available_here")),
                            source_id=(row.get("source_id") or "").strip() or None,
                            citation=str(row.get("citation") or ""),
                            clinically_approved=review_ok,
                            version=str(row.get("version") or version),
                        )
                    )

        # 8. Optional local_lab_ranges.csv (strictly preserves nulls & approval status)
        local_lab_ranges: list[KBLocalLabRange] = []
        lab_ranges_path = root / "local_lab_ranges.csv"
        if lab_ranges_path.exists():
            with lab_ranges_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    loinc_num = (row.get("loinc_num") or "").strip()
                    if not loinc_num:
                        continue
                    review_status = (row.get("review_status") or "NEEDS_LOCAL_LAB_CALIBRATION").strip()
                    local_lab_ranges.append(
                        KBLocalLabRange(
                            loinc_num=loinc_num,
                            test_code=(row.get("test_code") or "").strip(),
                            test_name=str(row.get("test_name") or loinc_num),
                            ucum_unit=(row.get("ucum_unit") or "").strip() or None,
                            age_band=(row.get("age_band") or "adult_ge_18").strip(),
                            sex=(row.get("sex") or "any").strip(),
                            ref_low=_opt_float(row.get("ref_low")),
                            ref_high=_opt_float(row.get("ref_high")),
                            critical_low=_opt_float(row.get("critical_low")),
                            critical_high=_opt_float(row.get("critical_high")),
                            source=str(row.get("source") or ""),
                            review_status=review_status,
                            clinically_approved=(review_status.upper() == "CLINICALLY_APPROVED"),
                            version=str(row.get("version") or version),
                            notes=(row.get("notes") or "").strip() or None,
                        )
                    )

        # 9. Optional must_not_miss/*.yaml (reusing MustNotMissRuleSet.load)
        must_not_miss_rules: dict[str, MustNotMissRuleSet] = {}
        mnm_dir = root / "must_not_miss"
        if mnm_dir.exists():
            from src.safety.kb_rules import MustNotMissRuleSet

            for yaml_file in sorted(mnm_dir.glob("*.yaml")):
                rule_set = MustNotMissRuleSet.load(yaml_file)
                must_not_miss_rules[_normalize_complaint(yaml_file.stem)] = rule_set
                if rule_set.presenting_complaint:
                    must_not_miss_rules[_normalize_complaint(rule_set.presenting_complaint)] = (
                        rule_set
                    )

        return cls(
            version=version,
            conditions=conditions,
            priors=priors,
            likelihood_ratios=lr_entries,
            sources=sources,
            finding_groups=finding_groups,
            test_entries=test_entries,
            local_lab_ranges=local_lab_ranges,
            must_not_miss_rules=must_not_miss_rules,
        )

    def list_conditions(self) -> list[ConditionDefinition]:
        """Return all defined conditions in deterministic order."""
        return sorted(self._conditions_by_id.values(), key=lambda c: c.condition_id)

    def get_condition(self, identifier: str) -> ConditionDefinition | None:
        """Lookup a condition by condition_id (e.g. 'cond-dengue') or SNOMED code."""
        if identifier in self._conditions_by_id:
            return self._conditions_by_id[identifier]
        if identifier in self._conditions_by_code:
            return self._conditions_by_code[identifier]
        for cond in self._conditions_by_id.values():
            if cond.name.lower() == identifier.lower():
                return cond
        return None

    def get_prior(
        self,
        condition_identifier: str,
        *,
        context: PatientContext | None = None,
        require_approved: bool = True,
    ) -> tuple[PriorEntry | None, str | None]:
        """Retrieve best matching prior without ever inventing a fallback probability."""
        cond = self.get_condition(condition_identifier)
        target_ids = {condition_identifier}
        if cond is not None:
            target_ids.add(cond.condition_id)
            target_ids.add(cond.snomed_ct)

        candidates = [
            p
            for p in self._priors
            if (p.condition_id in target_ids or (p.disease_code and p.disease_code in target_ids))
        ]
        if not candidates:
            return None, "No prior probability entry exists in KB for this condition."

        approved = [p for p in candidates if p.clinically_approved] if require_approved else candidates
        if require_approved and not approved:
            return None, "Matching prior entry is unreviewed/unapproved (awaiting clinical lead sign-off)."

        ctx = context or PatientContext()

        def _score_match(entry: PriorEntry) -> tuple[int, int, int, int]:
            return (
                int(bool(ctx.presenting_complaint and entry.complaint == ctx.presenting_complaint)),
                int(bool(ctx.season and entry.season == ctx.season)),
                int(bool(ctx.region and entry.region == ctx.region)),
                int(bool(ctx.setting and entry.clinical_setting.upper() == ctx.setting.upper())),
            )

        best = max(approved, key=_score_match)
        if best.prior is None:
            return None, "Matching prior entry contains explicit null prior."
        return best, None

    def find_lrs(
        self,
        condition_identifier: str,
        concept: Concept,
    ) -> list[KBLikelihoodRatio]:
        """Return matching single or component LR entries for `(condition, finding concept)`."""
        cond = self.get_condition(condition_identifier)
        target_codes = {condition_identifier}
        if cond is not None:
            target_codes.add(cond.condition_id)
            target_codes.add(cond.snomed_ct)

        bucket = self._lrs_by_finding.get((concept.system, concept.code))
        if not bucket:
            return []
        matches: list[KBLikelihoodRatio] = []
        cond_lower = cond.name.lower() if cond else None
        for lr in bucket:
            if lr.disease.code in target_codes or (cond_lower and lr.disease.display.lower() == cond_lower):
                matches.append(lr)
        return matches

    def find_combined_group_lr(
        self,
        condition_identifier: str,
        finding_group: str,
    ) -> KBLikelihoodRatio | None:
        """Return an explicit combined-pattern LR entry (`is_group_combined=True`) if present."""
        bucket = self._combined_lrs_by_group.get(finding_group)
        if not bucket:
            return None
        cond = self.get_condition(condition_identifier)
        target_codes = {condition_identifier}
        if cond is not None:
            target_codes.add(cond.condition_id)
            target_codes.add(cond.snomed_ct)

        cond_lower = cond.name.lower() if cond else None
        for lr in bucket:
            if lr.disease.code in target_codes or (cond_lower and lr.disease.display.lower() == cond_lower):
                return lr
        return None

    def group_of(self, finding: Concept | str) -> str | None:
        """Return the correlated finding group ID for a Concept or finding code, if any."""
        code = finding.code if isinstance(finding, Concept) else str(finding)
        return self._group_by_finding_code.get(code.strip())

    def tests(self, disease: str) -> list[KBTestEntry]:
        """Return KB test catalogue entries matching a condition ID, SNOMED code, or disease name."""
        cond = self.get_condition(disease)
        target_ids = {disease.strip().lower()}
        if cond is not None:
            target_ids.add(cond.condition_id.lower())
            target_ids.add(cond.snomed_ct.lower())
            target_ids.add(cond.name.lower())

        return [
            t
            for t in self._test_entries
            if (
                t.target_condition_id.lower() in target_ids
                or t.target_disease.lower() in target_ids
            )
        ]

    def must_not_miss(self, complaint: str) -> list[MustNotMissConditionRule]:
        """Return must-not-miss safety rules matching `complaint` via MustNotMissRuleSet."""
        norm = _normalize_complaint(complaint)
        if not norm:
            return []

        exact = self._must_not_miss_by_alias.get(norm)
        if exact is not None:
            return exact.list_rules()

        query_tokens = set(norm.split("_"))
        matched_rules: list[MustNotMissConditionRule] = []
        seen_rule_ids: set[str] = set()
        seen_rule_sets: set[int] = set()
        for alias, rule_set in self._must_not_miss_by_alias.items():
            if id(rule_set) in seen_rule_sets:
                continue
            alias_tokens = set(alias.split("_"))
            if query_tokens.issubset(alias_tokens):
                seen_rule_sets.add(id(rule_set))
                for rule in rule_set.list_rules():
                    if rule.condition_id not in seen_rule_ids:
                        seen_rule_ids.add(rule.condition_id)
                        matched_rules.append(rule)
        return matched_rules

    def lab_range(
        self,
        code: str,
        *,
        age_years: int | None = None,
        sex: str | None = None,
        require_approved: bool = True,
    ) -> KBLocalLabRange | None:
        """Return matching hospital-specific lab range entry without inventing null bounds."""
        key = code.strip().lower()
        if not key:
            return None
        candidates = self._lab_ranges_by_code.get(key, [])
        if not candidates:
            return None

        filtered: list[KBLocalLabRange] = []
        sex_norm = sex.strip().lower() if sex else None
        for entry in candidates:
            if require_approved and not entry.clinically_approved:
                continue
            entry_sex = entry.sex.strip().lower()
            if entry_sex not in {"any", ""} and sex_norm and entry_sex != sex_norm:
                continue
            if age_years is not None and entry.age_band == "adult_ge_18" and age_years < 18:
                continue
            filtered.append(entry)

        if not filtered:
            return None

        def _score(entry: KBLocalLabRange) -> tuple[int, int]:
            exact_sex = int(bool(sex_norm and entry.sex.strip().lower() == sex_norm))
            has_bounds = int(
                any(
                    v is not None
                    for v in (entry.ref_low, entry.ref_high, entry.critical_low, entry.critical_high)
                )
            )
            return (has_bounds, exact_sex)

        return max(filtered, key=_score)
