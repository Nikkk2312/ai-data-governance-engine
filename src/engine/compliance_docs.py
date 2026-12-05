"""Compliance document templates: starting drafts to fill in and review.

Three drafts are built: a privacy policy outline, a data processing
agreement outline and a checklist of security controls. The text is a fixed
template with the names that are passed in. It does not describe what any
organisation really does, it is not legal advice, and it has not been
checked against SOC 2, ISO 27001, GDPR or CCPA. Every document carries
``"simulated": True`` and a ``"note"`` that says so.
"""

from __future__ import annotations

from datetime import datetime

TEMPLATE_NOTE = (
    "Template text only. It is not legal advice and it does not describe what your organisation "
    "really does. Check and rewrite every statement before use."
)

CONTROLS_NOTE = (
    "A checklist of controls to consider. No control here has been assessed or shown to be in "
    "place, and the list is not mapped to or checked against SOC 2 or ISO 27001."
)


def _unique(values) -> list:
    """Each value once, in the order first seen."""
    seen = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


class ComplianceDocGenerator:
    """Builds draft compliance documents from fixed templates."""

    def __init__(self):
        self.generated_docs: list[dict] = []

    def generate_privacy_policy(self, company_name: str, data_types: list[str] = None,
                                jurisdictions: list[str] = None) -> dict:
        """Build a privacy policy outline (a draft template, not a finished policy).

        Each section is a prompt for what the policy has to state. Nothing in
        it is a statement of fact about the company.
        """
        data_types_given = bool(data_types)
        data_types = [str(d) for d in (data_types or ["email", "name", "company", "phone", "ip_address"])]
        jurisdictions = [str(j) for j in (jurisdictions or ["GDPR", "CCPA"])]

        listed = ", ".join(data_types)
        source = "the data types given" if data_types_given else "a default list, replace it with your own"
        sections = [
            {
                "title": "Data Collection",
                "content": f"State which data {company_name} collects. Draft list ({source}): {listed}. "
                           "State how each type is collected, for example forms, API integrations "
                           "or enrichment providers.",
            },
            {
                "title": "Legal Basis for Processing",
                "content": "State the legal basis for each purpose. Common bases are consent, "
                           "legitimate interest and contractual necessity. Record why each one applies.",
            },
            {
                "title": "Data Retention",
                "content": "State how long each data type is kept and what happens when the period ends.",
            },
            {
                "title": "Data Subject Rights",
                "content": "Explain how a person can ask to: access their data (DSAR), "
                           "have it deleted (right to erasure), correct it, "
                           "restrict processing, and receive it in a portable format.",
            },
            {
                "title": "International Transfers",
                "content": "State whether data leaves the country or region it was collected in, and "
                           "which safeguard applies, for example Standard Contractual Clauses (SCCs) "
                           "or an adequacy decision.",
            },
            {
                "title": "Security Measures",
                "content": "Describe the security measures that are really in place, for example "
                           "encryption, access controls, audit logging and security reviews. "
                           "List only what you can show.",
            },
        ]

        if "GDPR" in jurisdictions:
            sections.append({
                "title": "GDPR-Specific Provisions",
                "content": "For EU/EEA data subjects, state: how to reach the data protection contact, "
                           "whether a processing register is kept (Article 30), and whether "
                           "Data Protection Impact Assessments are done for high-risk processing.",
            })

        if "CCPA" in jurisdictions:
            sections.append({
                "title": "CCPA-Specific Provisions",
                "content": "For California residents, explain the right to know, the right to delete "
                           "and the right to opt out of sale or sharing. State whether personal "
                           "information is sold or shared, and how authorized agent requests are verified.",
            })

        for section in sections:
            section["needs_review"] = True

        doc = {
            "type": "privacy_policy",
            "company": company_name,
            "sections": sections,
            "jurisdictions": jurisdictions,
            "data_types_covered": data_types,
            "generated_at": datetime.now().isoformat(),
            "version": "1.0",
            "status": "draft_template",
            "simulated": True,
            "note": TEMPLATE_NOTE,
        }
        self.generated_docs.append(doc)
        return doc

    def generate_data_processing_agreement(self, controller: str, processor: str) -> dict:
        """Build a data processing agreement outline (a draft template for legal review)."""
        sections = [
            {"title": "Subject Matter and Duration",
             "content": f"This DPA governs the processing of personal data by {processor} "
                        f"on behalf of {controller} for the duration of the main agreement."},
            {"title": "Nature and Purpose of Processing",
             "content": "List the processing that is really done, for example storage, enrichment, "
                        "deduplication, verification and analytics of business contact data, "
                        "and the purpose of each."},
            {"title": "Types of Personal Data",
             "content": "List the data types that are really processed, for example names, "
                        "email addresses, phone numbers, job titles and company information."},
            {"title": "Categories of Data Subjects",
             "content": "List whose data is processed, for example business contacts."},
            {"title": "Processor Obligations",
             "content": "Process only on documented instructions. Ensure confidentiality. "
                        "Implement appropriate security measures. Assist with DSARs. "
                        "Delete or return data on termination. Allow audits."},
            {"title": "Sub-processors",
             "content": "Prior written consent required for sub-processors. "
                        "Maintain list of approved sub-processors. "
                        "Flow-down of equivalent data protection obligations."},
            {"title": "International Transfers",
             "content": "SCCs or other appropriate safeguards for transfers outside EEA/UK."},
            {"title": "Security Measures",
             "content": "List the measures both parties agree to, for example encryption, "
                        "access controls, monitoring, incident response, testing and staff training."},
        ]
        for section in sections:
            section["needs_review"] = True

        doc = {
            "type": "data_processing_agreement",
            "controller": controller,
            "processor": processor,
            "sections": sections,
            "generated_at": datetime.now().isoformat(),
            "status": "draft_template",
            "simulated": True,
            "note": TEMPLATE_NOTE,
        }
        self.generated_docs.append(doc)
        return doc

    def generate_security_controls(self) -> dict:
        """Build a checklist of security controls to consider.

        The list is fixed. No control is assessed, none is stated as being
        in place, and the list is not mapped to SOC 2 or ISO 27001. Each
        "implementation" field says what would have to be shown. The ids
        are local labels for this list.
        """
        controls = [
            {"id": "AC-1", "category": "Access Control",
             "control": "Role-based access control (RBAC) with least privilege principle",
             "implementation": "To show: who has which role, and that each role has only the access it needs"},
            {"id": "AC-2", "category": "Access Control",
             "control": "API key management with rate limiting",
             "implementation": "To show: how keys are issued, rotated and limited, and who reviews their use"},
            {"id": "AU-1", "category": "Audit & Accountability",
             "control": "Complete audit trail of all data access and modifications",
             "implementation": "To show: where the log is kept, what it records, and that it cannot be edited"},
            {"id": "AU-2", "category": "Audit & Accountability",
             "control": "PII access logging for compliance reporting",
             "implementation": "To show: a record of who accessed which personal data and when"},
            {"id": "CM-1", "category": "Configuration Management",
             "control": "Data contract enforcement",
             "implementation": "To show: the schema and quality checks that run, and what happens when one fails"},
            {"id": "DP-1", "category": "Data Protection",
             "control": "PII detection and classification",
             "implementation": "To show: how personal data columns are found and labelled"},
            {"id": "DP-2", "category": "Data Protection",
             "control": "Data masking and column hashing",
             "implementation": "To show: which columns are masked or hashed, and where the unmasked data lives"},
            {"id": "DP-3", "category": "Data Protection",
             "control": "Right to deletion across all systems",
             "implementation": "To show: that a deletion request reaches every system and copy that holds the data"},
            {"id": "DP-4", "category": "Data Protection",
             "control": "Data retention policy enforcement",
             "implementation": "To show: the retention period per data type and how expired data is removed"},
            {"id": "IR-1", "category": "Incident Response",
             "control": "Data quality anomaly detection and alerting",
             "implementation": "To show: which checks raise an alert, and who acts on it"},
            {"id": "SC-1", "category": "System Communications",
             "control": "Consent management integration",
             "implementation": "To show: where consent is recorded and that it is checked before contact"},
            {"id": "SC-2", "category": "System Communications",
             "control": "Jurisdiction-based data handling",
             "implementation": "To show: the rules applied per country and the safeguards for transfers"},
        ]
        for control in controls:
            control["status"] = "not_assessed"

        doc = {
            "type": "security_controls",
            "framework": "General control checklist (not mapped to SOC 2 or ISO 27001)",
            "controls": controls,
            "total_controls": len(controls),
            "categories": _unique(c["category"] for c in controls),
            "generated_at": datetime.now().isoformat(),
            "status": "draft_template",
            "simulated": True,
            "note": CONTROLS_NOTE,
        }
        self.generated_docs.append(doc)
        return doc

    def get_docs(self) -> list[dict]:
        return self.generated_docs

    def get_stats(self) -> dict:
        return {
            "total_documents_generated": len(self.generated_docs),
            "document_types": _unique(d["type"] for d in self.generated_docs),
        }
