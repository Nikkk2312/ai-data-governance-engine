"""Compliance documentation generator — SOC 2, ISO 27001, privacy policy frameworks."""

from __future__ import annotations

from datetime import datetime


class ComplianceDocGenerator:
    """Generates compliance documentation and policy templates."""

    def __init__(self):
        self.generated_docs: list[dict] = []

    def generate_privacy_policy(self, company_name: str, data_types: list[str] = None,
                                jurisdictions: list[str] = None) -> dict:
        """Generate a privacy policy framework."""
        data_types = data_types or ["email", "name", "company", "phone", "ip_address"]
        jurisdictions = jurisdictions or ["GDPR", "CCPA"]

        sections = [
            {
                "title": "Data Collection",
                "content": f"{company_name} collects the following data types: {', '.join(data_types)}. "
                           f"Data is collected through forms, API integrations, and third-party enrichment providers.",
            },
            {
                "title": "Legal Basis for Processing",
                "content": "We process personal data under the following legal bases: "
                           "legitimate interest (B2B contact enrichment), consent (form submissions), "
                           "and contractual necessity (service delivery).",
            },
            {
                "title": "Data Retention",
                "content": "Personal data is retained for the duration of the business relationship "
                           "plus applicable statutory retention periods. Enrichment data is refreshed "
                           "periodically and stale records are flagged for review.",
            },
            {
                "title": "Data Subject Rights",
                "content": "Data subjects have the right to: access their data (DSAR), "
                           "request deletion (right to erasure), rectify inaccurate data, "
                           "restrict processing, and data portability.",
            },
            {
                "title": "International Transfers",
                "content": "Data may be transferred internationally with appropriate safeguards "
                           "including Standard Contractual Clauses (SCCs) and adequacy decisions.",
            },
            {
                "title": "Security Measures",
                "content": "We implement encryption at rest and in transit, role-based access controls, "
                           "audit logging, and regular security assessments.",
            },
        ]

        if "GDPR" in jurisdictions:
            sections.append({
                "title": "GDPR-Specific Provisions",
                "content": "EU/EEA data subjects: DPO contact available upon request. "
                           "Processing register maintained per Article 30. "
                           "Data Protection Impact Assessments conducted for high-risk processing.",
            })

        if "CCPA" in jurisdictions:
            sections.append({
                "title": "CCPA-Specific Provisions",
                "content": "California residents: Right to know, right to delete, right to opt-out "
                           "of sale/sharing. We do not sell personal information. "
                           "Authorized agent requests accepted with verification.",
            })

        doc = {
            "type": "privacy_policy",
            "company": company_name,
            "sections": sections,
            "jurisdictions": jurisdictions,
            "data_types_covered": data_types,
            "generated_at": datetime.now().isoformat(),
            "version": "1.0",
        }
        self.generated_docs.append(doc)
        return doc

    def generate_data_processing_agreement(self, controller: str, processor: str) -> dict:
        """Generate DPA template."""
        sections = [
            {"title": "Subject Matter and Duration",
             "content": f"This DPA governs the processing of personal data by {processor} "
                        f"on behalf of {controller} for the duration of the service agreement."},
            {"title": "Nature and Purpose of Processing",
             "content": "Processing includes: storage, enrichment, deduplication, verification, "
                        "and analytics of business contact data for sales and marketing purposes."},
            {"title": "Types of Personal Data",
             "content": "Business contact data: names, email addresses, phone numbers, "
                        "job titles, company information, IP addresses, and behavioral data."},
            {"title": "Categories of Data Subjects",
             "content": "Business professionals whose contact information is processed "
                        "for B2B sales and marketing purposes."},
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
             "content": "Encryption, access controls, monitoring, incident response, "
                        "regular testing, and staff training."},
        ]

        doc = {
            "type": "data_processing_agreement",
            "controller": controller,
            "processor": processor,
            "sections": sections,
            "generated_at": datetime.now().isoformat(),
        }
        self.generated_docs.append(doc)
        return doc

    def generate_security_controls(self) -> dict:
        """Generate SOC 2 / ISO 27001 control documentation."""
        controls = [
            {"id": "AC-1", "category": "Access Control",
             "control": "Role-based access control (RBAC) with least privilege principle",
             "implementation": "RBAC module with granular permissions per user/role"},
            {"id": "AC-2", "category": "Access Control",
             "control": "API key management with rate limiting",
             "implementation": "API key rotation, per-key rate limits, usage monitoring"},
            {"id": "AU-1", "category": "Audit & Accountability",
             "control": "Complete audit trail of all data access and modifications",
             "implementation": "Immutable audit log with timestamp, user, action, affected records"},
            {"id": "AU-2", "category": "Audit & Accountability",
             "control": "PII access logging for compliance reporting",
             "implementation": "Compliance audit trail tracking who accessed what PII, when"},
            {"id": "CM-1", "category": "Configuration Management",
             "control": "Data contract enforcement",
             "implementation": "Schema validation, data quality contracts, drift detection"},
            {"id": "DP-1", "category": "Data Protection",
             "control": "PII detection and classification",
             "implementation": "Automated PII column detection, sensitivity classification"},
            {"id": "DP-2", "category": "Data Protection",
             "control": "Data masking and column hashing",
             "implementation": "Column-level hashing, PII masking for non-production use"},
            {"id": "DP-3", "category": "Data Protection",
             "control": "Right to deletion across all systems",
             "implementation": "Automated deletion propagation with verification"},
            {"id": "DP-4", "category": "Data Protection",
             "control": "Data retention policy enforcement",
             "implementation": "Configurable retention periods, automated purge scheduling"},
            {"id": "IR-1", "category": "Incident Response",
             "control": "Data quality anomaly detection and alerting",
             "implementation": "Statistical anomaly detection, drift alerts, volume monitoring"},
            {"id": "SC-1", "category": "System Communications",
             "control": "Consent management integration",
             "implementation": "Consent tracking per purpose, preference center support"},
            {"id": "SC-2", "category": "System Communications",
             "control": "Jurisdiction-based data handling",
             "implementation": "Per-country processing rules, transfer safeguards"},
        ]

        doc = {
            "type": "security_controls",
            "framework": "SOC 2 Type II / ISO 27001 mapped",
            "controls": controls,
            "total_controls": len(controls),
            "categories": list(set(c["category"] for c in controls)),
            "generated_at": datetime.now().isoformat(),
        }
        self.generated_docs.append(doc)
        return doc

    def get_docs(self) -> list[dict]:
        return self.generated_docs

    def get_stats(self) -> dict:
        return {
            "total_documents_generated": len(self.generated_docs),
            "document_types": list(set(d["type"] for d in self.generated_docs)),
        }
