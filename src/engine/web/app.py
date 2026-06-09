"""FastAPI web application — the interactive platform UI."""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine.ingest import load_file, profile_dataset
from engine.normalize import normalize_dataframe
from engine.dedupe import deduplicate, lead_to_account_match
from engine.scoring import score_dataset
from engine.validate import validate_dataframe, check_dmarc_spf_dkim
from engine.enrich import enrich_dataframe
from engine.llm import classify_titles_batch
from engine.monitor import detect_stale_records, generate_decay_report
from engine.audit import AuditLog
from engine.compliance import apply_compliance, mask_column, detect_pii_columns
from engine.icp import score_icp_dataframe
from engine.health import compute_health_score
from engine.rules import run_validation_rules
from engine.phone import normalize_phones_in_dataframe
from engine.segment import evaluate_segment, segment_summary, auto_segment
from engine.transforms import (
    detect_email_pattern, add_timezone_column, normalize_linkedin_column,
    normalize_state_column, split_full_name, concat_name, revenue_estimate_from_employees,
)
from engine.alerts import run_all_alerts
from engine.gender import add_gender_column
from engine.bounces import SuppressionList, check_against_suppression
from engine.profiling import profile_dataframe, detect_anomalies, detect_data_patterns, compute_correlations
from engine.rollback import RollbackManager, compute_before_after
from engine.cache import VerificationCache
from engine.contracts import DataContract, validate_contract, generate_contract_from_data
from engine.waterfall import WaterfallEngine, create_default_waterfall, EnrichmentProvider
from engine.lineage import LineageTracker
from engine.identity import IdentityGraph
from engine.scoring_models import ScoringModel, create_gtm_scoring_model, create_data_quality_scoring_model
from engine.nlq import execute_query, get_query_suggestions
from engine.scheduler import SchedulerManager
from engine.auth import APIKeyManager, RateLimiter
from engine.lookalike import find_lookalikes, segment_by_similarity
from engine.retention import RetentionManager
from engine.lookup import LookupManager
from engine.drift import DriftDetector
from engine.bulk_ops import bulk_update, bulk_clear, bulk_transform, bulk_copy, bulk_split, bulk_merge_fields
from engine.routing import RoutingEngine
from engine.ai_columns import (
    add_formula_column, add_conditional_column, add_pattern_column,
    add_bucket_column, add_completeness_column, add_recency_column,
)
from engine.signals import SignalEngine
from engine.export_formats import (
    export_csv, export_json, export_jsonl, export_sql_inserts,
    export_hubspot_ready, export_salesforce_ready, get_export_summary,
)
from engine.sandbox import SandboxManager
from engine.dedup_stats import DedupStats
from engine.territory import TerritoryManager
from engine.webhooks import WebhookManager
from engine.dsar import DSARManager
from engine.job_changes import JobChangeDetector
from engine.rbac import RBACManager, Permission
from engine.review_queue import ReviewQueue
from engine.recommendations import generate_recommendations, generate_quality_score
from engine.scoring_audit import ScoringAuditTrail
from engine.deliverability import analyze_deliverability
from engine.import_cleanse import ImportCleanser
from engine.tld_country import populate_country_from_email, country_from_tld
from engine.consent import ConsentManager
from engine.predictive_score import PredictiveScorer, auto_score
from engine.documentation import generate_dataset_documentation, generate_data_dictionary
from engine.tombstone import TombstoneManager
from engine.duplicate_prevention import DuplicateBlocker
from engine.association import AssociationManager
from engine.standardization_templates import TemplateManager
from engine.spam_trap import detect_spam_traps, filter_spam_traps
from engine.buying_stage import BuyingStageClassifier
from engine.multi_object import MultiObjectCleaner
from engine.field_history import FieldHistoryTracker
from engine.probabilistic_match import ProbabilisticMatcher
from engine.propensity import auto_propensity
from engine.prompt_manager import PromptManager
from engine.account_scoring import AccountScorer
from engine.lifecycle import LifecycleManager
from engine.workflow_automation import WorkflowEngine
from engine.jurisdiction import JurisdictionManager
from engine.dynamic_scoring import DynamicScoringEngine
from engine.lsh import LSHIndex
from engine.match_config import MatchConfigManager
from engine.speed_to_lead import SpeedToLeadEngine
from engine.golden_record import GoldenRecordBuilder
from engine.duplicate_alerts import DuplicateAlertEngine
from engine.audience import AudienceManager
from engine.negative_scoring import NegativeScoringEngine
from engine.sync_health import SyncHealthMonitor
from engine.inactive_detection import detect_inactive_emails, filter_inactive
from engine.enrichment_credits import EnrichmentCreditTracker
from engine.address_standardization import standardize_addresses_in_df
from engine.title_standardization import standardize_titles_in_df
from engine.company_hierarchy import CompanyHierarchy
from engine.catch_all_detection import detect_catch_all
from engine.bounce_prediction import predict_bounce, filter_high_bounce_risk
from engine.field_mapping import FieldMapper
from engine.sync_conflict import SyncConflictResolver
from engine.visitor_tracking import VisitorTracker
from engine.pipeline_attribution import PipelineAttributor
from engine.ai_research import AIResearchAgent
from engine.ai_email_writer import AIEmailWriter
from engine.dnc_list import DNCManager
from engine.compliance_audit import ComplianceAuditTrail
from engine.weighted_distribution import WeightedDistributor
from engine.named_routing import NamedAccountRouter
from engine.signal_scoring import SignalScorer
from engine.next_best_action import NextBestActionEngine
from engine.ab_testing import ABTestManager
from engine.ai_icp import AICPDefinition
from engine.data_health_center import DataHealthCenter
from engine.before_after import BeforeAfterPreview
from engine.industry_classification import classify_industry, classify_industries_in_df
from engine.buyer_persona import classify_persona, classify_personas_in_df, get_persona_definitions
from engine.enrichment_history import EnrichmentHistory
from engine.formatting_rules import FormattingRulesEngine
from engine.ownership_transfer import OwnershipManager
from engine.form_intelligence import FormIntelligence
from engine.phone_intelligence import analyze_phone, analyze_phones_in_df
from engine.bulk_verification import BulkVerifier
from engine.ai_quality_rules import AIQualityRuleGenerator
from engine.right_to_deletion import RightToDeletionManager
from engine.multi_model import MultiModelManager
from engine.tech_change_detection import TechChangeDetector
from engine.cross_device import CrossDeviceStitcher
from engine.hiring_signals import HiringSignalDetector
from engine.competitor_intel import CompetitorIntelligence
from engine.csv_enrichment import CSVEnrichmentPipeline
from engine.org_chart import OrgChartManager
from engine.compliance_docs import ComplianceDocGenerator

app = FastAPI(title="AI-Data Governance Engine", version="0.1.0")


def _safe_json(obj) -> dict | list | str:
    """Make an object safe for JSON serialization (handle NaN, inf, etc.)."""
    import math
    serialized = json.dumps(obj, default=str)
    # Replace NaN/Infinity which are invalid JSON
    serialized = serialized.replace(": NaN", ": null").replace(": Infinity", ": null").replace(": -Infinity", ": null")
    return json.loads(serialized)

# In-memory session store (for demo — production would use Redis/DB)
sessions: dict[str, dict] = {}

# Global suppression list (shared across sessions)
suppression_list = SuppressionList()

# Global verification cache
verification_cache = VerificationCache()

# Global identity graph
identity_graph = IdentityGraph()

# Global rollback managers (per session, created on load)
rollback_managers: dict[str, RollbackManager] = {}

# Global lineage tracker
lineage_tracker = LineageTracker()

# Global scheduler
scheduler = SchedulerManager()

# Global API key manager and rate limiter
api_key_manager = APIKeyManager()
rate_limiter = RateLimiter(default_limit=100)

# Global retention manager
retention_manager = RetentionManager()

# Global lookup tables
lookup_manager = LookupManager()

# Global drift detector
drift_detector = DriftDetector()

# Global routing engine
routing_engine = RoutingEngine()

# Global signal engine
signal_engine = SignalEngine()

# Global sandbox manager
sandbox_manager = SandboxManager()

# Global dedup stats tracker
dedup_stats = DedupStats()

# Global territory manager
territory_manager = TerritoryManager()

# Global webhook manager
webhook_manager = WebhookManager()

# Global DSAR manager
dsar_manager = DSARManager()

# Global job change detector
job_change_detector = JobChangeDetector()

# Global RBAC manager
rbac_manager = RBACManager()

# Global review queue
review_queue = ReviewQueue()

# Global scoring audit trail
scoring_audit = ScoringAuditTrail()

# Global import cleanser
import_cleanser = ImportCleanser()

# Global consent manager
consent_manager = ConsentManager()

# Global predictive scorer
predictive_scorer = PredictiveScorer()

# Global tombstone manager
tombstone_manager = TombstoneManager()

# Global duplicate blocker
duplicate_blocker = DuplicateBlocker()

# Global association manager
association_manager = AssociationManager()

# Global template manager
template_manager = TemplateManager()

# Global buying stage classifier
buying_stage_classifier = BuyingStageClassifier()

# Global multi-object cleaner
multi_object_cleaner = MultiObjectCleaner()

# Global field history tracker
field_history_tracker = FieldHistoryTracker()

# Global probabilistic matcher
probabilistic_matcher = ProbabilisticMatcher()

# Global prompt manager
prompt_manager = PromptManager()

# Global account scorer
account_scorer = AccountScorer()

# Global lifecycle manager
lifecycle_manager = LifecycleManager()

# Global workflow engine
workflow_engine = WorkflowEngine()

# Global jurisdiction manager
jurisdiction_manager = JurisdictionManager()

# Global dynamic scoring engine
dynamic_scoring_engine = DynamicScoringEngine()

# Global LSH index
lsh_index = LSHIndex()

# Global match config manager
match_config_manager = MatchConfigManager()

# Global speed-to-lead engine
speed_to_lead = SpeedToLeadEngine()

# Global golden record builder
golden_record_builder = GoldenRecordBuilder()

# Global duplicate alert engine
duplicate_alert_engine = DuplicateAlertEngine()

# Global audience manager
audience_manager = AudienceManager()

# Global negative scoring engine
negative_scoring_engine = NegativeScoringEngine()

# Global sync health monitor
sync_health_monitor = SyncHealthMonitor()

# Global enrichment credit tracker
enrichment_credit_tracker = EnrichmentCreditTracker()

# Global company hierarchy
company_hierarchy = CompanyHierarchy()

# Global field mapper
field_mapper = FieldMapper()

# Global sync conflict resolver
sync_conflict_resolver = SyncConflictResolver()

# Global visitor tracker
visitor_tracker = VisitorTracker()

# Global pipeline attributor
pipeline_attributor = PipelineAttributor()

# Global AI research agent
ai_research_agent = AIResearchAgent()

# Global AI email writer
ai_email_writer = AIEmailWriter()

# Global DNC manager
dnc_manager = DNCManager()

# Global compliance audit trail
compliance_audit = ComplianceAuditTrail()

# Global weighted distributor
weighted_distributor = WeightedDistributor()

# Global named account router
named_account_router = NamedAccountRouter()

# Global signal scorer
signal_scorer = SignalScorer()

# Global next best action engine
next_best_action_engine = NextBestActionEngine()

# Global AB test manager
ab_test_manager = ABTestManager()

# Global AI ICP definition
ai_icp = AICPDefinition()

# Global data health center
data_health_center = DataHealthCenter()

# Global before/after preview
before_after_preview = BeforeAfterPreview()

# Global enrichment history tracker
enrichment_history_tracker = EnrichmentHistory()

# Global formatting rules engine
formatting_rules_engine = FormattingRulesEngine()

# Global ownership transfer manager
ownership_transfer_manager = OwnershipManager()

# Global form intelligence engine
form_intelligence_engine = FormIntelligence()

# Global bulk verifier
bulk_verifier = BulkVerifier()

# Global AI quality rule generator
ai_quality_rules = AIQualityRuleGenerator()

# Global right to deletion manager
right_to_deletion_manager = RightToDeletionManager()

# Global multi-model manager
multi_model_manager = MultiModelManager()

# Global tech change detector
tech_change_detector = TechChangeDetector()

# Global cross-device stitcher
cross_device_stitcher = CrossDeviceStitcher()

# Global hiring signal detector
hiring_signal_detector = HiringSignalDetector()

# Global competitor intelligence
competitor_intel = CompetitorIntelligence()

# Global CSV enrichment pipeline
csv_enrichment_pipeline = CSVEnrichmentPipeline()

# Global org chart manager
org_chart_manager = OrgChartManager()

# Global compliance doc generator
compliance_doc_generator = ComplianceDocGenerator()

WEB_DIR = Path(__file__).parent


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main platform UI."""
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health_check():
    """System health check endpoint."""
    return JSONResponse({
        "status": "ok",
        "service": "ai-data-governance-engine",
        "version": "0.1.0",
        "active_sessions": len(sessions),
        "identity_graph_entities": identity_graph.get_stats().get("total_entities", 0),
        "cache_stats": verification_cache.get_stats(),
        "schedules_active": len(scheduler.list_schedules()),
    })


@app.get("/api/sessions")
async def list_sessions():
    """List all active sessions."""
    session_list = []
    for sid, s in sessions.items():
        session_list.append({
            "session_id": sid,
            "records": len(s["df_current"]),
            "columns": len(s["df_current"].columns),
            "stages_completed": s["stages_completed"],
        })
    return JSONResponse({"status": "ok", "sessions": session_list})


# --- Static routes that must be declared before {session_id} routes ---

@app.get("/api/consent/stats")
async def consent_stats_early():
    """Get consent statistics (declared early to avoid route conflict)."""
    return JSONResponse(consent_manager.get_stats())


@app.get("/api/tombstones/stats")
async def tombstone_stats_early():
    """Get tombstone statistics (declared early to avoid route conflict)."""
    return JSONResponse(tombstone_manager.get_stats())


@app.get("/api/duplicate-blocker/stats")
async def dup_blocker_stats_early():
    """Get duplicate blocker stats (declared early to avoid route conflict)."""
    return JSONResponse(duplicate_blocker.get_stats())


@app.get("/api/associations/stats")
async def associations_stats_early():
    """Get association stats (declared early to avoid route conflict)."""
    return JSONResponse(association_manager.get_stats())


@app.get("/api/templates/list")
async def templates_list_early():
    """List templates (declared early to avoid route conflict)."""
    return JSONResponse({"status": "ok", "templates": template_manager.list_templates()})


@app.get("/api/field-history/stats")
async def field_history_stats_early():
    """Get field history stats (declared early to avoid route conflict)."""
    return JSONResponse(_safe_json(field_history_tracker.get_stats()))


@app.get("/api/prompts/list")
async def prompts_list_early():
    """List prompts (declared early to avoid route conflict)."""
    return JSONResponse({"status": "ok", "prompts": prompt_manager.list_prompts()})


@app.get("/api/prompts/stats")
async def prompts_stats_early():
    """Get prompt stats (declared early to avoid route conflict)."""
    return JSONResponse(prompt_manager.get_stats())


@app.get("/api/workflows/list")
async def workflows_list_early():
    """List workflows (declared early)."""
    return JSONResponse({"status": "ok", "workflows": workflow_engine.list_workflows()})


@app.get("/api/workflows/stats")
async def workflows_stats_early():
    """Workflow stats (declared early)."""
    return JSONResponse(workflow_engine.get_stats())


@app.get("/api/jurisdictions/list")
async def jurisdictions_list_early():
    """List jurisdictions (declared early)."""
    return JSONResponse({"status": "ok", "jurisdictions": jurisdiction_manager.list_jurisdictions()})


@app.get("/api/scoring-profiles/list")
async def scoring_profiles_list_early():
    """List scoring profiles (declared early)."""
    return JSONResponse({"status": "ok", "profiles": dynamic_scoring_engine.list_profiles()})


@app.get("/api/lsh/stats")
async def lsh_stats_early():
    """LSH stats (declared early)."""
    return JSONResponse(lsh_index.get_stats())


@app.get("/api/match-config/profiles")
async def match_profiles_early():
    """Match profiles (declared early)."""
    return JSONResponse({"status": "ok", "profiles": match_config_manager.list_profiles()})


@app.get("/api/speed-to-lead/queue")
async def stl_queue_early():
    """Speed-to-lead queue (declared early)."""
    return JSONResponse(speed_to_lead.get_queue_status())


@app.get("/api/speed-to-lead/sla")
async def stl_sla_early():
    """Speed-to-lead SLA (declared early)."""
    return JSONResponse(speed_to_lead.get_sla_report())


@app.get("/api/golden-record/stats")
async def golden_stats_early():
    """Golden record stats (declared early)."""
    return JSONResponse(_safe_json(golden_record_builder.get_stats()))


@app.get("/api/duplicate-alerts/list")
async def dup_alerts_early():
    """Duplicate alerts (declared early)."""
    return JSONResponse({"status": "ok", "alerts": duplicate_alert_engine.get_alerts(), "stats": duplicate_alert_engine.get_stats()})


@app.get("/api/duplicate-alerts/trend")
async def dup_trend_early():
    """Duplicate trend (declared early)."""
    return JSONResponse({"status": "ok", "trend": duplicate_alert_engine.get_trend()})


@app.get("/api/audiences/list")
async def audiences_list_early():
    """List audiences (declared early)."""
    return JSONResponse({"status": "ok", "audiences": audience_manager.list_audiences()})


@app.get("/api/negative-scoring/signals")
async def neg_signals_early():
    """Negative signals (declared early)."""
    return JSONResponse({"status": "ok", "signals": negative_scoring_engine.list_signals()})


@app.get("/api/sync-health/dashboard")
async def sync_dash_early():
    """Sync dashboard (declared early)."""
    return JSONResponse(_safe_json(sync_health_monitor.get_dashboard()))


@app.get("/api/sync-health/freshness")
async def sync_fresh_early():
    """Sync freshness (declared early)."""
    return JSONResponse(sync_health_monitor.check_freshness())


@app.get("/api/hierarchy/stats")
async def hierarchy_stats_early():
    """Hierarchy stats (declared early)."""
    return JSONResponse(company_hierarchy.get_stats())


@app.get("/api/ai-research/stats")
async def ai_research_stats_early():
    """AI research stats (declared early)."""
    return JSONResponse(ai_research_agent.get_stats())


@app.get("/api/ai-research/briefs")
async def ai_research_briefs_early():
    """AI research briefs (declared early)."""
    return JSONResponse(_safe_json({"briefs": ai_research_agent.list_briefs()}))


@app.get("/api/ai-email/templates")
async def ai_email_templates_early():
    """AI email templates (declared early)."""
    return JSONResponse({"templates": ai_email_writer.list_templates()})


@app.get("/api/ai-email/stats")
async def ai_email_stats_early():
    """AI email stats (declared early)."""
    return JSONResponse(ai_email_writer.get_stats())


@app.get("/api/dnc/registries")
async def dnc_registries_early():
    """DNC registries (declared early)."""
    return JSONResponse(dnc_manager.get_registries())


@app.get("/api/dnc/stats")
async def dnc_stats_early():
    """DNC stats (declared early)."""
    return JSONResponse(dnc_manager.get_stats())


@app.get("/api/compliance-audit/report")
async def compliance_report_early():
    """Compliance report (declared early)."""
    return JSONResponse(_safe_json(compliance_audit.generate_compliance_report()))


@app.get("/api/compliance-audit/stats")
async def compliance_audit_stats_early():
    """Compliance audit stats (declared early)."""
    return JSONResponse(compliance_audit.get_stats())


@app.get("/api/distribution/stats")
async def distribution_stats_early():
    """Distribution stats (declared early)."""
    return JSONResponse(weighted_distributor.get_stats())


@app.get("/api/named-routing/assignments")
async def named_routing_assignments_early():
    """Named routing assignments (declared early)."""
    return JSONResponse(_safe_json({"assignments": named_account_router.get_all_assignments()}))


@app.get("/api/named-routing/stats")
async def named_routing_stats_early():
    """Named routing stats (declared early)."""
    return JSONResponse(named_account_router.get_stats())


@app.get("/api/signal-scoring/surge")
async def signal_surge_early():
    """Signal surge (declared early)."""
    return JSONResponse(_safe_json({"surge_accounts": signal_scorer.get_surge_accounts()}))


@app.get("/api/signal-scoring/stats")
async def signal_scoring_stats_early():
    """Signal scoring stats (declared early)."""
    return JSONResponse(signal_scorer.get_stats())


@app.get("/api/next-best-action/rules")
async def nba_rules_early():
    """NBA rules (declared early)."""
    return JSONResponse(_safe_json({"rules": next_best_action_engine.get_rules()}))


@app.get("/api/next-best-action/stats")
async def nba_stats_early():
    """NBA stats (declared early)."""
    return JSONResponse(next_best_action_engine.get_stats())


@app.get("/api/ab-test/list")
async def ab_list_early():
    """AB test list (declared early)."""
    return JSONResponse(_safe_json({"tests": ab_test_manager.list_tests()}))


@app.get("/api/ab-test/stats")
async def ab_stats_early():
    """AB test stats (declared early)."""
    return JSONResponse(ab_test_manager.get_stats())


@app.get("/api/ai-icp/profiles")
async def ai_icp_profiles_early():
    """AI ICP profiles (declared early)."""
    return JSONResponse(_safe_json({"profiles": ai_icp.list_profiles()}))


@app.get("/api/health-center/trend")
async def health_center_trend_early():
    """Health center trend (declared early)."""
    return JSONResponse(_safe_json({"trend": data_health_center.get_trend()}))


@app.get("/api/health-center/stats")
async def health_center_stats_early():
    """Health center stats (declared early)."""
    return JSONResponse(data_health_center.get_stats())


@app.get("/api/enrichment-credits/summary")
async def enrichment_summary_early():
    """Enrichment credits summary (declared early)."""
    return JSONResponse(enrichment_credit_tracker.get_summary())


@app.get("/api/field-mapping/list")
async def field_mapping_list_early():
    """Field mapping list (declared early)."""
    return JSONResponse({"mappings": field_mapper.list_mappings(), "presets": list(field_mapper.get_presets().keys())})


@app.get("/api/sync-conflict/rules")
async def sync_conflict_rules_early():
    """Sync conflict rules (declared early)."""
    return JSONResponse(sync_conflict_resolver.get_rules())


@app.get("/api/visitor-tracking/companies")
async def visitor_companies_early():
    """Visitor companies (declared early)."""
    return JSONResponse(_safe_json({"companies": visitor_tracker.get_identified_companies()}))


@app.get("/api/visitor-tracking/dashboard")
async def visitor_dashboard_early():
    """Visitor dashboard (declared early)."""
    return JSONResponse(_safe_json(visitor_tracker.get_dashboard()))


@app.get("/api/visitor-tracking/script")
async def visitor_script_early():
    """Visitor tracking script (declared early)."""
    return JSONResponse({"script": visitor_tracker.get_tracking_script()})


@app.get("/api/pipeline/attribution")
async def pipeline_attribution_early():
    """Pipeline attribution (declared early)."""
    return JSONResponse(_safe_json(pipeline_attributor.get_dashboard()))


@app.get("/api/preview/list")
async def preview_list_early():
    """Preview list (declared early)."""
    return JSONResponse({"previews": before_after_preview.list_previews()})


@app.get("/api/buyer-persona/personas")
async def buyer_personas_early():
    """List buyer personas (declared early)."""
    return JSONResponse(_safe_json({"personas": get_persona_definitions()}))


@app.get("/api/enrichment-history/stats")
async def enrichment_history_stats_early():
    """Enrichment history stats (declared early)."""
    return JSONResponse(enrichment_history_tracker.get_stats())


@app.get("/api/formatting-rules/list")
async def formatting_rules_list_early():
    """Formatting rules list (declared early)."""
    return JSONResponse(_safe_json({"rules": formatting_rules_engine.list_rules()}))


@app.get("/api/formatting-rules/stats")
async def formatting_rules_stats_early():
    """Formatting rules stats (declared early)."""
    return JSONResponse(formatting_rules_engine.get_stats())


@app.get("/api/ownership/stats")
async def ownership_stats_early():
    """Ownership transfer stats (declared early)."""
    return JSONResponse(ownership_transfer_manager.get_stats())


@app.get("/api/ownership/history")
async def ownership_history_early():
    """Ownership transfer history (declared early)."""
    return JSONResponse(_safe_json({"transfers": ownership_transfer_manager.get_transfer_history()}))


@app.get("/api/forms/stats")
async def forms_stats_early():
    """Form intelligence stats (declared early)."""
    return JSONResponse(form_intelligence_engine.get_stats())


@app.get("/api/forms/abandoned")
async def forms_abandoned_early():
    """Form abandoned list (declared early)."""
    return JSONResponse(_safe_json({"abandoned": form_intelligence_engine.get_abandoned_forms()}))


@app.get("/api/bulk-verify/stats")
async def bulk_verify_stats_early():
    """Bulk verification stats (declared early)."""
    return JSONResponse(bulk_verifier.get_stats())


@app.get("/api/ai-quality/rules")
async def ai_quality_rules_early():
    """AI quality rules (declared early)."""
    return JSONResponse(_safe_json({"rules": ai_quality_rules.get_rules()}))


@app.get("/api/ai-quality/anomalies")
async def ai_quality_anomalies_early():
    """AI quality anomalies (declared early)."""
    return JSONResponse(_safe_json({"anomalies": ai_quality_rules.get_anomalies()}))


@app.get("/api/deletion/list")
async def deletion_list_early():
    """Deletion requests list (declared early)."""
    return JSONResponse(_safe_json({"requests": right_to_deletion_manager.list_requests()}))


@app.get("/api/deletion/stats")
async def deletion_stats_early():
    """Deletion stats (declared early)."""
    return JSONResponse(right_to_deletion_manager.get_stats())


@app.get("/api/models/list")
async def models_list_early():
    """List AI models (declared early)."""
    return JSONResponse(_safe_json({"models": multi_model_manager.list_models()}))


@app.get("/api/models/active")
async def models_active_early():
    """List active AI models (declared early)."""
    return JSONResponse(_safe_json({"models": multi_model_manager.list_models(active_only=True)}))


@app.get("/api/models/stats")
async def models_stats_early():
    """Model stats (declared early)."""
    return JSONResponse(multi_model_manager.get_stats())


@app.get("/api/models/usage")
async def models_usage_early():
    """Model usage stats (declared early)."""
    return JSONResponse(_safe_json(multi_model_manager.get_usage_stats()))


@app.get("/api/tech-changes/stats")
async def tech_changes_stats_early():
    """Tech change stats (declared early)."""
    return JSONResponse(tech_change_detector.get_stats())


@app.get("/api/tech-changes/recent")
async def tech_changes_recent_early():
    """Recent tech changes (declared early)."""
    return JSONResponse(_safe_json({"changes": tech_change_detector.get_recent_changes()}))


@app.get("/api/tech-changes/signals")
async def tech_signals_early():
    """Tech change signals (declared early)."""
    return JSONResponse(_safe_json({"signals": tech_change_detector.get_signals()}))


@app.get("/api/cross-device/stats")
async def cross_device_stats_early():
    """Cross-device stats (declared early)."""
    return JSONResponse(cross_device_stitcher.get_stats())


@app.get("/api/cross-device/log")
async def cross_device_log_early():
    """Cross-device stitch log (declared early)."""
    return JSONResponse(_safe_json({"log": cross_device_stitcher.get_stitch_log()}))


@app.get("/api/hiring-signals/stats")
async def hiring_stats_early():
    """Hiring signal stats (declared early)."""
    return JSONResponse(hiring_signal_detector.get_stats())


@app.get("/api/hiring-signals/surges")
async def hiring_surges_early():
    """Hiring surges (declared early)."""
    return JSONResponse(_safe_json({"surges": hiring_signal_detector.get_surge_companies()}))


@app.get("/api/competitors/stats")
async def competitors_stats_early():
    """Competitor intel stats (declared early)."""
    return JSONResponse(competitor_intel.get_stats())


@app.get("/api/competitors/segments")
async def competitors_segments_early():
    """Market segments (declared early)."""
    return JSONResponse(_safe_json({"segments": competitor_intel.list_segments()}))


@app.get("/api/csv-enrichment/stats")
async def csv_enrichment_stats_early():
    """CSV enrichment stats (declared early)."""
    return JSONResponse(csv_enrichment_pipeline.get_stats())


@app.get("/api/org-chart/stats")
async def org_chart_stats_early():
    """Org chart stats (declared early)."""
    return JSONResponse(org_chart_manager.get_stats())


@app.get("/api/compliance-docs/list")
async def compliance_docs_list_early():
    """Compliance docs list (declared early)."""
    return JSONResponse(_safe_json({"docs": compliance_doc_generator.get_docs()}))


@app.get("/api/compliance-docs/stats")
async def compliance_docs_stats_early():
    """Compliance docs stats (declared early)."""
    return JSONResponse(compliance_doc_generator.get_stats())


@app.post("/api/csv-enrichment/enrich")
async def enrich_csv_early(request: Request):
    """Enrich CSV data through the pipeline (declared early)."""
    body = await request.json()
    csv_content = body.get("csv", "")
    steps = body.get("steps")
    output_csv, stats = csv_enrichment_pipeline.enrich_csv(csv_content, steps)
    return JSONResponse({"status": "ok", "stats": stats, "csv_preview": output_csv[:2000]})


@app.post("/api/industry/classify")
async def classify_single_industry_early(request: Request):
    """Classify a single industry string (declared early)."""
    body = await request.json()
    result = classify_industry(body.get("industry", ""))
    return JSONResponse(_safe_json(result))


@app.post("/api/bounce-predict")
async def bounce_predict_single_early(request: Request):
    """Predict bounce probability for a single email (non-session, declared early)."""
    body = await request.json()
    email = body.get("email", "")
    if not email:
        return JSONResponse({"error": "email is required"}, status_code=400)
    # Create a minimal single-row DataFrame for the prediction engine
    import pandas as _pd
    _df = _pd.DataFrame([{"email": email}])
    _df_result, report = predict_bounce(_df)
    row = _df_result.iloc[0]
    factors_raw = row.get("bounce_factors", "")
    factors = [f.strip() for f in str(factors_raw).split(",") if f.strip()] if factors_raw else []
    result = {
        "email": email,
        "bounce_probability": float(row.get("bounce_probability", 0)),
        "bounce_risk_level": str(row.get("bounce_risk", "unknown")),
        "bounce_factors": factors,
    }
    return JSONResponse(_safe_json(result))


@app.post("/api/catch-all-detect")
async def catch_all_detect_single_early(request: Request):
    """Detect catch-all status for a single domain (non-session, declared early)."""
    from engine.catch_all_detection import MAJOR_PROVIDERS, _analyze_domain_pattern
    body = await request.json()
    domain = body.get("domain", "")
    email = body.get("email", "")
    if not domain and not email:
        return JSONResponse({"error": "domain or email is required"}, status_code=400)
    if not domain and email and "@" in email:
        domain = email.split("@")[1].lower()
    domain = domain.lower().strip()
    # Quick check: major providers are never catch-all
    if domain in MAJOR_PROVIDERS:
        result = {
            "domain": domain,
            "prediction": "not_catch_all",
            "confidence": 0.95,
            "reason": "Major email provider — never catch-all",
            "is_catch_all": False,
        }
    else:
        # Synthesize sample local parts to simulate analysis
        sample_locals = ["test", "info", "hello", "random123abc", "support"]
        analysis = _analyze_domain_pattern(sample_locals, domain)
        result = {
            "domain": domain,
            "prediction": analysis.get("prediction", "unknown"),
            "confidence": analysis.get("confidence", 0.0),
            "reason": analysis.get("reason", "Heuristic analysis based on domain characteristics"),
            "is_catch_all": analysis.get("prediction") == "likely_catch_all",
            "note": "For accurate detection, provide session data with multiple emails from this domain",
        }
    return JSONResponse(_safe_json(result))


@app.post("/api/ai-icp/define")
async def define_icp_early(request: Request):
    """Define ICP from natural language (declared early)."""
    body = await request.json()
    result = ai_icp.define_from_description(body["description"])
    return JSONResponse(_safe_json(result))


@app.post("/api/ai-icp/score")
async def score_icp_early(request: Request):
    """Score against ICP (declared early)."""
    body = await request.json()
    result = ai_icp.score_against_icp(
        record=body["record"],
        icp_id=body.get("icp_id"),
        criteria=body.get("criteria"),
    )
    return JSONResponse(result)


@app.post("/api/load-sample")
async def load_sample():
    """Load the built-in sample dataset (200 records)."""
    session_id = str(uuid.uuid4())[:8]
    sample_path = Path(__file__).parent.parent.parent.parent / "data" / "sample_leads.csv"

    if not sample_path.exists():
        return JSONResponse({"error": "Sample file not found"}, status_code=404)

    df = load_file(sample_path)
    profile = profile_dataset(df)

    sessions[session_id] = {
        "df_original": df.copy(),
        "df_current": df.copy(),
        "profile": profile,
        "audit": AuditLog(),
        "stages_completed": [],
        "stats": {},
    }

    # Initialize rollback manager
    rm = RollbackManager()
    rm.save(df, "initial_load", {"source": "sample_leads.csv"})
    rollback_managers[session_id] = rm

    return JSONResponse({
        "session_id": session_id,
        "filename": "sample_leads.csv (200 records)",
        "records": len(df),
        "fields": len(df.columns),
        "columns": list(df.columns),
        "profile": profile,
        "preview": json.loads(df.head(15).to_json(orient="records")),
    })


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a data file and return initial profile."""
    session_id = str(uuid.uuid4())[:8]

    # Save uploaded file to temp
    suffix = Path(file.filename).suffix
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    content = await file.read()
    tmp.write(content)
    tmp.close()

    # Load and profile
    df = load_file(tmp.name)
    profile = profile_dataset(df)

    # Store in session
    sessions[session_id] = {
        "df_original": df.copy(),
        "df_current": df.copy(),
        "profile": profile,
        "audit": AuditLog(),
        "stages_completed": [],
        "stats": {},
    }

    return JSONResponse({
        "session_id": session_id,
        "filename": file.filename,
        "records": len(df),
        "fields": len(df.columns),
        "columns": list(df.columns),
        "profile": profile,
        "preview": json.loads(df.head(10).to_json(orient="records")),
    })


@app.post("/api/{session_id}/run-all")
async def run_all_steps(session_id: str, request: Request):
    """Run all pipeline steps in sequence with a single click.

    Executes: normalize → validate → deduplicate → enrich → score → classify-industry
              → buyer-persona → standardize-titles → phone-intel → bounce-prediction → health-center/scan
    Returns progress and results for each step.
    """
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    config = _get_config()
    results = {}
    errors = []

    # Step 1: Normalize
    try:
        df = session["df_current"].copy()
        if session_id in rollback_managers:
            rollback_managers[session_id].save(df, "before_normalize")
        df = normalize_dataframe(df, config)
        session["df_current"] = df
        session["stages_completed"].append("normalize")
        if session_id in rollback_managers:
            rollback_managers[session_id].save(df, "after_normalize")
        new_cols = [c for c in df.columns if c not in session["df_original"].columns]
        results["normalize"] = {"status": "ok", "new_columns": new_cols}
    except Exception as e:
        errors.append({"step": "normalize", "error": str(e)})

    # Step 2: Validate
    try:
        df = session["df_current"].copy()
        audit = session["audit"]
        df = validate_dataframe(df, audit, skip_smtp=True)
        session["df_current"] = df
        session["stages_completed"].append("validate")
        val_summary = {}
        if "email_category" in df.columns:
            raw = df["email_category"].value_counts().to_dict()
            for k, v in raw.items():
                val_summary["unverified_no_smtp" if k == "unknown" else k] = v
        results["validate"] = {"status": "ok", "validation_summary": val_summary}
    except Exception as e:
        errors.append({"step": "validate", "error": str(e)})

    # Step 3: Deduplicate
    try:
        df = session["df_current"].copy()
        df, stats = deduplicate(df, config)
        session["df_current"] = df
        session["stages_completed"].append("deduplicate")
        session["stats"]["dedup"] = stats
        results["deduplicate"] = {"status": "ok", "duplicates_found": stats.get("records_merged", 0), "records_remaining": len(df)}
    except Exception as e:
        errors.append({"step": "deduplicate", "error": str(e)})

    # Step 4: Enrich
    try:
        df = session["df_current"].copy()
        audit = session["audit"]
        cols_before = set(df.columns)
        df = enrich_dataframe(df, audit, max_records=20)
        session["df_current"] = df
        session["stages_completed"].append("enrich")
        new_cols = list(set(df.columns) - cols_before)
        enriched_count = sum(1 for e in audit.entries if e["change_type"] == "enrich")
        results["enrich"] = {"status": "ok", "fields_added": len(new_cols), "records_enriched": enriched_count}
    except Exception as e:
        errors.append({"step": "enrich", "error": str(e)})

    # Step 5: Score
    try:
        df = session["df_current"].copy()
        df = score_dataset(df, config)
        session["df_current"] = df
        session["stages_completed"].append("score")
        tier_dist = df["tier"].value_counts().to_dict() if "tier" in df.columns else {}
        dimensions = {}
        for dim in ["completeness", "consistency", "connectedness", "currentness", "composite"]:
            if dim in df.columns:
                dimensions[dim] = round(float(df[dim].mean()), 4)
        results["score"] = {"status": "ok", "score_type": "data_quality", "tier_distribution": tier_dist, "dimensions": dimensions}
    except Exception as e:
        errors.append({"step": "score", "error": str(e)})

    # Step 6: Industry Classification
    try:
        df = session["df_current"]
        df_result, stats = classify_industries_in_df(df)
        session["df_current"] = df_result
        session["stages_completed"].append("classify-industry")
        results["classify_industry"] = {"status": "ok", "classified": stats.get("classified_count", 0)}
    except Exception as e:
        errors.append({"step": "classify_industry", "error": str(e)})

    # Step 7: Buyer Persona
    try:
        df = session["df_current"]
        df_result, stats = classify_personas_in_df(df)
        session["df_current"] = df_result
        session["stages_completed"].append("buyer-persona")
        results["buyer_persona"] = {"status": "ok", "personas_classified": stats.get("total_classified", 0)}
    except Exception as e:
        errors.append({"step": "buyer_persona", "error": str(e)})

    # Step 8: Title Standardization
    try:
        df = session["df_current"]
        df_result, report = standardize_titles_in_df(df)
        session["df_current"] = df_result
        session["stages_completed"].append("standardize-titles")
        results["standardize_titles"] = {"status": "ok", "titles_standardized": report.get("titles_standardized", 0)}
    except Exception as e:
        errors.append({"step": "standardize_titles", "error": str(e)})

    # Step 9: Phone Intelligence
    try:
        df = session["df_current"]
        df_result, stats = analyze_phones_in_df(df)
        session["df_current"] = df_result
        session["stages_completed"].append("phone-intel")
        results["phone_intel"] = {"status": "ok", "valid_phones": stats.get("valid_count", 0)}
    except Exception as e:
        errors.append({"step": "phone_intel", "error": str(e)})

    # Step 10: Bounce Prediction
    try:
        df = session["df_current"]
        df_result, report = predict_bounce(df)
        session["df_current"] = df_result
        session["stages_completed"].append("bounce-prediction")
        results["bounce_prediction"] = {"status": "ok", "high_risk": report.get("high_risk_count", 0)}
    except Exception as e:
        errors.append({"step": "bounce_prediction", "error": str(e)})

    # Step 11: Health Center Scan
    try:
        df = session["df_current"]
        report = data_health_center.full_scan(df)
        session["stages_completed"].append("health-scan")
        results["health_scan"] = {
            "status": "ok",
            "health_grade": report.get("health_grade"),
            "overall_score": report.get("overall_health_score"),
            "total_issues": report.get("total_issues", 0),
        }
    except Exception as e:
        errors.append({"step": "health_scan", "error": str(e)})

    # Final summary
    total_steps = 11
    completed = total_steps - len(errors)

    return JSONResponse(_safe_json({
        "status": "ok",
        "pipeline_complete": len(errors) == 0,
        "steps_completed": completed,
        "steps_total": total_steps,
        "results": results,
        "errors": errors,
        "final_records": len(session["df_current"]),
        "final_columns": len(session["df_current"].columns),
    }))


@app.post("/api/{session_id}/normalize")
async def run_normalize(session_id: str):
    """Run normalization stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    # Save snapshot before operation
    if session_id in rollback_managers:
        rollback_managers[session_id].save(df, "before_normalize")

    df = normalize_dataframe(df, config)
    session["df_current"] = df
    session["stages_completed"].append("normalize")

    # Save snapshot after
    if session_id in rollback_managers:
        rollback_managers[session_id].save(df, "after_normalize")

    # Compute changes
    new_cols = [c for c in df.columns if c not in session["df_original"].columns]

    return JSONResponse({
        "status": "ok",
        "new_columns": new_cols,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/deduplicate")
async def run_deduplicate(session_id: str):
    """Run deduplication stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    df, stats = deduplicate(df, config)
    session["df_current"] = df
    session["stages_completed"].append("deduplicate")
    session["stats"]["dedup"] = stats

    return JSONResponse({
        "status": "ok",
        "duplicates_found": stats.get("records_merged", 0),
        "records_remaining": len(df),
        "stats": stats,
        "records_after": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/validate")
async def run_validate(session_id: str):
    """Run email validation stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    audit = session["audit"]

    df = validate_dataframe(df, audit, skip_smtp=True)
    session["df_current"] = df
    session["stages_completed"].append("validate")

    # Validation summary — relabel "unknown" to clearer description
    val_summary = {}
    if "email_category" in df.columns:
        raw_summary = df["email_category"].value_counts().to_dict()
        for k, v in raw_summary.items():
            label = "unverified_no_smtp" if k == "unknown" else k
            val_summary[label] = v

    return JSONResponse({
        "status": "ok",
        "validation_summary": val_summary,
        "validation_note": "unverified_no_smtp means the email could not be verified without an SMTP connection",
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/enrich")
async def run_enrich(session_id: str):
    """Run enrichment stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    audit = session["audit"]

    cols_before = set(df.columns)
    df = enrich_dataframe(df, audit, max_records=20)
    session["df_current"] = df
    session["stages_completed"].append("enrich")

    enriched_count = sum(1 for e in audit.entries if e["change_type"] == "enrich")
    new_cols = list(set(df.columns) - cols_before)

    return JSONResponse({
        "status": "ok",
        "fields_added": len(new_cols),
        "new_columns": sorted(new_cols),
        "records_enriched": enriched_count,
        "total_records": len(df),
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/classify")
async def run_classify(session_id: str):
    """Run title classification stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    df = classify_titles_batch(df)
    session["df_current"] = df
    session["stages_completed"].append("classify")

    classified = int(df["seniority"].notna().sum()) if "seniority" in df.columns else 0

    return JSONResponse({
        "status": "ok",
        "titles_classified": classified,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/score")
async def run_score(session_id: str):
    """Run AI-readiness / data quality scoring stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    df = score_dataset(df, config)
    session["df_current"] = df
    session["stages_completed"].append("score")

    # Score summary
    tier_dist = df["tier"].value_counts().to_dict() if "tier" in df.columns else {}
    dimensions = {}
    for dim in ["completeness", "consistency", "connectedness", "currentness", "composite"]:
        if dim in df.columns:
            dimensions[dim] = round(float(df[dim].mean()), 4)

    return JSONResponse({
        "status": "ok",
        "score_type": "data_quality",
        "score_description": "Measures record completeness, consistency, connectedness, and currentness for AI/ML readiness",
        "tier_distribution": tier_dist,
        "dimensions": dimensions,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/monitor")
async def run_monitor(session_id: str):
    """Run freshness monitoring stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    df = detect_stale_records(df)
    decay_report = generate_decay_report(df)
    session["df_current"] = df
    session["stages_completed"].append("monitor")

    return JSONResponse({
        "status": "ok",
        "decay_report": decay_report,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/compliance")
async def run_compliance(session_id: str):
    """Run compliance scan — PII detection, GDPR/CCPA flagging."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    df, report = apply_compliance(df)
    session["df_current"] = df
    session["stages_completed"].append("compliance")
    session["stats"]["compliance"] = report

    return JSONResponse({
        "status": "ok",
        "report": report,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/icp")
async def run_icp(session_id: str):
    """Run ICP fit scoring."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    icp_config = config.get("icp")
    df = score_icp_dataframe(df, icp_config)
    session["df_current"] = df
    session["stages_completed"].append("icp")

    tier_dist = df["icp_tier"].value_counts().to_dict() if "icp_tier" in df.columns else {}
    avg_score = round(float(df["icp_score"].mean()), 4) if "icp_score" in df.columns else 0

    return JSONResponse({
        "status": "ok",
        "tier_distribution": tier_dist,
        "average_icp_score": avg_score,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/health")
async def run_health(session_id: str):
    """Compute data health score."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    validation_results = session["stats"].get("validation")
    compliance_report = session["stats"].get("compliance")
    health = compute_health_score(df, validation_results, compliance_report)
    session["stats"]["health"] = health

    return JSONResponse({
        "status": "ok",
        "health": health,
    })


@app.post("/api/{session_id}/rules")
async def run_rules(session_id: str):
    """Run data validation rules engine."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    results = run_validation_rules(df)
    session["stats"]["validation"] = results
    session["stages_completed"].append("rules")

    return JSONResponse({
        "status": "ok",
        "validation": {
            "total_rules_checked": results["total_rules_checked"],
            "rules_passing": results["rules_passing"],
            "rules_failing": results["rules_failing"],
            "overall_score": results["overall_score"],
            "status": results["status"],
            "results": results["results"][:20],
        },
        "records": len(df),
    })


@app.post("/api/{session_id}/phone")
async def run_phone(session_id: str):
    """Run phone normalization and validation."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    audit = session["audit"]

    df = normalize_phones_in_dataframe(df, audit)
    session["df_current"] = df
    session["stages_completed"].append("phone")

    phone_cols = [c for c in df.columns if "_e164" in c]
    valid_count = 0
    for col in [c for c in df.columns if "_valid" in c and "phone" in c.lower()]:
        if col in df.columns:
            valid_count += int(df[col].apply(lambda x: x is True or str(x).lower() == "true").sum())

    normalized_count = 0
    for col in phone_cols:
        normalized_count += int(df[col].apply(lambda x: bool(x) and str(x) not in ("", "None", "nan")).sum())

    return JSONResponse({
        "status": "ok",
        "phone_columns_processed": len(phone_cols),
        "valid_phones": valid_count,
        "phones_normalized": normalized_count,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/lead-to-account")
async def run_lead_to_account(session_id: str):
    """Run lead-to-account matching."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    # Find the best domain field
    domain_field = "domain_canonical"
    if domain_field not in df.columns:
        for col in df.columns:
            if "canonical" in col.lower() and ("domain" in col.lower() or "website" in col.lower()):
                domain_field = col
                break

    # Find the best company field
    company_field = "company_clean"
    if company_field not in df.columns:
        for col in df.columns:
            if "company" in col.lower() and "clean" in col.lower():
                company_field = col
                break

    df = lead_to_account_match(df, domain_field=domain_field, company_field=company_field)
    session["df_current"] = df
    session["stages_completed"].append("lead_to_account")

    matched = int(df["account_id"].notna().sum()) if "account_id" in df.columns else 0
    unique_accounts = df["account_id"].nunique() if "account_id" in df.columns else 0

    return JSONResponse({
        "status": "ok",
        "leads_matched": matched,
        "unique_accounts": unique_accounts,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/email-security")
async def run_email_security(session_id: str):
    """Check SPF/DKIM/DMARC for domains in the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    # Get unique domains
    domain_col = None
    for col in df.columns:
        if "domain" in col.lower() and "canonical" in col.lower():
            domain_col = col
            break

    if not domain_col:
        return JSONResponse({"status": "ok", "message": "No domain column found", "results": []})

    domains = df[domain_col].dropna().unique()[:20]  # Limit to 20
    results = []
    for domain in domains:
        result = check_dmarc_spf_dkim(str(domain))
        results.append(result)

    return JSONResponse({
        "status": "ok",
        "domains_checked": len(results),
        "results": results,
    })


@app.post("/api/{session_id}/run-all")
async def run_all_stages(session_id: str):
    """Run the entire pipeline in sequence."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    config = _get_config()
    audit = session["audit"]
    results = {}

    # 1. Normalize
    session["df_current"] = normalize_dataframe(session["df_current"].copy(), config)
    session["stages_completed"].append("normalize")

    # 2. Phone
    session["df_current"] = normalize_phones_in_dataframe(session["df_current"].copy(), audit)
    session["stages_completed"].append("phone")

    # 3. Deduplicate
    df, dedup_stats = deduplicate(session["df_current"].copy(), config)
    session["df_current"] = df
    session["stages_completed"].append("deduplicate")
    results["dedup"] = dedup_stats

    # 4. Validate emails
    session["df_current"] = validate_dataframe(session["df_current"].copy(), audit, skip_smtp=True)
    session["stages_completed"].append("validate")

    # 5. Enrich (limit to 5 in bulk mode for speed)
    session["df_current"] = enrich_dataframe(session["df_current"].copy(), audit, max_records=5)
    session["stages_completed"].append("enrich")

    # 6. Classify
    session["df_current"] = classify_titles_batch(session["df_current"].copy())
    session["stages_completed"].append("classify")

    # 7. Score
    session["df_current"] = score_dataset(session["df_current"].copy(), config)
    session["stages_completed"].append("score")

    # 8. Compliance
    df, compliance_report = apply_compliance(session["df_current"].copy())
    session["df_current"] = df
    session["stages_completed"].append("compliance")
    results["compliance"] = compliance_report

    # 9. ICP
    session["df_current"] = score_icp_dataframe(session["df_current"].copy(), config.get("icp"))
    session["stages_completed"].append("icp")

    # 10. Lead-to-account
    session["df_current"] = lead_to_account_match(session["df_current"].copy())
    session["stages_completed"].append("lead_to_account")

    # 11. Monitor
    session["df_current"] = detect_stale_records(session["df_current"].copy())
    decay_report = generate_decay_report(session["df_current"])
    session["stages_completed"].append("monitor")
    results["decay"] = decay_report

    # 12. Rules
    rules_results = run_validation_rules(session["df_current"])
    results["rules"] = {
        "overall_score": rules_results["overall_score"],
        "rules_passing": rules_results["rules_passing"],
        "rules_failing": rules_results["rules_failing"],
    }

    # 13. Health
    health = compute_health_score(session["df_current"], rules_results, compliance_report)
    results["health"] = health

    session["stats"] = results

    df = session["df_current"]

    # Deduplicate column names if any
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
        session["df_current"] = df

    tier_dist = df["tier"].value_counts().to_dict() if "tier" in df.columns else {}
    icp_dist = df["icp_tier"].value_counts().to_dict() if "icp_tier" in df.columns else {}

    return JSONResponse({
        "status": "ok",
        "records": len(df),
        "stages_completed": session["stages_completed"],
        "health": health,
        "tier_distribution": tier_dist,
        "icp_distribution": icp_dist,
        "dedup": dedup_stats,
        "compliance": compliance_report,
        "decay": decay_report,
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/export")
async def export_data(session_id: str):
    """Export the processed dataset as JSON."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    return JSONResponse({
        "records": len(df),
        "columns": list(df.columns),
        "stages_completed": session["stages_completed"],
        "stats": {k: v for k, v in session["stats"].items() if isinstance(v, (dict, list, str, int, float))},
        "data": json.loads(df.to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/data")
async def get_data(session_id: str):
    """Get current state of the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    return JSONResponse({
        "records": len(df),
        "columns": list(df.columns),
        "stages_completed": session["stages_completed"],
        "audit_count": len(session["audit"].entries),
        "data": json.loads(df.to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/audit")
async def get_audit(session_id: str):
    """Get audit log."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    return JSONResponse({
        "summary": session["audit"].summary,
        "entries": session["audit"].entries[-50:],  # Last 50
    })


@app.post("/api/{session_id}/segments")
async def run_segments(session_id: str, request: Request):
    """Create and evaluate a segment, or auto-generate segments."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    segment_config = body.get("segment")

    if segment_config:
        # Evaluate specific segment
        result_df = evaluate_segment(df, segment_config)
        summary = segment_summary(df, segment_config)
        return JSONResponse({
            "status": "ok",
            "summary": summary,
            "preview": json.loads(result_df.head(10).to_json(orient="records", default_handler=str)),
        })
    else:
        # Auto-generate segments
        segments = auto_segment(df)
        summaries = []
        for seg in segments:
            summaries.append(segment_summary(df, seg))
        return JSONResponse({
            "status": "ok",
            "segments": summaries,
            "segment_definitions": segments,
        })


@app.post("/api/{session_id}/transforms")
async def run_transforms(session_id: str):
    """Run field transformations: email patterns, timezone, LinkedIn, state, gender."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    transforms_applied = []

    # Email pattern detection
    df = detect_email_pattern(df)
    if "email_pattern" in df.columns and df["email_pattern"].notna().any():
        transforms_applied.append("email_pattern_detection")

    # Timezone from country
    df = add_timezone_column(df)
    if "timezone" in df.columns and df["timezone"].notna().any():
        transforms_applied.append("timezone_detection")

    # LinkedIn normalization
    df = normalize_linkedin_column(df)
    linkedin_cols = [c for c in df.columns if "linkedin" in c.lower() and "normalized" in c.lower()]
    if linkedin_cols:
        transforms_applied.append("linkedin_normalization")

    # State abbreviation
    df = normalize_state_column(df)
    transforms_applied.append("state_normalization")

    # Gender detection
    df = add_gender_column(df)
    if "gender_detected" in df.columns:
        transforms_applied.append("gender_detection")

    session["df_current"] = df
    session["stages_completed"].append("transforms")

    return JSONResponse({
        "status": "ok",
        "transforms_applied": transforms_applied,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/alerts")
async def run_alerts(session_id: str):
    """Run data quality alert checks."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    alerts = run_all_alerts(df)

    return JSONResponse({
        "status": "ok",
        "alerts_triggered": len(alerts),
        "alerts": alerts,
    })


@app.post("/api/{session_id}/export-csv")
async def export_csv(session_id: str):
    """Export the processed dataset as CSV string."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    csv_data = df.to_csv(index=False)

    from fastapi.responses import Response
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=processed_data.csv"},
    )


@app.post("/api/duplicate-check")
async def duplicate_check(request: Request):
    """Real-time duplicate prevention — check if a record already exists."""
    body = await request.json()
    email = body.get("email", "").strip().lower()
    session_id = body.get("session_id")

    if not session_id or session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]

    # Check by email (exact match)
    email_cols = [c for c in df.columns if "email" in c.lower() and "normalized" in c.lower()]
    if not email_cols:
        email_cols = [c for c in df.columns if "email" in c.lower()]

    is_duplicate = False
    matching_records = []

    for col in email_cols:
        matches = df[df[col].apply(lambda x: str(x).lower().strip() == email if pd.notna(x) else False)]
        if len(matches) > 0:
            is_duplicate = True
            matching_records = json.loads(matches.head(3).to_json(orient="records", default_handler=str))
            break

    return JSONResponse({
        "status": "ok",
        "is_duplicate": is_duplicate,
        "matching_records": matching_records,
        "checked_email": email,
    })


@app.post("/api/webhook/enrich")
async def webhook_enrich(request: Request):
    """Webhook endpoint — enrich a single record on form submit / CRM trigger."""
    body = await request.json()

    # Create a temporary single-record DataFrame
    record = {k: v for k, v in body.items() if k != "config"}
    df = pd.DataFrame([record])

    config = _get_config()
    audit = AuditLog()

    # Run normalization
    df = normalize_dataframe(df, config)

    # Run phone normalization
    df = normalize_phones_in_dataframe(df, audit)

    # Run email validation (skip SMTP for speed)
    df = validate_dataframe(df, audit, skip_smtp=True)

    # Run ICP scoring
    df = score_icp_dataframe(df, config.get("icp"))

    # Check suppression list
    email = body.get("email", "")
    is_suppressed, suppression_reason = suppression_list.is_suppressed(email)

    result = json.loads(df.to_json(orient="records", default_handler=str))[0]
    result["is_suppressed"] = is_suppressed
    result["suppression_reason"] = suppression_reason

    return JSONResponse({
        "status": "ok",
        "enriched_record": result,
    })


@app.post("/api/suppression/add")
async def add_to_suppression(request: Request):
    """Add emails to the suppression list."""
    body = await request.json()
    emails = body.get("emails", [])
    list_type = body.get("type", "bounce")  # bounce, optout, complaint
    reason = body.get("reason", "api_import")

    for email in emails:
        if list_type == "bounce":
            suppression_list.add_bounce(email, "hard", reason)
        elif list_type == "optout":
            suppression_list.add_optout(email, reason)
        elif list_type == "complaint":
            suppression_list.add_complaint(email, reason)

    return JSONResponse({
        "status": "ok",
        "added": len(emails),
        "list_type": list_type,
        "summary": suppression_list.get_summary(),
    })


@app.get("/api/suppression/list")
async def get_suppression_list():
    """Get the current suppression list."""
    return JSONResponse({
        "status": "ok",
        "summary": suppression_list.get_summary(),
        "entries": suppression_list.export_list("all")[:100],
    })


@app.post("/api/suppression/check")
async def check_suppression(request: Request):
    """Check if an email is suppressed."""
    body = await request.json()
    email = body.get("email", "")
    is_suppressed, reason = suppression_list.is_suppressed(email)
    return JSONResponse({
        "status": "ok",
        "email": email,
        "is_suppressed": is_suppressed,
        "reason": reason,
    })


@app.post("/api/{session_id}/revenue-estimate")
async def run_revenue_estimate(session_id: str):
    """Estimate revenue from employee count and industry."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    # Find employee count column
    emp_col = None
    for col in df.columns:
        if "employee" in col.lower() and "count" in col.lower():
            emp_col = col
            break

    industry_col = None
    for col in df.columns:
        if "industry" in col.lower():
            industry_col = col
            break

    if emp_col:
        estimates = df.apply(
            lambda r: revenue_estimate_from_employees(
                r.get(emp_col),
                r.get(industry_col) if industry_col else None
            ),
            axis=1
        )
        df["estimated_revenue"] = estimates.apply(lambda x: x.get("estimated_revenue"))
        df["revenue_range"] = estimates.apply(lambda x: x.get("estimated_revenue_range"))
        df["revenue_confidence"] = estimates.apply(lambda x: x.get("confidence"))
        session["df_current"] = df

    estimated = int(df["estimated_revenue"].notna().sum()) if "estimated_revenue" in df.columns else 0

    return JSONResponse({
        "status": "ok",
        "records_estimated": estimated,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/profiling")
async def run_profiling(session_id: str):
    """Generate statistical profile of the dataset — distributions, outliers, patterns."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    profile = profile_dataframe(df)
    anomalies = detect_anomalies(df)
    patterns = detect_data_patterns(df)
    correlations = compute_correlations(df)

    return JSONResponse(_safe_json({
        "status": "ok",
        "profile": profile,
        "anomalies": anomalies,
        "patterns": patterns,
        "correlations": correlations,
    }))


@app.post("/api/{session_id}/anomalies")
async def run_anomaly_detection(session_id: str):
    """Detect statistical anomalies in the current dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    # Use original as baseline for drift detection
    baseline = session.get("df_original")
    anomalies = detect_anomalies(df, baseline)
    patterns = detect_data_patterns(df)

    return JSONResponse({
        "status": "ok",
        "anomalies_detected": len(anomalies),
        "anomalies": anomalies,
        "patterns_detected": len(patterns),
        "patterns": patterns,
    })


@app.post("/api/{session_id}/undo")
async def undo_operation(session_id: str):
    """Undo the last operation — restore previous state."""
    if session_id not in rollback_managers:
        return JSONResponse({"error": "No history available for this session"}, status_code=404)

    manager = rollback_managers[session_id]
    restored_df, info = manager.undo()

    if restored_df is None:
        return JSONResponse({"status": "error", **info}, status_code=400)

    sessions[session_id]["df_current"] = restored_df
    return JSONResponse({"status": "ok", **info})


@app.post("/api/{session_id}/redo")
async def redo_operation(session_id: str):
    """Redo a previously undone operation."""
    if session_id not in rollback_managers:
        return JSONResponse({"error": "No history available"}, status_code=404)

    manager = rollback_managers[session_id]
    restored_df, info = manager.redo()

    if restored_df is None:
        return JSONResponse({"status": "error", **info}, status_code=400)

    sessions[session_id]["df_current"] = restored_df
    return JSONResponse({"status": "ok", **info})


@app.get("/api/{session_id}/history")
async def get_history(session_id: str):
    """Get the operation history for undo/rollback."""
    if session_id not in rollback_managers:
        return JSONResponse({"status": "ok", "history": []})

    manager = rollback_managers[session_id]
    return JSONResponse({
        "status": "ok",
        "history": manager.get_history(),
        "can_undo": manager.can_undo,
        "can_redo": manager.can_redo,
    })


@app.post("/api/{session_id}/rollback")
async def rollback_to_snapshot(session_id: str, request: Request):
    """Rollback to a specific snapshot by ID."""
    if session_id not in rollback_managers:
        return JSONResponse({"error": "No history available"}, status_code=404)

    body = await request.json()
    snapshot_id = body.get("snapshot_id")
    if not snapshot_id:
        return JSONResponse({"error": "snapshot_id required"}, status_code=400)

    manager = rollback_managers[session_id]
    restored_df, info = manager.rollback_to(snapshot_id)

    if restored_df is None:
        return JSONResponse({"status": "error", **info}, status_code=400)

    sessions[session_id]["df_current"] = restored_df
    return JSONResponse({"status": "ok", **info})


@app.post("/api/{session_id}/before-after")
async def get_before_after(session_id: str):
    """Get before/after preview comparing original to current."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    before = session["df_original"]
    after = session["df_current"]

    diff = compute_before_after(before, after)
    return JSONResponse({"status": "ok", **diff})


@app.post("/api/{session_id}/contract/generate")
async def generate_contract(session_id: str):
    """Auto-generate a data contract from the current dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    contract = generate_contract_from_data(df, name=f"contract_{session_id}")
    return JSONResponse({"status": "ok", "contract": contract.to_dict()})


@app.post("/api/{session_id}/contract/validate")
async def validate_data_contract(session_id: str, request: Request):
    """Validate the current dataset against a data contract."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    try:
        body = await request.json()
    except Exception:
        body = {}
    contract_data = body.get("contract") if body else None

    df = sessions[session_id]["df_current"]

    if contract_data:
        contract = DataContract.from_dict(contract_data)
    else:
        # Auto-generate from original and validate current
        original = sessions[session_id]["df_original"]
        contract = generate_contract_from_data(original, name="auto_baseline")

    result = validate_contract(df, contract)
    return JSONResponse(_safe_json({"status": "ok", **result}))


@app.post("/api/{session_id}/identity")
async def resolve_identities(session_id: str):
    """Resolve records to persistent entity IDs in the identity graph."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    df = identity_graph.resolve_dataframe(df, source=f"session_{session_id}")
    session["df_current"] = df

    stats = identity_graph.get_stats()
    return JSONResponse({
        "status": "ok",
        "entities_resolved": int(df["entity_id"].nunique()) if "entity_id" in df.columns else 0,
        "graph_stats": stats,
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/identity/stats")
async def get_identity_stats():
    """Get identity graph statistics."""
    return JSONResponse({"status": "ok", **identity_graph.get_stats()})


@app.post("/api/identity/search")
async def search_identity(request: Request):
    """Search the identity graph by email, name, or company."""
    body = await request.json()
    query = body.get("query", "")
    results = identity_graph.search(query)
    # Ensure JSON-serializable (handle NaN, None, etc.)
    clean_results = json.loads(json.dumps(results, default=str))
    return JSONResponse({"status": "ok", "results": clean_results, "count": len(clean_results)})


@app.post("/api/{session_id}/scoring-model")
async def run_scoring_model(session_id: str, request: Request):
    """Score records using a custom or pre-built scoring model."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    model_type = body.get("model", "gtm")

    if model_type == "gtm":
        model = create_gtm_scoring_model()
    elif model_type == "data_quality":
        model = create_data_quality_scoring_model()
    elif model_type == "custom" and body.get("config"):
        model = ScoringModel.from_dict(body["config"])
    else:
        model = create_gtm_scoring_model()

    df = model.score_dataframe(df)
    session["df_current"] = df

    score_col = f"{model.name}_score"
    tier_col = f"{model.name}_tier"

    tier_dist = df[tier_col].value_counts().to_dict() if tier_col in df.columns else {}

    return JSONResponse({
        "status": "ok",
        "model": model.name,
        "avg_score": round(float(df[score_col].mean()), 1) if score_col in df.columns else 0,
        "tier_distribution": tier_dist,
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/cache/stats")
async def get_cache_stats():
    """Get verification cache statistics."""
    return JSONResponse({"status": "ok", **verification_cache.get_stats()})


@app.post("/api/cache/lookup")
async def cache_lookup(request: Request):
    """Look up a cached verification result."""
    body = await request.json()
    category = body.get("category", "email_verification")
    identifier = body.get("identifier", "")
    result = verification_cache.get(category, identifier)
    return JSONResponse({
        "status": "ok",
        "cached": result is not None,
        "result": result,
    })


@app.get("/api/{session_id}/lineage")
async def get_lineage(session_id: str):
    """Get data lineage summary."""
    return JSONResponse({"status": "ok", **lineage_tracker.get_summary()})


@app.post("/api/{session_id}/query")
async def natural_language_query(session_id: str, request: Request):
    """Natural language query — ask questions about your data in plain English."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    query = body.get("query", "")

    if not query:
        df = sessions[session_id]["df_current"]
        suggestions = get_query_suggestions(df)
        return JSONResponse({"status": "ok", "suggestions": suggestions})

    df = sessions[session_id]["df_current"]
    result = execute_query(query, df)

    return JSONResponse({"status": "ok", "query": query, **result})


@app.post("/api/{session_id}/waterfall")
async def run_waterfall_enrichment(session_id: str):
    """Run waterfall enrichment — tries multiple providers in sequence."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    waterfall = create_default_waterfall()
    enriched_df, summary = waterfall.enrich_dataframe(df, max_records=10)

    session["df_current"] = enriched_df
    return JSONResponse({
        "status": "ok",
        "summary": summary,
        "provider_stats": waterfall.get_provider_stats(),
    })


@app.post("/api/{session_id}/lookalike")
async def run_lookalike(session_id: str, request: Request):
    """Find records similar to your best customers (lookalike scoring)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    seed_filter = body.get("seed_filter")  # e.g. {"icp_tier": "A"}
    top_n = body.get("top_n", 20)

    results = find_lookalikes(df, seed_filter=seed_filter, top_n=top_n)
    segment_info = segment_by_similarity(df, seed_filter=seed_filter)

    return JSONResponse({
        "status": "ok",
        "lookalikes": json.loads(results.to_json(orient="records", default_handler=str)),
        "segment_info": segment_info,
    })


@app.post("/api/scheduler/create")
async def create_schedule(request: Request):
    """Create a recurring enrichment schedule."""
    body = await request.json()
    name = body.get("name", "default_schedule")
    interval = body.get("interval", "daily")
    stages = body.get("stages") or body.get("operations")

    schedule = scheduler.add_schedule(name, interval, stages)
    return JSONResponse({"status": "ok", "schedule": schedule.to_dict()})


@app.get("/api/scheduler/list")
async def list_schedules():
    """List all enrichment schedules."""
    return JSONResponse({
        "status": "ok",
        "schedules": scheduler.list_schedules(),
        "stats": scheduler.get_stats(),
    })


@app.delete("/api/scheduler/{schedule_id}")
async def delete_schedule(schedule_id: str):
    """Delete a schedule."""
    removed = scheduler.remove_schedule(schedule_id)
    return JSONResponse({"status": "ok", "removed": removed})


@app.post("/api/auth/keys/create")
async def create_api_key(request: Request):
    """Create a new API key."""
    body = await request.json()
    name = body.get("name", "default")
    scopes = body.get("scopes", ["read", "write"])
    rate_limit = body.get("rate_limit", 100)

    key = api_key_manager.create_key(name, scopes, rate_limit)
    return JSONResponse({
        "status": "ok",
        "api_key": key,
        "message": "Store this key safely — it won't be shown again",
    })


@app.get("/api/auth/keys")
async def list_api_keys():
    """List all API keys (without values)."""
    return JSONResponse({"status": "ok", "keys": api_key_manager.list_keys()})


@app.post("/api/auth/keys/validate")
async def validate_api_key(request: Request):
    """Validate an API key."""
    body = await request.json()
    key = body.get("key", "")
    is_valid, info = api_key_manager.validate_key(key)
    return JSONResponse({
        "status": "ok",
        "valid": is_valid,
        "info": {"name": info.get("name"), "scopes": info.get("scopes")} if is_valid else info,
    })


@app.post("/api/{session_id}/suppress")
async def suppress_records(session_id: str, request: Request):
    """Suppress records matching rules (bounce, competitor, etc.)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    body = await request.json()
    rules = body.get("rules", [])

    suppressed_count = 0
    for rule in rules:
        field = rule.get("field", "")
        condition = rule.get("condition", "contains")
        value = rule.get("value", "")

        if field not in df.columns:
            continue

        if condition == "contains":
            mask = df[field].astype(str).str.contains(value, case=False, na=False)
        elif condition == "equals":
            mask = df[field].astype(str).str.lower() == value.lower()
        elif condition == "starts_with":
            mask = df[field].astype(str).str.startswith(value)
        else:
            continue

        suppressed_count += int(mask.sum())
        df = df[~mask]

    session["df_current"] = df
    session["stages_completed"].append("suppress")

    return JSONResponse({
        "status": "ok",
        "records_suppressed": suppressed_count,
        "records_remaining": len(df),
    })


@app.post("/api/{session_id}/pipeline")
async def run_pipeline(session_id: str):
    """Run the full governance pipeline (alias for run-all)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    config = _get_config()
    audit = session["audit"]

    def _dedup_cols(df):
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]
        return df

    # Normalize
    session["df_current"] = _dedup_cols(normalize_dataframe(session["df_current"].copy(), config))
    session["stages_completed"].append("normalize")

    # Deduplicate
    df, dedup_stats = deduplicate(session["df_current"].copy(), config)
    session["df_current"] = _dedup_cols(df)
    session["stages_completed"].append("deduplicate")

    # Validate
    session["df_current"] = _dedup_cols(validate_dataframe(session["df_current"].copy(), audit, skip_smtp=True))
    session["stages_completed"].append("validate")

    # Score
    session["df_current"] = _dedup_cols(score_dataset(session["df_current"].copy(), config))
    session["stages_completed"].append("score")

    # ICP
    session["df_current"] = _dedup_cols(score_icp_dataframe(session["df_current"].copy(), config.get("icp")))
    session["stages_completed"].append("icp")

    # Monitor
    session["df_current"] = _dedup_cols(detect_stale_records(session["df_current"].copy()))
    session["stages_completed"].append("monitor")

    df = session["df_current"]
    return JSONResponse({
        "status": "ok",
        "records": len(df),
        "stages_completed": session["stages_completed"],
        "dedup": dedup_stats,
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/governance-report")
async def governance_report(session_id: str):
    """Generate a comprehensive governance report for the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]
    original = session["df_original"]

    # Compute summary metrics
    report = {
        "session_id": session_id,
        "records": len(df),
        "original_records": len(original),
        "columns": len(df.columns),
        "stages_completed": session["stages_completed"],
        "completeness": round(1 - df.isna().sum().sum() / (len(df) * len(df.columns)), 4) if len(df) > 0 else 0,
        "duplicate_rate": round(df.duplicated().sum() / len(df), 4) if len(df) > 0 else 0,
        "null_columns": [c for c in df.columns if df[c].isna().all()],
        "pii_columns": [c for c in df.columns if any(k in c.lower() for k in ["email", "phone", "ssn", "name"])],
        "stats": {k: v for k, v in session["stats"].items() if isinstance(v, (dict, list, str, int, float))},
    }

    return JSONResponse({"status": "ok", "report": _safe_json(report)})


@app.post("/api/{session_id}/column-mapping")
async def apply_column_mapping(session_id: str, request: Request):
    """Rename columns using a mapping dict."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    mappings = body.get("mappings", {})

    session = sessions[session_id]
    df = session["df_current"]

    # Only rename columns that exist
    valid_mappings = {k: v for k, v in mappings.items() if k in df.columns}
    df = df.rename(columns=valid_mappings)
    session["df_current"] = df

    return JSONResponse({
        "status": "ok",
        "renamed": valid_mappings,
        "columns": list(df.columns),
    })


@app.post("/api/{session_id}/segment")
async def create_segment(session_id: str, request: Request):
    """Create a segment based on filter rules."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]
    body = await request.json()
    rules = body.get("rules", [])

    mask = pd.Series(True, index=df.index)
    for rule in rules:
        field = rule.get("field", "")
        operator = rule.get("operator", "==")
        value = rule.get("value")

        if field not in df.columns:
            continue

        col = pd.to_numeric(df[field], errors="coerce") if operator in (">=", "<=", ">", "<") else df[field]

        if operator == ">=":
            mask &= col >= float(value)
        elif operator == "<=":
            mask &= col <= float(value)
        elif operator == ">":
            mask &= col > float(value)
        elif operator == "<":
            mask &= col < float(value)
        elif operator == "==":
            mask &= df[field].astype(str) == str(value)
        elif operator == "contains":
            mask &= df[field].astype(str).str.contains(str(value), case=False, na=False)

    segment_df = df[mask]
    return JSONResponse({
        "status": "ok",
        "segment_size": len(segment_df),
        "total_records": len(df),
        "segment_rate": round(len(segment_df) / len(df), 4) if len(df) > 0 else 0,
        "preview": json.loads(segment_df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/audit-log")
async def get_audit_log(session_id: str):
    """Get the full audit log for this session."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    return JSONResponse({
        "status": "ok",
        "total_entries": len(session["audit"].entries),
        "summary": session["audit"].summary,
        "entries": session["audit"].entries[-100:],
    })


@app.get("/api/{session_id}/stats")
async def get_session_stats(session_id: str):
    """Get summary statistics for the session."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    stats = {
        "records": len(df),
        "columns": len(df.columns),
        "completeness": round(1 - df.isna().sum().sum() / (len(df) * len(df.columns)), 4) if len(df) > 0 else 0,
        "duplicate_rows": int(df.duplicated().sum()),
        "null_columns": int(sum(1 for c in df.columns if df[c].isna().all())),
        "stages_completed": session["stages_completed"],
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        "dtypes": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
    }

    return JSONResponse({"status": "ok", **stats})


@app.get("/api/{session_id}/pii-scan")
async def pii_scan(session_id: str):
    """Scan dataset for PII (personally identifiable information)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    pii_results = detect_pii_columns(df)

    return JSONResponse({
        "status": "ok",
        "pii_columns": pii_results,
        "total_pii_fields": len(pii_results),
        "risk_level": "high" if len(pii_results) > 3 else "medium" if len(pii_results) > 0 else "low",
    })


@app.get("/api/{session_id}/health-score")
async def get_health_score(session_id: str):
    """Compute and return the data health score."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    validation_results = session["stats"].get("validation")
    compliance_report = session["stats"].get("compliance")
    health = compute_health_score(df, validation_results, compliance_report)

    return JSONResponse({"status": "ok", "health": health})


@app.get("/api/{session_id}/field-stats")
async def field_stats(session_id: str):
    """Get per-field statistics (null rates, unique counts, types)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    fields = []
    for col in df.columns:
        fields.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isna().sum()),
            "null_rate": round(float(df[col].isna().mean()), 4),
            "unique_count": int(df[col].nunique()),
            "unique_rate": round(df[col].nunique() / len(df), 4) if len(df) > 0 else 0,
            "sample_values": [str(v) for v in df[col].dropna().head(3).tolist()],
        })

    return JSONResponse({"status": "ok", "fields": fields, "total_fields": len(fields)})


@app.post("/api/{session_id}/custom-rules")
async def run_custom_rules(session_id: str, request: Request):
    """Run custom validation rules against the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    rules = body.get("rules", [])
    df = sessions[session_id]["df_current"]

    results = []
    for rule in rules:
        field = rule.get("field", "")
        rule_type = rule.get("rule", "not_empty")

        if field not in df.columns:
            results.append({"field": field, "rule": rule_type, "status": "skipped", "reason": "field not found"})
            continue

        if rule_type == "not_empty":
            violations = int(df[field].isna().sum() + (df[field].astype(str).str.strip() == "").sum())
            passing = len(df) - violations
        elif rule_type == "unique":
            violations = int(df[field].duplicated().sum())
            passing = len(df) - violations
        elif rule_type == "no_nulls":
            violations = int(df[field].isna().sum())
            passing = len(df) - violations
        else:
            violations = 0
            passing = len(df)

        results.append({
            "field": field,
            "rule": rule_type,
            "status": "pass" if violations == 0 else "fail",
            "violations": violations,
            "passing": passing,
            "pass_rate": round(passing / len(df), 4) if len(df) > 0 else 0,
        })

    all_passing = all(r["status"] == "pass" for r in results)
    return JSONResponse({
        "status": "ok",
        "overall": "pass" if all_passing else "fail",
        "rules_checked": len(results),
        "results": results,
    })


@app.post("/api/compare")
async def compare_sessions(request: Request):
    """Compare two or more sessions side by side."""
    body = await request.json()
    session_ids = body.get("session_ids", [])

    comparisons = []
    for sid in session_ids:
        if sid not in sessions:
            continue
        df = sessions[sid]["df_current"]
        comparisons.append({
            "session_id": sid,
            "records": len(df),
            "columns": len(df.columns),
            "completeness": round(1 - df.isna().sum().sum() / (len(df) * len(df.columns)), 4) if len(df) > 0 else 0,
            "duplicate_rows": int(df.duplicated().sum()),
            "stages_completed": sessions[sid]["stages_completed"],
        })

    return JSONResponse({"status": "ok", "comparisons": comparisons})


@app.post("/api/{session_id}/retention/evaluate")
async def evaluate_retention(session_id: str):
    """Evaluate retention policies against the current dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]

    # Add default policies if none exist
    if not retention_manager.policies:
        retention_manager.get_default_policies()

    report = retention_manager.evaluate(df)
    return JSONResponse({"status": "ok", **report})


@app.post("/api/{session_id}/retention/enforce")
async def enforce_retention(session_id: str):
    """Enforce retention policies (flag/delete/anonymize expired records)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    if not retention_manager.policies:
        retention_manager.get_default_policies()

    df, summary = retention_manager.enforce(df)
    session["df_current"] = df

    return JSONResponse({"status": "ok", **summary})


@app.post("/api/retention/policies")
async def manage_retention_policies(request: Request):
    """Add or list retention policies."""
    body = await request.json()
    action = body.get("action", "list")

    if action == "add":
        name = body.get("name", "custom_policy")
        field = body.get("field", "last_updated")
        max_age_days = body.get("max_age_days", 90)
        policy_action = body.get("policy_action", "flag")
        policy = retention_manager.add_policy(name, field, max_age_days, policy_action)
        return JSONResponse({"status": "ok", "policy": policy.to_dict()})
    elif action == "remove":
        name = body.get("name", "")
        removed = retention_manager.remove_policy(name)
        return JSONResponse({"status": "ok", "removed": removed})
    else:
        return JSONResponse({"status": "ok", "policies": retention_manager.list_policies()})


@app.post("/api/{session_id}/lookup/apply")
async def apply_lookup(session_id: str, request: Request):
    """Apply a lookup table to standardize field values."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    table_name = body.get("table", "country")
    column = body.get("column", "")

    session = sessions[session_id]
    df = session["df_current"]

    if column and table_name:
        df = lookup_manager.apply_table(df, table_name, column)
    else:
        df, applied = lookup_manager.apply_all_defaults(df)

    session["df_current"] = df
    return JSONResponse({
        "status": "ok",
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/lookup/tables")
async def list_lookup_tables():
    """List all available lookup tables."""
    return JSONResponse({"status": "ok", "tables": lookup_manager.list_tables()})


@app.post("/api/lookup/tables")
async def create_lookup_table(request: Request):
    """Create a custom lookup table."""
    body = await request.json()
    name = body.get("name", "custom")
    mappings = body.get("mappings", {})
    case_sensitive = body.get("case_sensitive", False)

    table = lookup_manager.create_table(name, mappings, case_sensitive)
    return JSONResponse({"status": "ok", "table": table.to_dict()})


@app.get("/api/{session_id}/drift")
async def detect_schema_drift(session_id: str):
    """Detect schema drift between original and current dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    original = session["df_original"]
    current = session["df_current"]

    drift = drift_detector.detect_drift_between(original, current)
    return JSONResponse({"status": "ok", **drift})


@app.post("/api/{session_id}/drift/snapshot")
async def capture_drift_snapshot(session_id: str, request: Request):
    """Capture a schema snapshot for future drift comparison."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    label = body.get("label", f"snapshot_{session_id}")

    df = sessions[session_id]["df_current"]
    snapshot = drift_detector.capture(df, label)

    return JSONResponse({"status": "ok", "snapshot": snapshot.to_dict()})


@app.post("/api/{session_id}/bulk/update")
async def run_bulk_update(session_id: str, request: Request):
    """Bulk update a field value with optional condition."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    field = body.get("field", "")
    value = body.get("value")
    condition = body.get("condition")

    session = sessions[session_id]
    df, affected = bulk_update(session["df_current"], field, value, condition)
    session["df_current"] = df

    return JSONResponse({"status": "ok", "records_affected": affected})


@app.post("/api/{session_id}/bulk/clear")
async def run_bulk_clear(session_id: str, request: Request):
    """Bulk clear (nullify) field values."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    fields = body.get("fields", [])
    condition = body.get("condition")

    session = sessions[session_id]
    df, affected = bulk_clear(session["df_current"], fields, condition)
    session["df_current"] = df

    return JSONResponse({"status": "ok", "records_affected": affected})


@app.post("/api/{session_id}/bulk/transform")
async def run_bulk_transform(session_id: str, request: Request):
    """Apply a transformation to a field (uppercase, lowercase, trim, etc.)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    field = body.get("field", "")
    operation = body.get("operation", "trim")
    params = body.get("params", {})

    session = sessions[session_id]
    df, affected = bulk_transform(session["df_current"], field, operation, params)
    session["df_current"] = df

    return JSONResponse({"status": "ok", "operation": operation, "records_affected": affected})


@app.post("/api/{session_id}/routing")
async def route_leads(session_id: str, request: Request):
    """Route leads to owners based on rules, territories, or round-robin."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}

    # Configure routing if provided
    if body.get("rules"):
        for rule in body["rules"]:
            routing_engine.add_rule(
                rule.get("name", "rule"),
                rule.get("owner", "unassigned"),
                rule.get("conditions", []),
                rule.get("priority", 0),
            )

    if body.get("round_robin"):
        routing_engine.set_round_robin(body["round_robin"])

    session = sessions[session_id]
    df = routing_engine.route_dataframe(session["df_current"])
    session["df_current"] = df

    distribution = routing_engine.get_distribution(df)
    return JSONResponse({
        "status": "ok",
        "distribution": distribution,
        "stats": routing_engine.get_stats(),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/computed-columns")
async def add_computed_columns(session_id: str, request: Request):
    """Add computed/AI columns to the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    column_type = body.get("type", "completeness")
    name = body.get("name", "computed_column")
    config = body.get("config", {})

    session = sessions[session_id]
    df = session["df_current"]

    if column_type == "formula":
        df = add_formula_column(df, name, config.get("expression", ""))
    elif column_type == "conditional":
        df = add_conditional_column(df, name, config.get("rules", []), config.get("default"))
    elif column_type == "pattern":
        df = add_pattern_column(df, name, config.get("source_field", ""), config.get("patterns", {}))
    elif column_type == "bucket":
        df = add_bucket_column(df, name, config.get("source_field", ""), config.get("buckets", []))
    elif column_type == "completeness":
        df = add_completeness_column(df, name, config.get("fields"))
    elif column_type == "recency":
        df = add_recency_column(df, name, config.get("date_field"))
    else:
        return JSONResponse({"error": f"Unknown column type: {column_type}"}, status_code=400)

    session["df_current"] = df
    return JSONResponse({
        "status": "ok",
        "column_added": name,
        "type": column_type,
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/signals")
async def detect_signals(session_id: str, request: Request):
    """Detect buying signals in the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}

    # Add custom signals if provided
    if body.get("custom_signals"):
        for sig in body["custom_signals"]:
            signal_engine.add_signal(
                sig.get("name", "custom"),
                sig.get("type", "field_threshold"),
                sig.get("config", {}),
                sig.get("weight", 1.0),
            )

    session = sessions[session_id]
    df = signal_engine.detect_signals(session["df_current"])
    session["df_current"] = df

    summary = signal_engine.get_signal_summary(df)
    return JSONResponse(_safe_json({
        "status": "ok",
        **summary,
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    }))


@app.get("/api/signals/list")
async def list_signals():
    """List all configured signal definitions."""
    return JSONResponse({"status": "ok", "signals": signal_engine.list_signals()})


@app.post("/api/{session_id}/export-format")
async def export_format(session_id: str, request: Request):
    """Export data in various formats (JSON, CSV, SQL, HubSpot, Salesforce)."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    fmt = body.get("format", "json")
    df = sessions[session_id]["df_current"]

    if fmt == "csv":
        data = export_csv(df)
        return JSONResponse({"status": "ok", "format": "csv", "data": data})
    elif fmt == "json":
        data = json.loads(export_json(df))
        return JSONResponse({"status": "ok", "format": "json", "data": data})
    elif fmt == "jsonl":
        data = export_jsonl(df)
        return JSONResponse({"status": "ok", "format": "jsonl", "lines": len(data.split("\n")), "data": data[:5000]})
    elif fmt == "sql":
        table = body.get("table_name", "leads")
        data = export_sql_inserts(df.head(20), table)
        return JSONResponse({"status": "ok", "format": "sql", "preview": data, "total_records": len(df)})
    elif fmt == "hubspot":
        data = export_hubspot_ready(df)
        return JSONResponse({"status": "ok", "format": "hubspot", "records": len(data), "preview": data[:5]})
    elif fmt == "salesforce":
        obj_type = body.get("object_type", "Lead")
        data = export_salesforce_ready(df, obj_type)
        return JSONResponse({"status": "ok", "format": "salesforce", "records": len(data), "preview": data[:5]})
    elif fmt == "summary":
        return JSONResponse({"status": "ok", **get_export_summary(df)})
    else:
        return JSONResponse({"error": f"Unknown format: {fmt}"}, status_code=400)


@app.post("/api/{session_id}/sandbox/create")
async def create_sandbox(session_id: str):
    """Create a sandbox copy of the current dataset for safe testing."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    sandbox_id = sandbox_manager.create(df, f"sandbox_{session_id}")

    return JSONResponse({
        "status": "ok",
        "sandbox_id": sandbox_id,
        "records": len(df),
        "message": "Sandbox created. Changes here won't affect your live data.",
    })


@app.get("/api/sandbox/list")
async def list_sandboxes():
    """List all active sandboxes."""
    return JSONResponse({"status": "ok", "sandboxes": sandbox_manager.list_sandboxes()})


@app.post("/api/sandbox/{sandbox_id}/commit")
async def commit_sandbox(sandbox_id: str, request: Request):
    """Commit sandbox changes back to the session."""
    sandbox = sandbox_manager.get(sandbox_id)
    if not sandbox:
        return JSONResponse({"error": "Sandbox not found"}, status_code=404)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    target_session = body.get("session_id", "")

    if target_session and target_session in sessions:
        sessions[target_session]["df_current"] = sandbox.commit()
        sandbox_manager.delete(sandbox_id)
        return JSONResponse({"status": "ok", "committed_to": target_session, "records": len(sessions[target_session]["df_current"])})

    return JSONResponse({"status": "ok", "summary": sandbox.get_summary()})


@app.get("/api/sandbox/{sandbox_id}/diff")
async def sandbox_diff(sandbox_id: str):
    """Get diff between sandbox and original."""
    sandbox = sandbox_manager.get(sandbox_id)
    if not sandbox:
        return JSONResponse({"error": "Sandbox not found"}, status_code=404)

    return JSONResponse({"status": "ok", **sandbox.diff()})


@app.get("/api/{session_id}/dedup-stats")
async def get_dedup_stats(session_id: str):
    """Get deduplication statistics and analysis."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    analysis = dedup_stats.analyze_duplicates(df)
    summary = dedup_stats.get_summary()

    return JSONResponse({"status": "ok", "analysis": analysis, "history": summary})


@app.post("/api/{session_id}/territory/assign")
async def assign_territories(session_id: str, request: Request):
    """Assign records to territories based on configured rules."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}

    # Configure territories if provided
    if body.get("territories"):
        for t in body["territories"]:
            territory_manager.add_territory(
                t.get("name", "territory"),
                t.get("owner", "unassigned"),
                t.get("criteria", {}),
            )

    session = sessions[session_id]
    df = territory_manager.assign_territories(session["df_current"])
    session["df_current"] = df

    distribution = territory_manager.get_distribution(df)
    return JSONResponse({"status": "ok", **distribution})


@app.post("/api/{session_id}/territory/transfer")
async def transfer_territory(session_id: str, request: Request):
    """Bulk transfer records from one owner to another."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    from_owner = body.get("from", "")
    to_owner = body.get("to", "")

    session = sessions[session_id]
    df, affected = territory_manager.bulk_transfer(session["df_current"], from_owner, to_owner)
    session["df_current"] = df

    return JSONResponse({"status": "ok", "records_transferred": affected, "from": from_owner, "to": to_owner})


@app.get("/api/territory/list")
async def list_territories():
    """List all configured territories."""
    return JSONResponse({"status": "ok", "territories": territory_manager.list_territories()})


@app.post("/api/webhooks/register")
async def register_webhook(request: Request):
    """Register an outbound webhook."""
    body = await request.json()
    webhook = webhook_manager.register(
        name=body.get("name", "webhook"),
        url=body.get("url", ""),
        events=body.get("events", ["*"]),
        secret=body.get("secret"),
        headers=body.get("headers"),
    )
    return JSONResponse({"status": "ok", "webhook": webhook.to_dict()})


@app.get("/api/webhooks/list")
async def list_webhooks():
    """List all registered webhooks."""
    return JSONResponse({"status": "ok", "webhooks": webhook_manager.list_webhooks(), "stats": webhook_manager.get_stats()})


@app.post("/api/webhooks/test")
async def test_webhook(request: Request):
    """Send a test event to all matching webhooks."""
    body = await request.json()
    event = body.get("event", "test.ping")
    payload = body.get("payload", {"message": "Test webhook delivery"})

    deliveries = webhook_manager.dispatch_event(event, payload)
    return JSONResponse({"status": "ok", "deliveries": len(deliveries), "details": deliveries})


@app.get("/api/webhooks/events")
async def webhook_events():
    """Get webhook event log."""
    return JSONResponse({"status": "ok", "events": webhook_manager.get_event_log(), "supported": WebhookManager.SUPPORTED_EVENTS})


@app.post("/api/dsar/create")
async def create_dsar(request: Request):
    """Create a DSAR (Data Subject Access Request)."""
    body = await request.json()
    email = body.get("email", "")
    request_type = body.get("type", "access")
    reason = body.get("reason", "")

    req = dsar_manager.create_request(email, request_type, reason)
    return JSONResponse({"status": "ok", "request": req.to_dict()})


@app.post("/api/dsar/{request_id}/process")
async def process_dsar(request_id: str, request: Request):
    """Process a DSAR request against a session's data."""
    body = await request.json()
    session_id = body.get("session_id", "")

    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    req = dsar_manager._find_request(request_id)
    if not req:
        return JSONResponse({"error": "DSAR request not found"}, status_code=404)

    if req.request_type == "access":
        result = dsar_manager.process_access_request(request_id, df)
    elif req.request_type == "deletion":
        df, result = dsar_manager.process_deletion_request(request_id, df)
        sessions[session_id]["df_current"] = df
    elif req.request_type == "portability":
        result = dsar_manager.process_portability_request(request_id, df)
    else:
        result = {"message": f"Unsupported type: {req.request_type}"}

    return JSONResponse({"status": "ok", **_safe_json(result)})


@app.get("/api/dsar/list")
async def list_dsar():
    """List all DSAR requests."""
    return JSONResponse({"status": "ok", "requests": dsar_manager.list_requests(), "stats": dsar_manager.get_stats()})


@app.post("/api/{session_id}/job-changes")
async def detect_job_changes(session_id: str, request: Request):
    """Detect job changes by comparing against baseline."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    action = body.get("action", "detect")

    session = sessions[session_id]
    df = session["df_current"]

    if action == "baseline":
        job_change_detector.load_baseline(df)
        return JSONResponse({"status": "ok", "contacts_tracked": len(job_change_detector.historical)})
    else:
        # If no baseline, load original as baseline first
        if not job_change_detector.historical:
            job_change_detector.load_baseline(session["df_original"])

        changes = job_change_detector.detect_changes(df)
        return JSONResponse({
            "status": "ok",
            "changes_detected": len(changes),
            "changes": changes[:20],
            "stats": job_change_detector.get_stats(),
        })


@app.get("/api/rbac/roles")
async def list_rbac_roles():
    """List all RBAC roles."""
    return JSONResponse({"status": "ok", "roles": rbac_manager.list_roles()})


@app.post("/api/rbac/users")
async def manage_rbac_users(request: Request):
    """Create or list users."""
    body = await request.json()
    action = body.get("action", "list")

    if action == "create":
        user = rbac_manager.create_user(
            body.get("user_id", ""),
            body.get("name", ""),
            body.get("email", ""),
            body.get("roles", ["viewer"]),
        )
        return JSONResponse({"status": "ok", "user": user.to_dict()})
    elif action == "assign_role":
        success = rbac_manager.assign_role(body.get("user_id", ""), body.get("role", ""))
        return JSONResponse({"status": "ok", "assigned": success})
    elif action == "check_permission":
        allowed = rbac_manager.check_permission(body.get("user_id", ""), body.get("permission", ""))
        return JSONResponse({"status": "ok", "allowed": allowed})
    else:
        return JSONResponse({"status": "ok", "users": rbac_manager.list_users(), "stats": rbac_manager.get_stats()})


@app.get("/api/{session_id}/review-queue")
async def get_review_queue(session_id: str):
    """Get pending duplicate pairs for human review."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]

    # Generate review items if queue is empty
    if not review_queue.get_pending():
        review_queue.generate_from_dataframe(df)

    return JSONResponse({
        "status": "ok",
        "pending": review_queue.get_pending(10),
        "stats": review_queue.get_stats(),
    })


@app.post("/api/review-queue/decide")
async def decide_review(request: Request):
    """Make a decision on a review queue item (merge/skip/not_duplicate)."""
    body = await request.json()
    item_id = body.get("id", "")
    decision = body.get("decision", "skipped")
    decided_by = body.get("user", "anonymous")

    success = review_queue.decide(item_id, decision, decided_by)
    return JSONResponse({"status": "ok", "decided": success, "remaining": len(review_queue.get_pending())})


@app.get("/api/{session_id}/recommendations")
async def get_recommendations(session_id: str):
    """Get AI-powered data quality recommendations."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    recs = generate_recommendations(df)
    quality = generate_quality_score(recs)

    return JSONResponse({
        "status": "ok",
        "quality_assessment": quality,
        "recommendations": recs,
        "total_recommendations": len(recs),
    })


@app.get("/api/{session_id}/score-explanations")
async def get_score_explanations(session_id: str):
    """Get detailed explanations for why records received their scores."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    explanations = scoring_audit.explain_scores(df)

    return JSONResponse({
        "status": "ok",
        "explanations": explanations,
        "total": len(explanations),
    })


@app.get("/api/{session_id}/deliverability")
async def get_deliverability(session_id: str):
    """Get email deliverability dashboard data."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    report = analyze_deliverability(df)

    return JSONResponse({"status": "ok", **_safe_json(report)})


@app.get("/api/{session_id}/profiling")
async def get_profiling(session_id: str):
    """GET version of profiling endpoint."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    profile = profile_dataframe(df)
    patterns = detect_data_patterns(df)

    return JSONResponse(_safe_json({
        "status": "ok",
        "profile": profile,
        "patterns": patterns,
    }))


@app.get("/api/{session_id}/anomalies")
async def get_anomalies(session_id: str):
    """GET version of anomaly detection."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]
    baseline = session.get("df_original")
    anomalies = detect_anomalies(df, baseline)

    return JSONResponse({
        "status": "ok",
        "anomalies_detected": len(anomalies),
        "anomalies": anomalies,
    })


@app.get("/api/{session_id}/contract/generate")
async def get_contract(session_id: str):
    """GET version — auto-generate a data contract."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    contract = generate_contract_from_data(df, name=f"contract_{session_id}")
    return JSONResponse({"status": "ok", "contract": contract.to_dict()})


# --- Import Cleansing Endpoints ---

@app.post("/api/{session_id}/import-cleanse")
async def run_import_cleanse(session_id: str):
    """Apply import cleansing rules to the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_cleaned, report = import_cleanser.cleanse(df)
    sessions[session_id]["df_current"] = df_cleaned

    return JSONResponse(_safe_json({
        "status": "ok",
        "report": report,
        "rows_before": len(df),
        "rows_after": len(df_cleaned),
    }))


@app.get("/api/{session_id}/import-cleanse")
async def get_import_cleanse(session_id: str):
    """GET version of import cleanse."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_cleaned, report = import_cleanser.cleanse(df)
    sessions[session_id]["df_current"] = df_cleaned

    return JSONResponse(_safe_json({
        "status": "ok",
        "report": report,
        "rows_before": len(df),
        "rows_after": len(df_cleaned),
    }))


# --- TLD Country Endpoints ---

@app.post("/api/{session_id}/tld-country")
async def run_tld_country(session_id: str):
    """Populate country from email domain TLD."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_enriched, report = populate_country_from_email(df)
    sessions[session_id]["df_current"] = df_enriched

    return JSONResponse(_safe_json({
        "status": "ok",
        "report": report,
    }))


@app.get("/api/{session_id}/tld-country")
async def get_tld_country(session_id: str):
    """GET version of TLD country enrichment."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_enriched, report = populate_country_from_email(df)
    sessions[session_id]["df_current"] = df_enriched

    return JSONResponse(_safe_json({
        "status": "ok",
        "report": report,
    }))


# --- Consent Management Endpoints ---

@app.post("/api/consent/record")
async def record_consent(request: Request):
    """Record consent for a contact/channel."""
    body = await request.json()
    email = body.get("email")
    channel = body.get("channel", "email")
    status = body.get("status", "opted_in")
    source = body.get("source", "api")

    if not email:
        return JSONResponse({"error": "email is required"}, status_code=400)

    record = consent_manager.record_consent(email, channel, status, source)
    return JSONResponse({"status": "ok", "consent": record.to_dict()})


@app.post("/api/consent/bulk-opt-in")
async def bulk_opt_in(request: Request):
    """Bulk opt-in emails."""
    body = await request.json()
    emails = body.get("emails", [])
    channel = body.get("channel", "email")
    source = body.get("source", "import")

    count = consent_manager.record_bulk_opt_in(emails, channel, source)
    return JSONResponse({"status": "ok", "opted_in": count})


@app.post("/api/consent/bulk-opt-out")
async def bulk_opt_out(request: Request):
    """Bulk opt-out emails."""
    body = await request.json()
    emails = body.get("emails", [])
    channel = body.get("channel", "email")
    source = body.get("source", "unsubscribe")

    count = consent_manager.record_bulk_opt_out(emails, channel, source)
    return JSONResponse({"status": "ok", "opted_out": count})


@app.get("/api/consent/check/{email}")
async def check_consent(email: str, channel: str = "email"):
    """Check consent status for a contact."""
    result = consent_manager.check_consent(email, channel)
    return JSONResponse(result)


@app.get("/api/consent/contact/{email}")
async def get_contact_consents(email: str):
    """Get all consent records for a contact."""
    consents = consent_manager.get_contact_consents(email)
    return JSONResponse({"email": email, "consents": consents})


@app.post("/api/{session_id}/consent/apply")
async def apply_consent_to_session(session_id: str):
    """Apply consent status columns to session DataFrame."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_with_consent = consent_manager.apply_to_dataframe(df)
    sessions[session_id]["df_current"] = df_with_consent

    return JSONResponse({
        "status": "ok",
        "columns_added": [c for c in df_with_consent.columns if c not in df.columns],
    })


@app.post("/api/{session_id}/consent/filter")
async def filter_contactable(session_id: str, request: Request):
    """Filter to only contactable records."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    channel = body.get("channel", "email")

    df = sessions[session_id]["df_current"]
    df_filtered = consent_manager.filter_contactable(df, channel)

    return JSONResponse({
        "status": "ok",
        "total_records": len(df),
        "contactable_records": len(df_filtered),
        "filtered_out": len(df) - len(df_filtered),
    })


# --- Predictive Scoring Endpoints ---

@app.post("/api/{session_id}/predictive-score")
async def run_predictive_score(session_id: str, request: Request):
    """Train and apply predictive scoring."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    target_col = body.get("target_col")

    df = sessions[session_id]["df_current"]
    df_scored, summary = auto_score(df, target_col)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({
        "status": "ok",
        "summary": summary,
    }))


@app.get("/api/{session_id}/predictive-score")
async def get_predictive_score(session_id: str):
    """GET version — train and apply predictive scoring with defaults."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored, summary = auto_score(df)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({
        "status": "ok",
        "summary": summary,
    }))


@app.get("/api/predictive-score/model")
async def get_predictive_model():
    """Get current predictive model info."""
    return JSONResponse(_safe_json(predictive_scorer.get_model_info()))


# --- Documentation Endpoints ---

@app.get("/api/{session_id}/documentation")
async def get_documentation(session_id: str):
    """Generate dataset documentation."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    doc = generate_dataset_documentation(df, name=f"session_{session_id}")

    return JSONResponse(_safe_json({
        "status": "ok",
        "documentation": doc,
    }))


@app.get("/api/{session_id}/data-dictionary")
async def get_data_dictionary(session_id: str):
    """Generate a markdown data dictionary."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    markdown = generate_data_dictionary(df)

    return JSONResponse({
        "status": "ok",
        "format": "markdown",
        "data_dictionary": markdown,
    })


# --- Tombstone/Archive Endpoints ---

@app.get("/api/tombstones")
async def list_tombstones():
    """List recent tombstone records."""
    return JSONResponse({
        "status": "ok",
        "records": tombstone_manager.list_recent(50),
        "stats": tombstone_manager.get_stats(),
    })


@app.get("/api/tombstones/search")
async def search_tombstones(email: str = None, query: str = None):
    """Search tombstone records."""
    results = tombstone_manager.search(email=email, query=query)
    return JSONResponse({"status": "ok", "results": results, "count": len(results)})


@app.post("/api/tombstones/recover/{tombstone_id}")
async def recover_tombstone(tombstone_id: str):
    """Recover a tombstoned record."""
    data = tombstone_manager.recover(tombstone_id)
    if data is None:
        return JSONResponse({"error": "Tombstone not found"}, status_code=404)
    return JSONResponse(_safe_json({"status": "ok", "recovered_data": data}))


@app.post("/api/tombstones/purge")
async def purge_tombstones(request: Request):
    """Purge expired tombstones."""
    body = await request.json()
    max_age_days = body.get("max_age_days", 365)
    purged = tombstone_manager.purge_expired(max_age_days)
    return JSONResponse({"status": "ok", "purged_count": purged})


@app.post("/api/{session_id}/tombstone-archive")
async def archive_to_tombstone(session_id: str, request: Request):
    """Archive specific rows to tombstone."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    indices = body.get("indices", [])
    reason = body.get("reason", "manual_archive")
    action = body.get("action", "deleted")

    df = sessions[session_id]["df_current"]
    count = tombstone_manager.archive_dataframe_rows(df, indices, reason, action)

    # Remove archived rows
    df = df.drop(index=[i for i in indices if i in df.index])
    sessions[session_id]["df_current"] = df

    return JSONResponse({
        "status": "ok",
        "archived_count": count,
        "remaining_rows": len(df),
    })


# --- Duplicate Prevention Endpoints ---

@app.post("/api/{session_id}/duplicate-check")
async def check_duplicate(session_id: str, request: Request):
    """Check if a record would be a duplicate."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    record = body.get("record", body)
    df = sessions[session_id]["df_current"]
    result = duplicate_blocker.check_record(record, df)

    return JSONResponse(_safe_json({"status": "ok", **result}))


@app.post("/api/{session_id}/duplicate-check-batch")
async def check_duplicate_batch(session_id: str, request: Request):
    """Check a batch of records for duplicates."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    records = body.get("records", [])
    df = sessions[session_id]["df_current"]
    results = duplicate_blocker.check_batch(records, df)

    blocked = sum(1 for r in results if r["recommendation"] == "block")
    return JSONResponse(_safe_json({
        "status": "ok",
        "total_checked": len(results),
        "blocked": blocked,
        "results": results[:20],
    }))


# --- Association Management Endpoints ---

@app.post("/api/{session_id}/associate")
async def associate_by_domain(session_id: str):
    """Auto-associate contacts by email domain."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_result, report = association_manager.auto_associate_by_domain(df)
    sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Standardization Templates Endpoints ---

@app.post("/api/templates/create")
async def create_template(request: Request):
    """Create a custom standardization template."""
    body = await request.json()
    name = body.get("name", "Custom Template")
    description = body.get("description", "")
    rules = body.get("rules", [])

    template = template_manager.create_template(name, description, rules)
    return JSONResponse({"status": "ok", "template": template.to_dict()})


@app.post("/api/{session_id}/templates/apply")
async def apply_template(session_id: str, request: Request):
    """Apply a standardization template to the session."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    template_id = body.get("template_id", body.get("template_name", ""))

    df = sessions[session_id]["df_current"]
    df_result, report = template_manager.apply_template(template_id, df)

    if "error" not in report:
        sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Spam Trap Detection Endpoints ---

@app.post("/api/{session_id}/spam-traps")
async def detect_spam_traps_endpoint(session_id: str):
    """Detect spam trap emails in the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_result, report = detect_spam_traps(df)
    sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.get("/api/{session_id}/spam-traps")
async def get_spam_traps(session_id: str):
    """GET version of spam trap detection."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_result, report = detect_spam_traps(df)
    sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.post("/api/{session_id}/spam-traps/filter")
async def filter_spam_traps_endpoint(session_id: str, request: Request):
    """Remove spam traps from the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    risk_level = body.get("remove_risk", "high")

    df = sessions[session_id]["df_current"]
    df_filtered, report = filter_spam_traps(df, risk_level)
    sessions[session_id]["df_current"] = df_filtered

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Buying Stage Classification Endpoints ---

@app.post("/api/{session_id}/buying-stage")
async def classify_buying_stage(session_id: str):
    """Classify records into buying funnel stages."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_classified = buying_stage_classifier.classify(df)
    sessions[session_id]["df_current"] = df_classified

    distribution = buying_stage_classifier.get_stage_distribution(df_classified)

    return JSONResponse(_safe_json({"status": "ok", "distribution": distribution}))


@app.get("/api/{session_id}/buying-stage")
async def get_buying_stage(session_id: str):
    """GET version of buying stage classification."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_classified = buying_stage_classifier.classify(df)
    sessions[session_id]["df_current"] = df_classified

    distribution = buying_stage_classifier.get_stage_distribution(df_classified)

    return JSONResponse(_safe_json({"status": "ok", "distribution": distribution}))


# --- Multi-Object Quality Endpoints ---

@app.post("/api/{session_id}/multi-object/cross-dedup")
async def cross_object_dedup(session_id: str, request: Request):
    """Find cross-object duplicates between two sessions."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    other_session = body.get("other_session_id", session_id)
    match_field = body.get("match_field", "email")

    df_a = sessions[session_id]["df_current"]
    if other_session in sessions:
        df_b = sessions[other_session]["df_current"]
    else:
        df_b = df_a

    result = multi_object_cleaner.deduplicate_across_objects(df_a, df_b, match_field)
    return JSONResponse(_safe_json({"status": "ok", **result}))


# --- Field History Endpoints ---

@app.get("/api/{session_id}/field-history")
async def get_field_history(session_id: str):
    """Get field change history."""
    return JSONResponse(_safe_json({
        "status": "ok",
        "recent_changes": field_history_tracker.get_recent_changes(50),
        "stats": field_history_tracker.get_stats(),
    }))


# --- Probabilistic Matching Endpoints ---

@app.post("/api/{session_id}/probabilistic-match")
async def run_probabilistic_match(session_id: str, request: Request):
    """Find probabilistic matches within the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    threshold = body.get("threshold", 0.75)

    df = sessions[session_id]["df_current"]
    matches = probabilistic_matcher.find_all_matches(df, threshold)

    return JSONResponse(_safe_json({
        "status": "ok",
        "matches_found": len(matches),
        "matches": matches[:20],
        "threshold": threshold,
    }))


@app.post("/api/{session_id}/probabilistic-match/check")
async def probabilistic_check_record(session_id: str, request: Request):
    """Check a single record for probabilistic matches."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    record = body.get("record", body)
    df = sessions[session_id]["df_current"]
    matches = probabilistic_matcher.find_matches(record, df)

    return JSONResponse(_safe_json({
        "status": "ok",
        "matches": matches,
    }))


# --- Propensity Scoring Endpoints ---

@app.post("/api/{session_id}/propensity")
async def run_propensity(session_id: str, request: Request):
    """Compute propensity-to-buy scores."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    outcome_col = body.get("outcome_col")

    df = sessions[session_id]["df_current"]
    df_scored, summary = auto_propensity(df, outcome_col)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({"status": "ok", "summary": summary}))


@app.get("/api/{session_id}/propensity")
async def get_propensity(session_id: str):
    """GET version — compute propensity scores with defaults."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored, summary = auto_propensity(df)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({"status": "ok", "summary": summary}))


# --- Prompt Management Endpoints ---

@app.post("/api/prompts/render")
async def render_prompt(request: Request):
    """Render a prompt with given context."""
    body = await request.json()
    name = body.get("name", "")
    context = body.get("context", {})

    result = prompt_manager.render_prompt(name, context)
    return JSONResponse(result)


@app.post("/api/prompts/create")
async def create_prompt(request: Request):
    """Create a new managed prompt."""
    body = await request.json()
    name = body.get("name", "")
    description = body.get("description", "")
    category = body.get("category", "general")
    template = body.get("template", "")

    prompt = prompt_manager.create_prompt(name, description, category)
    if template:
        prompt.add_version(template, body.get("variables"))

    return JSONResponse({"status": "ok", "prompt": prompt.to_dict()})


@app.post("/api/prompts/update")
async def update_prompt(request: Request):
    """Add a new version to an existing prompt."""
    body = await request.json()
    name = body.get("name", "")
    template = body.get("template", "")

    result = prompt_manager.update_prompt(name, template, body.get("variables"))
    return JSONResponse({"status": "ok", **result})


# --- Account Scoring Endpoints ---

@app.post("/api/{session_id}/account-score")
async def run_account_scoring(session_id: str):
    """Score accounts by aggregating contact signals."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored = account_scorer.score_accounts(df)
    sessions[session_id]["df_current"] = df_scored

    summary = account_scorer.get_account_summary(df_scored)
    return JSONResponse(_safe_json({"status": "ok", "summary": summary}))


@app.get("/api/{session_id}/account-score")
async def get_account_scoring(session_id: str):
    """GET version — score accounts."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored = account_scorer.score_accounts(df)
    sessions[session_id]["df_current"] = df_scored

    summary = account_scorer.get_account_summary(df_scored)
    return JSONResponse(_safe_json({"status": "ok", "summary": summary}))


# --- Lifecycle Management Endpoints ---

@app.post("/api/{session_id}/lifecycle")
async def assign_lifecycle(session_id: str):
    """Assign lifecycle stages to records."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_staged = lifecycle_manager.assign_stages(df)
    sessions[session_id]["df_current"] = df_staged

    funnel = lifecycle_manager.get_funnel(df_staged)
    return JSONResponse(_safe_json({"status": "ok", "funnel": funnel}))


@app.get("/api/{session_id}/lifecycle")
async def get_lifecycle(session_id: str):
    """GET version — assign lifecycle stages."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_staged = lifecycle_manager.assign_stages(df)
    sessions[session_id]["df_current"] = df_staged

    funnel = lifecycle_manager.get_funnel(df_staged)
    return JSONResponse(_safe_json({"status": "ok", "funnel": funnel}))


@app.post("/api/{session_id}/lifecycle/advance")
async def advance_lifecycle(session_id: str):
    """Auto-advance lifecycle stages based on rules."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_advanced, report = lifecycle_manager.advance_stages(df)
    sessions[session_id]["df_current"] = df_advanced

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Workflow Automation Endpoints ---

@app.post("/api/{session_id}/workflows/run")
async def run_workflows(session_id: str):
    """Run all enabled workflows against the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_result, report = workflow_engine.run_workflows(df)
    sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.post("/api/workflows/create")
async def create_workflow(request: Request):
    """Create a new workflow."""
    body = await request.json()
    name = body.get("name", "")
    description = body.get("description", "")
    triggers = body.get("triggers", [])
    actions = body.get("actions", [])

    w = workflow_engine.create_workflow(name, description, triggers, actions)
    return JSONResponse({"status": "ok", "workflow": w.to_dict()})


# --- Jurisdiction Endpoints ---

@app.post("/api/{session_id}/jurisdiction")
async def assess_jurisdiction(session_id: str):
    """Assess jurisdiction for all records."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_assessed, report = jurisdiction_manager.assess_dataframe(df)
    sessions[session_id]["df_current"] = df_assessed

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.get("/api/{session_id}/jurisdiction")
async def get_jurisdiction(session_id: str):
    """GET version — assess jurisdiction."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_assessed, report = jurisdiction_manager.assess_dataframe(df)
    sessions[session_id]["df_current"] = df_assessed

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.post("/api/{session_id}/jurisdiction/check")
async def check_jurisdiction_compliance(session_id: str, request: Request):
    """Check compliance with a specific jurisdiction."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    jurisdiction = body.get("jurisdiction", "GDPR")

    df = sessions[session_id]["df_current"]
    result = jurisdiction_manager.check_compliance(df, jurisdiction)

    return JSONResponse(_safe_json({"status": "ok", **result}))


# --- Dynamic Scoring Endpoints ---

@app.post("/api/{session_id}/dynamic-score")
async def run_dynamic_scoring(session_id: str, request: Request):
    """Score with a specific profile or all profiles."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    profile = body.get("profile")

    df = sessions[session_id]["df_current"]

    if profile:
        df_scored = dynamic_scoring_engine.score_with_profile(df, profile)
    else:
        df_scored = dynamic_scoring_engine.score_all_profiles(df)

    sessions[session_id]["df_current"] = df_scored

    # Summary
    score_cols = [c for c in df_scored.columns if c.endswith("_score") and "dynamic" in c or c.endswith("_score") and c not in df.columns]
    summary = {}
    for col in score_cols:
        if col in df_scored.columns:
            summary[col] = {
                "mean": round(float(df_scored[col].mean()), 1),
                "median": round(float(df_scored[col].median()), 1),
            }

    return JSONResponse(_safe_json({
        "status": "ok",
        "profile_used": profile or "all",
        "scores_added": score_cols,
        "summary": summary,
    }))


@app.get("/api/{session_id}/dynamic-score")
async def get_dynamic_scoring(session_id: str):
    """GET version — score with all profiles."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored = dynamic_scoring_engine.score_all_profiles(df)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({
        "status": "ok",
        "profiles_used": list(dynamic_scoring_engine.profiles.keys()),
    }))


@app.post("/api/scoring-profiles/create")
async def create_scoring_profile(request: Request):
    """Create a new scoring profile."""
    body = await request.json()
    name = body.get("name", "")
    description = body.get("description", "")
    criteria = body.get("criteria", [])

    profile = dynamic_scoring_engine.create_profile(name, description, criteria)
    return JSONResponse({"status": "ok", "profile": profile.to_dict()})


# --- LSH Index Endpoints ---

@app.post("/api/{session_id}/lsh/index")
async def build_lsh_index(session_id: str):
    """Build LSH index for fast approximate dedup."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    result = lsh_index.index_dataframe(df)

    return JSONResponse(_safe_json({"status": "ok", **result}))


@app.post("/api/{session_id}/lsh/candidates")
async def find_lsh_candidates(session_id: str):
    """Find duplicate candidates using LSH."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    pairs = lsh_index.find_all_candidate_pairs()

    return JSONResponse(_safe_json({
        "status": "ok",
        "candidate_pairs": len(pairs),
        "pairs": [{"a": a, "b": b, "similarity": s} for a, b, s in pairs[:50]],
    }))


@app.post("/api/{session_id}/lsh/search")
async def lsh_search(session_id: str, request: Request):
    """Search for similar records using LSH."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    query = body.get("query", "")
    top_n = body.get("top_n", 10)

    results = lsh_index.find_similar(query, top_n)
    return JSONResponse(_safe_json({"status": "ok", "results": results}))





# --- Match Config Endpoints ---

@app.post("/api/{session_id}/match-config/run")
async def run_match_config(session_id: str, request: Request):
    """Run a match profile against the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    profile_name = body.get("profile", "standard")

    df = sessions[session_id]["df_current"]
    matches = match_config_manager.run_profile(df, profile_name)

    return JSONResponse(_safe_json({
        "status": "ok",
        "profile": profile_name,
        "matches_found": len(matches),
        "matches": matches[:20],
    }))


@app.post("/api/match-config/create")
async def create_match_profile(request: Request):
    """Create a custom match profile."""
    body = await request.json()
    name = body.get("name", "")
    description = body.get("description", "")
    fields = body.get("fields", [])
    threshold = body.get("threshold", 70)

    profile = match_config_manager.create_profile(name, description, fields, threshold)
    return JSONResponse({"status": "ok", "profile": profile.to_dict()})


# --- Speed-to-Lead Endpoints ---

@app.post("/api/{session_id}/speed-to-lead")
async def run_speed_to_lead(session_id: str, request: Request):
    """Prioritize and queue leads for fast response."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    reps = body.get("reps", ["rep_a", "rep_b", "rep_c"])
    speed_to_lead.configure_reps(reps)

    df = sessions[session_id]["df_current"]
    df_prioritized, report = speed_to_lead.prioritize_leads(df)
    sessions[session_id]["df_current"] = df_prioritized

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.get("/api/{session_id}/speed-to-lead")
async def get_speed_to_lead(session_id: str):
    """GET version — prioritize leads with default reps."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    speed_to_lead.configure_reps(["rep_a", "rep_b", "rep_c"])
    df = sessions[session_id]["df_current"]
    df_prioritized, report = speed_to_lead.prioritize_leads(df)
    sessions[session_id]["df_current"] = df_prioritized

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Golden Record Endpoints ---

@app.post("/api/{session_id}/golden-record/preview")
async def preview_golden_record(session_id: str, request: Request):
    """Preview a golden record merge."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    indices = body.get("indices", [0, 1])

    df = sessions[session_id]["df_current"]
    records = [df.loc[i].to_dict() for i in indices if i in df.index]
    preview = golden_record_builder.preview_merge(records)

    return JSONResponse(_safe_json({"status": "ok", **preview}))


@app.post("/api/{session_id}/golden-record/merge")
async def merge_golden_records(session_id: str, request: Request):
    """Merge duplicate pairs into golden records."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    pairs = body.get("pairs", [[0, 1]])
    tuple_pairs = [(p[0], p[1]) for p in pairs]

    df = sessions[session_id]["df_current"]
    df_merged, report = golden_record_builder.merge_duplicates(df, tuple_pairs)
    sessions[session_id]["df_current"] = df_merged

    return JSONResponse(_safe_json({"status": "ok", "report": report}))





# --- Duplicate Alerts Endpoints ---

@app.post("/api/{session_id}/duplicate-alerts/scan")
async def scan_duplicate_alerts(session_id: str):
    """Scan for duplicate alerts."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    result = duplicate_alert_engine.scan_for_duplicates(df)

    return JSONResponse(_safe_json({"status": "ok", **result}))





# --- Audience Endpoints ---

@app.post("/api/{session_id}/audiences/evaluate")
async def evaluate_audiences(session_id: str):
    """Evaluate all audiences against the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_tagged, report = audience_manager.evaluate_all(df)
    sessions[session_id]["df_current"] = df_tagged

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.post("/api/audiences/create")
async def create_audience(request: Request):
    """Create a new audience."""
    body = await request.json()
    name = body.get("name", "")
    description = body.get("description", "")
    criteria = body.get("criteria", [])

    audience = audience_manager.create_audience(name, description, criteria)
    return JSONResponse({"status": "ok", "audience": audience.to_dict()})


# --- Negative Scoring Endpoints ---

@app.post("/api/{session_id}/negative-scoring")
async def apply_negative_scoring(session_id: str):
    """Apply negative scoring signals."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored, report = negative_scoring_engine.apply_negative_scoring(df)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.get("/api/{session_id}/negative-scoring")
async def get_negative_scoring(session_id: str):
    """GET version of negative scoring."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_scored, report = negative_scoring_engine.apply_negative_scoring(df)
    sessions[session_id]["df_current"] = df_scored

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Sync Health Endpoints ---

@app.post("/api/sync-health/record")
async def record_sync_event(request: Request):
    """Record a sync event."""
    body = await request.json()
    event = sync_health_monitor.record_sync(
        source=body.get("source", "csv"),
        direction=body.get("direction", "inbound"),
        records=body.get("records", 0),
        status=body.get("status", "success"),
        errors=body.get("errors", 0),
    )
    return JSONResponse({"status": "ok", "event": event.to_dict()})


# --- Inactive Email Detection Endpoints ---

@app.post("/api/{session_id}/inactive-emails")
async def detect_inactive(session_id: str):
    """Detect inactive/dormant emails."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_result, report = detect_inactive_emails(df)
    sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.get("/api/{session_id}/inactive-emails")
async def get_inactive_emails(session_id: str):
    """GET version of inactive email detection."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    df = sessions[session_id]["df_current"]
    df_result, report = detect_inactive_emails(df)
    sessions[session_id]["df_current"] = df_result

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.post("/api/{session_id}/inactive-emails/filter")
async def filter_inactive_emails(session_id: str, request: Request):
    """Remove inactive emails."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    body = await request.json()
    risk = body.get("remove_risk", "high")

    df = sessions[session_id]["df_current"]
    df_filtered, report = filter_inactive(df, risk)
    sessions[session_id]["df_current"] = df_filtered

    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Enrichment Credits Endpoints ---

@app.post("/api/enrichment-credits/record")
async def record_enrichment_usage(request: Request):
    """Record enrichment credit usage."""
    body = await request.json()
    result = enrichment_credit_tracker.record_usage(
        provider=body.get("provider", "custom"),
        records=body.get("records", 1),
        fields_enriched=body.get("fields_enriched", 1),
        cost_override=body.get("cost_override"),
    )
    return JSONResponse(result)


@app.post("/api/enrichment-credits/check-budget")
async def check_enrichment_budget(request: Request):
    """Check if budget allows an enrichment operation."""
    body = await request.json()
    result = enrichment_credit_tracker.check_budget(
        provider=body.get("provider", "custom"),
        records=body.get("records", 1),
    )
    return JSONResponse(result)


@app.post("/api/enrichment-credits/set-budget")
async def set_enrichment_budget(request: Request):
    """Set enrichment budget limit."""
    body = await request.json()
    enrichment_credit_tracker.set_budget(body.get("limit", 1000.0))
    return JSONResponse({"status": "ok", "budget_limit": enrichment_credit_tracker.budget_limit})


# --- Address Standardization Endpoints ---

@app.post("/api/{session_id}/standardize-addresses")
async def standardize_addresses(session_id: str):
    """Standardize addresses in the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, report = standardize_addresses_in_df(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Title Standardization Endpoints ---

@app.post("/api/{session_id}/standardize-titles")
async def standardize_titles(session_id: str):
    """Standardize job titles in the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, report = standardize_titles_in_df(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Company Hierarchy Endpoints ---

@app.post("/api/hierarchy/company")
async def add_hierarchy_company(request: Request):
    """Add a company to the hierarchy."""
    body = await request.json()
    result = company_hierarchy.add_company(
        company_id=body["company_id"],
        name=body["name"],
        domain=body.get("domain", ""),
        industry=body.get("industry", ""),
        employees=body.get("employees", 0),
    )
    return JSONResponse(result)


@app.post("/api/hierarchy/relationship")
async def set_hierarchy_relationship(request: Request):
    """Set parent-child relationship."""
    body = await request.json()
    result = company_hierarchy.set_parent(
        child_id=body["child_id"],
        parent_id=body["parent_id"],
        relationship=body.get("relationship", "subsidiary"),
    )
    return JSONResponse(result)


@app.get("/api/hierarchy/tree/{company_id}")
async def get_hierarchy_tree(company_id: str):
    """Get full hierarchy tree for a company."""
    return JSONResponse(_safe_json(company_hierarchy.get_full_tree(company_id)))


# --- Catch-All Detection Endpoints ---

@app.post("/api/{session_id}/catch-all-detection")
async def detect_catch_all_domains(session_id: str):
    """Detect catch-all domains."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, report = detect_catch_all(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Bounce Prediction Endpoints ---

@app.post("/api/{session_id}/bounce-prediction")
async def predict_bounces(session_id: str):
    """Predict email bounce probability."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, report = predict_bounce(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


@app.post("/api/{session_id}/bounce-prediction/filter")
async def filter_bounce_risk(session_id: str, request: Request):
    """Filter out high bounce-risk emails."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    body = await request.json()
    df = sessions[session_id]["df_current"]
    df_filtered, report = filter_high_bounce_risk(df, body.get("threshold", 0.7))
    sessions[session_id]["df_current"] = df_filtered
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Field Mapping Endpoints ---

@app.post("/api/field-mapping/create")
async def create_field_mapping(request: Request):
    """Create a field mapping configuration."""
    body = await request.json()
    result = field_mapper.create_mapping(
        mapping_id=body["mapping_id"],
        name=body["name"],
        source_type=body.get("source_type", "csv"),
        dest_type=body.get("dest_type", "crm"),
        field_map=body["field_map"],
        transforms=body.get("transforms"),
    )
    return JSONResponse(result)


@app.post("/api/{session_id}/field-mapping/apply")
async def apply_field_mapping(session_id: str, request: Request):
    """Apply field mapping to session data."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    body = await request.json()
    df = sessions[session_id]["df_current"]
    df_mapped, report = field_mapper.apply_mapping(
        df, mapping_id=body.get("mapping_id"), field_map=body.get("field_map")
    )
    sessions[session_id]["df_current"] = df_mapped
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Sync Conflict Resolution Endpoints ---

@app.post("/api/sync-conflict/set-rule")
async def set_sync_conflict_rule(request: Request):
    """Set conflict resolution rule for a field."""
    body = await request.json()
    result = sync_conflict_resolver.set_rule(body["field"], body["strategy"])
    return JSONResponse(result)


@app.post("/api/sync-conflict/resolve")
async def resolve_sync_conflict(request: Request):
    """Resolve conflicts between source and CRM record."""
    body = await request.json()
    result = sync_conflict_resolver.resolve_record(
        source_record=body["source_record"],
        crm_record=body["crm_record"],
        source_timestamp=body.get("source_timestamp"),
        crm_timestamp=body.get("crm_timestamp"),
    )
    return JSONResponse(_safe_json(result))


# --- Visitor Tracking Endpoints ---

@app.post("/api/visitor-tracking/track")
async def track_visitor(request: Request):
    """Track a website visit."""
    body = await request.json()
    result = visitor_tracker.track_visit(
        ip=body.get("ip", "0.0.0.0"),
        page=body.get("page", "/"),
        user_agent=body.get("user_agent", ""),
        referrer=body.get("referrer", ""),
        visitor_id=body.get("visitor_id"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/visitor-tracking/target-account")
async def add_target_account_tracking(request: Request):
    """Add a target account for alerts."""
    body = await request.json()
    result = visitor_tracker.add_target_account(body["company"])
    return JSONResponse(result)


# --- Pipeline Attribution Endpoints ---

@app.post("/api/pipeline/opportunity")
async def record_opportunity(request: Request):
    """Record a pipeline opportunity."""
    body = await request.json()
    result = pipeline_attributor.record_opportunity(
        opp_id=body["opp_id"],
        account=body["account"],
        amount=body["amount"],
        stage=body.get("stage", "open"),
        source=body.get("source", "inbound"),
        scores=body.get("scores"),
        signals=body.get("signals"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/pipeline/opportunity/{opp_id}/stage")
async def update_opp_stage(opp_id: str, request: Request):
    """Update opportunity stage."""
    body = await request.json()
    result = pipeline_attributor.update_stage(opp_id, body["stage"], body.get("amount"))
    return JSONResponse(result)


@app.post("/api/pipeline/multi-touch/{opp_id}")
async def get_multi_touch(opp_id: str, request: Request):
    """Get multi-touch attribution for an opportunity."""
    body = await request.json()
    result = pipeline_attributor.get_multi_touch_attribution(opp_id, body.get("model", "linear"))
    return JSONResponse(_safe_json(result))


# --- AI Research Agent Endpoints ---

@app.post("/api/ai-research/company-brief")
async def generate_company_brief(request: Request):
    """Generate AI research brief for a company."""
    body = await request.json()
    result = ai_research_agent.generate_company_brief(body)
    return JSONResponse(_safe_json(result))


@app.post("/api/ai-research/contact-brief")
async def generate_contact_brief(request: Request):
    """Generate AI research brief for a contact."""
    body = await request.json()
    result = ai_research_agent.generate_contact_brief(
        body.get("contact", body),
        body.get("company_data"),
    )
    return JSONResponse(_safe_json(result))


# --- AI Email Writer Endpoints ---

@app.post("/api/ai-email/generate")
async def generate_email(request: Request):
    """Generate a personalized sales email."""
    body = await request.json()
    result = ai_email_writer.generate_email(
        prospect_data=body.get("prospect", body),
        template_id=body.get("template", "cold_outreach"),
        sender_name=body.get("sender_name", "Sales Rep"),
        context=body.get("context"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/ai-email/sequence")
async def generate_email_sequence(request: Request):
    """Generate a multi-step email sequence."""
    body = await request.json()
    result = ai_email_writer.generate_sequence(
        prospect_data=body.get("prospect", body),
        sender_name=body.get("sender_name", "Sales Rep"),
        steps=body.get("steps", 5),
    )
    return JSONResponse(_safe_json({"sequence": result}))


# --- DNC List Endpoints ---

@app.post("/api/dnc/add")
async def add_dnc_number(request: Request):
    """Add a phone number to DNC list."""
    body = await request.json()
    result = dnc_manager.add_number(
        phone=body["phone"],
        registry=body.get("registry", "internal"),
        reason=body.get("reason", "manual_add"),
    )
    return JSONResponse(result)


@app.post("/api/dnc/check")
async def check_dnc_number(request: Request):
    """Check if a number is on DNC list."""
    body = await request.json()
    result = dnc_manager.check_number(body["phone"])
    return JSONResponse(result)


@app.post("/api/{session_id}/dnc/scrub")
async def scrub_dnc(session_id: str):
    """Scrub session data against DNC lists."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, report = dnc_manager.scrub_dataframe(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "report": report}))


# --- Compliance Audit Trail Endpoints ---

@app.post("/api/compliance-audit/log-access")
async def log_compliance_access(request: Request):
    """Log PII access event."""
    body = await request.json()
    result = compliance_audit.log_access(
        user=body.get("user", "system"),
        action=body.get("action", "read"),
        resource=body.get("resource", ""),
        subject_id=body.get("subject_id"),
        fields_accessed=body.get("fields_accessed"),
        purpose=body.get("purpose", ""),
        legal_basis=body.get("legal_basis", ""),
    )
    return JSONResponse(result)


@app.post("/api/compliance-audit/log-processing")
async def log_compliance_processing(request: Request):
    """Log data processing activity."""
    body = await request.json()
    result = compliance_audit.log_processing(
        user=body.get("user", "system"),
        processing_type=body.get("processing_type", "enrichment"),
        records=body.get("records", 0),
        purpose=body.get("purpose", ""),
        legal_basis=body.get("legal_basis", "legitimate_interest"),
        data_categories=body.get("data_categories"),
    )
    return JSONResponse(result)


# --- Weighted Distribution Endpoints ---

@app.post("/api/distribution/add-rep")
async def add_distribution_rep(request: Request):
    """Add a rep to weighted distribution."""
    body = await request.json()
    result = weighted_distributor.add_rep(
        rep_id=body["rep_id"],
        name=body["name"],
        weight=body.get("weight", 1.0),
        max_daily=body.get("max_daily", 50),
        skills=body.get("skills"),
        territories=body.get("territories"),
    )
    return JSONResponse(result)


@app.post("/api/distribution/assign")
async def assign_lead_weighted(request: Request):
    """Assign a lead using weighted distribution."""
    body = await request.json()
    result = weighted_distributor.assign_lead(
        lead_data=body.get("lead"),
        territory=body.get("territory"),
        skill_required=body.get("skill_required"),
    )
    return JSONResponse(_safe_json(result))


@app.get("/api/distribution/preview/{count}")
async def preview_distribution(count: int):
    """Preview lead distribution for N leads."""
    return JSONResponse(_safe_json(weighted_distributor.get_distribution_preview(count)))


# --- Named Account Routing Endpoints ---

@app.post("/api/named-routing/assign")
async def assign_named_account(request: Request):
    """Assign a named account to a rep."""
    body = await request.json()
    result = named_account_router.assign_account(
        account_name=body["account_name"],
        rep_id=body["rep_id"],
        rep_name=body.get("rep_name", ""),
        priority=body.get("priority", "standard"),
    )
    return JSONResponse(result)


@app.post("/api/named-routing/route")
async def route_named_account(request: Request):
    """Route a lead based on named account matching."""
    body = await request.json()
    result = named_account_router.route_lead(body)
    return JSONResponse(_safe_json(result))


# --- Signal Scoring Endpoints ---

@app.post("/api/signal-scoring/record")
async def record_signal(request: Request):
    """Record a buying signal for an account."""
    body = await request.json()
    result = signal_scorer.record_signal(
        account=body["account"],
        signal_type=body["signal_type"],
        strength=body.get("strength", 1.0),
        source=body.get("source", ""),
        details=body.get("details", ""),
    )
    return JSONResponse(result)


@app.get("/api/signal-scoring/score/{account}")
async def score_account_signals(account: str):
    """Get signal-based score for an account."""
    return JSONResponse(_safe_json(signal_scorer.score_account(account)))


@app.post("/api/signal-scoring/bundle")
async def create_signal_bundle(request: Request):
    """Create a signal bundle definition."""
    body = await request.json()
    result = signal_scorer.create_signal_bundle(
        bundle_id=body["bundle_id"],
        name=body["name"],
        required_signals=body["required_signals"],
        min_count=body.get("min_count", 2),
        bonus_score=body.get("bonus_score", 20.0),
    )
    return JSONResponse(result)


# --- Next Best Action Endpoints ---

@app.post("/api/next-best-action/recommend")
async def get_next_best_action(request: Request):
    """Get next best action recommendations."""
    body = await request.json()
    result = next_best_action_engine.recommend(body)
    return JSONResponse(_safe_json({"recommendations": result}))


# --- A/B Testing Endpoints ---

@app.post("/api/ab-test/create")
async def create_ab_test(request: Request):
    """Create a new A/B test."""
    body = await request.json()
    result = ab_test_manager.create_test(
        test_id=body["test_id"],
        name=body["name"],
        variants=body["variants"],
        traffic_split=body.get("traffic_split"),
        metric=body.get("metric", "conversion"),
        goal=body.get("goal", "maximize"),
    )
    return JSONResponse(_safe_json(result))


@app.get("/api/ab-test/{test_id}/variant")
async def get_ab_variant(test_id: str, subject_id: str = None):
    """Get assigned variant for a subject."""
    result = ab_test_manager.get_variant(test_id, subject_id)
    return JSONResponse(_safe_json(result))


@app.post("/api/ab-test/{test_id}/result")
async def record_ab_result(test_id: str, request: Request):
    """Record a test result."""
    body = await request.json()
    result = ab_test_manager.record_result(
        test_id=test_id,
        variant_id=body["variant_id"],
        metric_value=body.get("metric_value", 0),
        converted=body.get("converted", False),
    )
    return JSONResponse(result)


@app.get("/api/ab-test/{test_id}/results")
async def get_ab_results(test_id: str):
    """Get A/B test results."""
    return JSONResponse(_safe_json(ab_test_manager.get_test_results(test_id)))


# --- AI ICP Definition Endpoints ---

@app.post("/api/{session_id}/ai-icp/analyze")
async def analyze_icp_from_data(session_id: str, request: Request):
    """Analyze won records to define ICP."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    body = await request.json()
    df = sessions[session_id]["df_current"]
    result = ai_icp.analyze_winners(df, body.get("outcome_col", "status"))
    return JSONResponse(_safe_json({"status": "ok", "analysis": result}))


# --- Data Health Center Endpoints ---

@app.post("/api/{session_id}/health-center/scan")
async def run_health_scan(session_id: str):
    """Run comprehensive data health scan."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    result = data_health_center.full_scan(df)
    return JSONResponse(_safe_json({"status": "ok", "report": result}))


# --- Before/After Preview Endpoints ---

@app.post("/api/preview/{preview_id}/approve")
async def approve_preview(preview_id: str):
    """Approve a change preview."""
    return JSONResponse(before_after_preview.approve_preview(preview_id))


@app.post("/api/preview/{preview_id}/reject")
async def reject_preview(preview_id: str):
    """Reject a change preview."""
    return JSONResponse(before_after_preview.reject_preview(preview_id))


# --- Industry Classification Endpoints ---

@app.post("/api/{session_id}/classify-industry")
async def classify_industry_session(session_id: str):
    """Classify industries for all records."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, stats = classify_industries_in_df(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))




# --- Buyer Persona Endpoints ---

@app.post("/api/{session_id}/buyer-persona/classify")
async def classify_buyer_persona(session_id: str):
    """Classify buyer personas for all records."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, stats = classify_personas_in_df(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))


@app.post("/api/buyer-persona/classify-single")
async def classify_single_persona(request: Request):
    """Classify a single contact's persona."""
    body = await request.json()
    result = classify_persona(
        title=body.get("title", ""),
        department=body.get("department", ""),
        seniority=body.get("seniority", ""),
    )
    return JSONResponse(_safe_json(result))


# --- Enrichment History Endpoints ---

@app.post("/api/enrichment-history/record")
async def record_enrichment(request: Request):
    """Record an enrichment operation."""
    body = await request.json()
    result = enrichment_history_tracker.record_enrichment(
        record_id=body["record_id"],
        provider=body["provider"],
        fields_enriched=body.get("fields_enriched", []),
        confidence=body.get("confidence", 1.0),
    )
    return JSONResponse(_safe_json(result))


@app.get("/api/enrichment-history/{record_id}")
async def get_enrichment_history(record_id: str):
    """Get enrichment history for a record."""
    history = enrichment_history_tracker.get_record_history(record_id)
    return JSONResponse(_safe_json({"record_id": record_id, "history": history}))


# --- Formatting Rules Endpoints ---

@app.post("/api/formatting-rules/add")
async def add_formatting_rule(request: Request):
    """Add a formatting rule."""
    body = await request.json()
    result = formatting_rules_engine.add_rule(
        rule_id=body.get("rule_id", ""),
        name=body.get("name", ""),
        field=body.get("field", ""),
        condition=body.get("condition", ""),
        condition_value=body.get("condition_value", ""),
        action=body.get("action", ""),
        action_value=body.get("action_value", ""),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/{session_id}/formatting-rules/apply")
async def apply_formatting_rules(session_id: str):
    """Apply all formatting rules to session data."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, stats = formatting_rules_engine.apply_rules(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))


# --- Ownership Transfer Endpoints ---

@app.post("/api/ownership/assign")
async def assign_owner(request: Request):
    """Assign ownership of a record."""
    body = await request.json()
    result = ownership_transfer_manager.assign_owner(
        record_id=body["record_id"],
        owner_id=body["owner_id"],
        reason=body.get("reason", "manual"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/ownership/bulk-transfer")
async def bulk_transfer_ownership(request: Request):
    """Bulk transfer all records from one owner to another."""
    body = await request.json()
    result = ownership_transfer_manager.bulk_transfer(
        from_owner=body["from_owner"],
        to_owner=body["to_owner"],
        reason=body.get("reason", "territory_change"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/{session_id}/ownership/round-robin")
async def round_robin_assign_ownership(session_id: str, request: Request):
    """Round-robin assign records to owners."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    body = await request.json()
    df = sessions[session_id]["df_current"]
    df_result, stats = ownership_transfer_manager.round_robin_assign(
        df, owners=body["owners"],
    )
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))


# --- Form Intelligence Endpoints ---

@app.post("/api/forms/verify")
async def verify_form_submission(request: Request):
    """Verify a form submission in real-time."""
    body = await request.json()
    result = form_intelligence_engine.verify_submission(body.get("data", {}))
    return JSONResponse(_safe_json(result))


@app.post("/api/forms/abandon")
async def record_abandonment(request: Request):
    """Record form abandonment."""
    body = await request.json()
    result = form_intelligence_engine.capture_abandoned(
        partial_data=body.get("data", {}),
        form_id=body.get("form_id", "default"),
        fields_completed=body.get("fields_completed"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/forms/shorten")
async def shorten_form(request: Request):
    """Get form shortening suggestions based on known data."""
    body = await request.json()
    result = form_intelligence_engine.get_form_shortening_config(body.get("known_fields", {}))
    return JSONResponse(_safe_json(result))


@app.post("/api/forms/score-lead")
async def score_inbound_lead(request: Request):
    """Score an inbound lead from form submission."""
    body = await request.json()
    result = form_intelligence_engine.score_inbound_lead(body.get("submission", {}))
    return JSONResponse(_safe_json(result))


# --- Phone Intelligence Endpoints ---

@app.post("/api/phone-intel/analyze")
async def analyze_phone_endpoint(request: Request):
    """Analyze a single phone number."""
    body = await request.json()
    result = analyze_phone(body.get("phone", ""))
    return JSONResponse(_safe_json(result))


@app.post("/api/{session_id}/phone-intel/analyze")
async def analyze_phones_in_session(session_id: str):
    """Analyze phone numbers in session data."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, stats = analyze_phones_in_df(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))


# --- Bulk Verification Endpoints ---

@app.post("/api/bulk-verify/single")
async def verify_single(request: Request):
    """Single email/phone verification."""
    body = await request.json()
    result = bulk_verifier.verify_single(
        email=body.get("email"),
        phone=body.get("phone"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/bulk-verify/batch")
async def verify_batch(request: Request):
    """Batch verification."""
    body = await request.json()
    result = bulk_verifier.verify_batch(
        emails=body.get("emails"),
        phones=body.get("phones"),
        batch_id=body.get("batch_id"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/{session_id}/bulk-verify")
async def verify_session_data(session_id: str):
    """Verify emails/phones in session data."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    df_result, stats = bulk_verifier.verify_dataframe(df)
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))


@app.get("/api/bulk-verify/{batch_id}")
async def get_batch_results(batch_id: str):
    """Get batch verification results."""
    result = bulk_verifier.get_batch_results(batch_id)
    return JSONResponse(_safe_json(result))


# --- AI Quality Rules Endpoints ---

@app.post("/api/{session_id}/ai-quality/generate")
async def generate_quality_rules(session_id: str):
    """Auto-generate quality rules from data patterns."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    result = ai_quality_rules.generate_rules(df)
    return JSONResponse(_safe_json({"status": "ok", "result": result}))


@app.post("/api/{session_id}/ai-quality/anomalies")
async def detect_ai_anomalies(session_id: str):
    """AI-powered anomaly detection."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    df = sessions[session_id]["df_current"]
    result = ai_quality_rules.detect_anomalies(df)
    return JSONResponse(_safe_json({"status": "ok", "result": result}))


# --- Right to Deletion Endpoints ---

@app.post("/api/deletion/submit")
async def submit_deletion_request(request: Request):
    """Submit a right-to-deletion request."""
    body = await request.json()
    result = right_to_deletion_manager.submit_request(
        subject_id=body["subject_id"],
        email=body.get("email", ""),
        reason=body.get("reason", "gdpr_article_17"),
        requested_by=body.get("requested_by", "data_subject"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/deletion/{request_id}/process")
async def process_deletion(request_id: str):
    """Process a deletion request."""
    result = right_to_deletion_manager.process_request(request_id)
    return JSONResponse(_safe_json(result))


@app.post("/api/deletion/{request_id}/verify")
async def verify_deletion(request_id: str):
    """Verify deletion was completed."""
    result = right_to_deletion_manager.verify_deletion(request_id)
    return JSONResponse(_safe_json(result))


@app.get("/api/deletion/{request_id}")
async def get_deletion_request(request_id: str):
    """Get deletion request details."""
    result = right_to_deletion_manager.get_request(request_id)
    if not result:
        return JSONResponse({"error": "Request not found"}, status_code=404)
    return JSONResponse(_safe_json(result))


# --- Multi-Model Management Endpoints ---

@app.post("/api/models/add")
async def add_model(request: Request):
    """Add a new model configuration."""
    body = await request.json()
    result = multi_model_manager.add_model(
        model_id=body["model_id"],
        name=body["name"],
        provider=body["provider"],
        endpoint=body["endpoint"],
        model_name=body["model_name"],
        model_type=body.get("type", "cloud"),
        capabilities=body.get("capabilities"),
        cost_per_1k=body.get("cost_per_1k", 0.0),
        max_tokens=body.get("max_tokens", 4096),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/models/set-default")
async def set_default_model(request: Request):
    """Set default model."""
    body = await request.json()
    result = multi_model_manager.set_default(body["model_id"])
    return JSONResponse(result)


@app.post("/api/models/activate")
async def activate_model(request: Request):
    """Activate a model."""
    body = await request.json()
    result = multi_model_manager.activate_model(body["model_id"])
    return JSONResponse(result)


@app.post("/api/models/deactivate")
async def deactivate_model(request: Request):
    """Deactivate a model."""
    body = await request.json()
    result = multi_model_manager.deactivate_model(body["model_id"])
    return JSONResponse(result)


@app.post("/api/models/record-usage")
async def record_model_usage(request: Request):
    """Record model usage."""
    body = await request.json()
    result = multi_model_manager.record_usage(
        model_id=body["model_id"],
        tokens=body.get("tokens", 0),
        latency_ms=body.get("latency_ms", 0),
        success=body.get("success", True),
    )
    return JSONResponse(_safe_json(result))


@app.get("/api/models/{model_id}")
async def get_model(model_id: str):
    """Get model details."""
    result = multi_model_manager.get_model(model_id)
    return JSONResponse(_safe_json(result))


# --- Tech Change Detection Endpoints ---

@app.post("/api/tech-changes/snapshot")
async def record_tech_snapshot(request: Request):
    """Record a technology snapshot for a company."""
    body = await request.json()
    result = tech_change_detector.record_snapshot(
        company=body["company"],
        technologies=body["technologies"],
        source=body.get("source", "scan"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/tech-changes/watch")
async def watch_technology(request: Request):
    """Add a technology to the watch list."""
    body = await request.json()
    result = tech_change_detector.watch_technology(body["technology"])
    return JSONResponse(_safe_json(result))


@app.get("/api/tech-changes/company/{company}")
async def get_tech_history(company: str):
    """Get technology history for a company."""
    history = tech_change_detector.get_company_history(company)
    return JSONResponse(_safe_json({"company": company, "history": history}))


@app.get("/api/tech-changes/adopters/{technology}")
async def get_tech_adopters(technology: str):
    """Get companies that adopted a technology."""
    return JSONResponse(_safe_json({"technology": technology, "adopters": tech_change_detector.get_adopters(technology)}))


# --- Cross-Device Identity Stitching Endpoints ---

@app.post("/api/cross-device/record")
async def record_device_identifier(request: Request):
    """Record a device/identifier sighting."""
    body = await request.json()
    result = cross_device_stitcher.record_identifier(
        identifier=body["identifier"],
        identifier_type=body["type"],
        context=body.get("context"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/cross-device/stitch")
async def stitch_identifiers(request: Request):
    """Link two identifiers as the same person."""
    body = await request.json()
    result = cross_device_stitcher.stitch(
        identifier_a=body["identifier_a"],
        type_a=body["type_a"],
        identifier_b=body["identifier_b"],
        type_b=body["type_b"],
        confidence=body.get("confidence", 1.0),
        method=body.get("method", "deterministic"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/cross-device/resolve")
async def resolve_identifier(request: Request):
    """Resolve an identifier to its full identity."""
    body = await request.json()
    result = cross_device_stitcher.resolve(
        identifier=body["identifier"],
        identifier_type=body["type"],
    )
    return JSONResponse(_safe_json(result))


# --- Hiring Signal Endpoints ---

@app.post("/api/hiring-signals/record")
async def record_hiring_posting(request: Request):
    """Record a job posting for signal detection."""
    body = await request.json()
    result = hiring_signal_detector.record_posting(
        company=body["company"],
        title=body["title"],
        department=body.get("department", ""),
        location=body.get("location", ""),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/hiring-signals/batch")
async def record_hiring_batch(request: Request):
    """Record multiple job postings."""
    body = await request.json()
    result = hiring_signal_detector.record_batch(body["postings"])
    return JSONResponse(_safe_json(result))


@app.get("/api/hiring-signals/company/{company}")
async def get_hiring_analysis(company: str):
    """Get hiring analysis for a company."""
    result = hiring_signal_detector.get_company_analysis(company)
    return JSONResponse(_safe_json(result))


@app.get("/api/hiring-signals/signals")
async def get_hiring_signals():
    """Get all hiring signals."""
    return JSONResponse(_safe_json({"signals": hiring_signal_detector.get_signals()}))


# --- Competitor Intelligence Endpoints ---

@app.post("/api/competitors/add")
async def add_competitor(request: Request):
    """Add a competitive relationship."""
    body = await request.json()
    result = competitor_intel.add_competitor(
        company=body["company"],
        competitor=body["competitor"],
        segment=body.get("segment", ""),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/competitors/signal")
async def record_competitive_signal(request: Request):
    """Record a competitive signal."""
    body = await request.json()
    result = competitor_intel.record_signal(
        company=body["company"],
        signal_type=body["signal_type"],
        description=body.get("description", ""),
        data=body.get("data"),
    )
    return JSONResponse(_safe_json(result))


@app.get("/api/competitors/company/{company}")
async def get_competitive_landscape(company: str):
    """Get competitive landscape for a company."""
    result = competitor_intel.get_competitive_landscape(company)
    return JSONResponse(_safe_json(result))


@app.get("/api/competitors/displacement/{competitor}")
async def find_displacement(competitor: str):
    """Find displacement opportunities."""
    result = competitor_intel.find_displacement_opportunities(competitor)
    return JSONResponse(_safe_json({"target": competitor, "opportunities": result}))


# --- CSV Enrichment Pipeline Endpoints ---

@app.post("/api/{session_id}/csv-enrichment/pipeline")
async def run_enrichment_pipeline(session_id: str, request: Request):
    """Run the enrichment pipeline on session data."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    body = await request.json()
    df = sessions[session_id]["df_current"]
    df_result, stats = csv_enrichment_pipeline.enrich_dataframe(df, body.get("steps"))
    sessions[session_id]["df_current"] = df_result
    return JSONResponse(_safe_json({"status": "ok", "stats": stats}))


# --- Org Chart Endpoints ---

@app.post("/api/org-chart/add-person")
async def add_org_person(request: Request):
    """Add a person to the org chart."""
    body = await request.json()
    result = org_chart_manager.add_person(
        person_id=body["person_id"],
        name=body["name"],
        title=body["title"],
        company=body["company"],
        department=body.get("department", ""),
        reports_to=body.get("reports_to"),
    )
    return JSONResponse(_safe_json(result))


@app.get("/api/org-chart/company/{company}")
async def get_org_tree(company: str):
    """Get org tree for a company."""
    result = org_chart_manager.get_org_tree(company)
    return JSONResponse(_safe_json(result))


@app.get("/api/org-chart/departments/{company}")
async def get_org_departments(company: str):
    """Get department structure."""
    result = org_chart_manager.get_department_structure(company)
    return JSONResponse(_safe_json(result))


@app.get("/api/org-chart/decision-makers/{company}")
async def get_decision_makers(company: str):
    """Find decision makers at a company."""
    result = org_chart_manager.find_decision_makers(company)
    return JSONResponse(_safe_json({"company": company, "decision_makers": result}))


@app.get("/api/org-chart/reports/{person_id}")
async def get_direct_reports(person_id: str):
    """Get direct reports for a person."""
    result = org_chart_manager.get_direct_reports(person_id)
    return JSONResponse(_safe_json({"person_id": person_id, "reports": result}))


@app.get("/api/org-chart/chain/{person_id}")
async def get_reporting_chain(person_id: str):
    """Get reporting chain to CEO."""
    result = org_chart_manager.get_reporting_chain(person_id)
    return JSONResponse(_safe_json({"person_id": person_id, "chain": result}))


# --- Compliance Documentation Endpoints ---

@app.post("/api/compliance-docs/privacy-policy")
async def generate_privacy_policy(request: Request):
    """Generate privacy policy framework."""
    body = await request.json()
    result = compliance_doc_generator.generate_privacy_policy(
        company_name=body["company_name"],
        data_types=body.get("data_types"),
        jurisdictions=body.get("jurisdictions"),
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/compliance-docs/dpa")
async def generate_dpa(request: Request):
    """Generate data processing agreement."""
    body = await request.json()
    result = compliance_doc_generator.generate_data_processing_agreement(
        controller=body["controller"],
        processor=body["processor"],
    )
    return JSONResponse(_safe_json(result))


@app.post("/api/compliance-docs/security-controls")
async def generate_security_controls(request: Request):
    """Generate security controls documentation."""
    result = compliance_doc_generator.generate_security_controls()
    return JSONResponse(_safe_json(result))


def _get_config() -> dict:
    """Load default config."""
    import yaml
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "default.yaml"
    if config_path.exists():
        return yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return {}


def start():
    """Entry point to start the web server."""
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    start()
