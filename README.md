# AI-Ready Data & Enrichment Governance Engine

[![Live Demo](https://img.shields.io/badge/live%20demo-online-brightgreen.svg)](https://ai-data-governance-engine.onrender.com)
[![Open in Codespaces](https://img.shields.io/badge/Codespaces-run%20in%20browser-24292e.svg?logo=github)](https://codespaces.new/Nikkk2312/ai-data-governance-engine)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A pipeline that takes a messy CRM export or lead list and returns a clean, deduplicated, enriched, **AI-ready** dataset — scored on a transparent readiness rubric, with a full audit trail and a human-in-the-loop review queue for every low-confidence decision.

## ▶ Try it now (no setup)

| Option | How | What happens |
|--------|-----|--------------|
| **Live demo** | **[ai-data-governance-engine.onrender.com](https://ai-data-governance-engine.onrender.com)** | Open the link, click **Load Sample** — profiles, dedupes, enriches, and scores 200 sample leads live. No database, no secrets. (Free tier sleeps when idle; first hit takes ~50s to wake.) |
| **Run in browser** | [![Open in Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Nikkk2312/ai-data-governance-engine) | Boots a dev container, installs deps, auto-starts the web UI on port 8000. |
| **Run locally (Docker)** | `docker compose up` | Full local stack (app + Postgres + n8n + Ollama). |

**The problem:** Gartner projects ~60% of AI projects will be abandoned because the data isn't AI-ready. 63% of orgs lack the data practices to support AI. Bad data costs GTM teams 10+ hours/week. Yet most tools that solve this cost $50K+/year (RingLead, Openprise, Insycle at scale).

**This project:** The open-source, AI-native version of what RingLead and Insycle do — built on a $0 stack with local LLM reasoning for the hard decisions.

---

## Architecture

```mermaid
flowchart TD
    A[Ingest: CSV / Sheet / CRM export] --> B[Profile: completeness + before snapshot]
    B --> C[Standardize: emails, domains, phones, company names]
    C --> D[Identity Resolution: block → exact → fuzzy → LLM adjudicate]
    D --> E[Enrich: Wikidata, website parse, MX check, tech detect]
    E --> F[Validate: email MX/SMTP, domain liveness, format checks]
    F --> G[Score AI-Readiness: Complete / Consistent / Connected / Current]
    G --> H{Confidence >= threshold?}
    H -- yes --> I[Commit to clean dataset]
    H -- no --> J[Human-in-the-loop review queue]
    J --> I
    I --> K[Outputs: clean dataset + readiness report + audit log]
    K --> L[Scheduled re-check: freshness / decay monitor]
    L --> B
```

---

## The AI-Readiness Scoring Rubric

Built on the market's definition of AI-ready data: **Complete, Consistent, Connected, Current.** Each dimension scores 0–1, weighted into a composite. Every score comes with reasons — because "leaders can't understand why a record scored the way it did" is itself a named market complaint.

| Dimension | What it measures | Scoring logic |
|---|---|---|
| **Complete** | Are critical fields populated? | Weighted fill rate across required fields (email, company, domain, name, title) + bonus for optional fields |
| **Consistent** | Valid formats, no contradictions | Email/phone/domain pass format checks; proper casing; no field conflicts |
| **Connected** | Can it link across systems? | Has stable join key (verified domain/email); email domain matches company; resolved to canonical entity |
| **Current** | Freshness / decay | Based on last-modified date. Fresh (<30d) = full; decays linearly; stale (>90d) = near zero |

**Tiers:** AI-Ready (80+) | Needs Work (50–79) | Not AI-Ready (<50)

The rubric is **config-driven** via YAML — configurable weights, field lists, and thresholds. Not a one-off script.

---

## Identity Resolution (Deduplication)

Naive all-pairs matching is O(n²) and dies on real data. This engine uses a layered approach:

1. **Normalize first** — kills easy duplicates before any matching
2. **Blocking** — group candidates by cheap blocking keys (normalized domain, email) so we only compare within small buckets
3. **Exact match** on strong keys (verified email, canonical domain) → instant merge
4. **Fuzzy match within blocks** — `rapidfuzz.token_sort_ratio` on company name + contact name. High threshold (≥92) → auto-merge; low (<75) → not a match
5. **LLM adjudication for the gray zone** (75–92) — local Ollama model decides ambiguous pairs with structured JSON reasoning
6. **Survivorship rules** — most complete + most recent record wins; field-level merge with provenance

Below confidence threshold → **human review queue**, never a silent merge.

---

## Quick Start

```bash
# Clone
git clone https://github.com/Nikkk2312/ai-data-governance-engine.git
cd ai-data-governance-engine

# Create venv + install (Python 3.11+)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

# Run the full pipeline (CLI)
forge run data/sample_leads.csv --full

# Run with export + dashboard
forge run data/sample_leads.csv --full --output data/cleaned.csv --dashboard data/dashboard.html

# Individual commands
forge profile data/sample_leads.csv          # Profile only
forge validate data/sample_leads.csv         # Email validation only
forge monitor data/sample_leads.csv          # Freshness check only
forge score data/sample_leads.csv            # Score only

# Selective pipeline (skip expensive steps)
forge run data/sample_leads.csv --skip-enrich --skip-validate
```

### Web UI (interactive platform)

```bash
# Start the web server
PYTHONPATH=src uvicorn engine.web.app:app --reload
# Windows: set PYTHONPATH=src && uvicorn engine.web.app:app --reload

# Open http://localhost:8000 in your browser
```

The web UI provides a 14-stage interactive pipeline with drag-and-drop CSV upload, real-time progress, and one-click export.

### With Docker (full stack — Postgres + n8n + Ollama)

```bash
cp .env.example .env
docker-compose up -d

# Pull the LLM model (first time only)
docker exec -it ai-data-governance-engine-ollama-1 ollama pull llama3.1:8b
```

---

## Sample Output

**Before:** 12 raw records, 87% avg fill rate, unknown quality

**After running `forge run data/sample_leads.csv --full`:**
```
┌─────────────────────── Pipeline Report ───────────────────────┐
│ Records ingested:       12                                    │
│ Duplicates resolved:    1  (exact match on email)             │
│ Records output:         11                                    │
│ Avg fill rate (before): 87.1%                                 │
├───────────────────────────────────────────────────────────────┤
│ AI-Readiness Distribution                                     │
│   AI-Ready:       2  (18.2%)                                  │
│   Needs Work:     9  (81.8%)                                  │
│   Not AI-Ready:   0  ( 0.0%)                                  │
├───────────────────────────────────────────────────────────────┤
│ Score Breakdown                                               │
│   Completeness:   91.6%  ██████████████████░░                 │
│   Consistency:    78.2%  ███████████████░░░░░                 │
│   Connectedness:  50.0%  ██████████░░░░░░░░░░                 │
│   Currentness:    60.5%  ████████████░░░░░░░░                 │
│   COMPOSITE:      71.6%  ██████████████░░░░░░                 │
├───────────────────────────────────────────────────────────────┤
│ Email Validation:  8 valid | 3 invalid | 0 disposable         │
│ Titles Classified: 6/11 (VP, Director, C-Level, Senior)       │
│ Stale Records:     8 (72.7%) breached 90-day cliff            │
│ Audit Trail:       39 mutations tracked                       │
└───────────────────────────────────────────────────────────────┘
```

**Also generates:** Interactive HTML dashboard, audit log JSON, cleaned CSV export

---

## Stack

| Layer | Tool | Why |
|---|---|---|
| Core engine | **Python 3.11+** | pandas, rapidfuzz, typer, rich |
| Web platform | **FastAPI + Vanilla JS** | Interactive 14-stage pipeline UI with dark theme |
| Phone validation | **Google libphonenumber** | E.164 normalization, carrier/type detection |
| Country mapping | **pycountry** | ISO standard country name resolution |
| Email security | **checkdmarc** | SPF/DKIM/DMARC domain authentication checks |
| Orchestration | **n8n** (self-hosted) | Free, no node limits, visual workflow |
| Persistence | **PostgreSQL 16** | Real schema, audit trails, SQL chops |
| LLM reasoning | **Ollama** (local) | $0, unlimited, used surgically for gray-zone decisions |
| Fuzzy matching | **rapidfuzz** | Fast Levenshtein/token_sort for identity resolution |
| Config | **YAML** | Rubric weights, thresholds, field mappings |

---

## Project Structure

```
ai-data-governance-engine/
├── src/engine/
│   ├── cli.py          # Typer CLI — full pipeline orchestration
│   ├── ingest.py       # Multi-format ingestion + column profiling
│   ├── normalize.py    # Email, domain, company, name, country, job title standardization
│   ├── dedupe.py       # Blocking + exact + fuzzy dedup + lead-to-account matching
│   ├── scoring.py      # 4-C AI-readiness rubric engine
│   ├── validate.py     # Email validation (MX, SMTP, SPF/DKIM/DMARC, role-based, disposable)
│   ├── enrich.py       # Enrichment waterfall (DNS, website, Wikidata, 200+ tech signatures)
│   ├── phone.py        # Phone normalization (E.164) + carrier/type detection (libphonenumber)
│   ├── compliance.py   # PII detection, GDPR/CCPA flagging, data masking
│   ├── icp.py          # ICP (Ideal Customer Profile) fit scoring — multi-dimensional
│   ├── rules.py        # Data validation rules engine (13+ built-in rules, auto-detect)
│   ├── health.py       # Data health score (0-100) with dimensional breakdown + grading
│   ├── llm.py          # LLM adjudication + title/industry classification
│   ├── monitor.py      # Freshness/decay detection + trend tracking
│   ├── audit.py        # Full mutation audit trail with provenance
│   ├── dashboard.py    # Interactive HTML dashboard generator
│   ├── report.py       # Terminal-based impact reporting
│   ├── segment.py     # Dynamic segment builder (16 operators, auto-segment)
│   ├── transforms.py  # Field transforms (name split, LinkedIn, timezone, email patterns)
│   ├── alerts.py      # Data quality alerts with configurable thresholds
│   ├── gender.py      # Gender detection from first names (300+ names)
│   ├── bounces.py     # Bounce/suppression list management (opt-outs, complaints)
│   ├── profiling.py   # Statistical profiling (distributions, outliers, correlations)
│   ├── rollback.py    # Undo/rollback with full snapshot history
│   ├── cache.py       # Verification result caching with TTL
│   ├── contracts.py   # Data contracts (enforceable quality SLAs)
│   ├── waterfall.py   # Multi-provider enrichment waterfall with fallback chains
│   ├── lineage.py     # Data lineage tracking (field-level provenance)
│   ├── identity.py    # Identity graph (persistent entity IDs, golden records)
│   ├── scoring_models.py  # Custom scoring models (GTM + data quality, configurable)
│   ├── nlq.py         # Natural language query engine (ask questions in English)
│   ├── mcp_server.py  # MCP server (expose as tool for AI agents)
│   ├── scheduler.py   # Scheduled recurring enrichment (cron-like intervals)
│   ├── auth.py        # API key authentication + token bucket rate limiting
│   ├── lookalike.py   # Lookalike scoring (cosine similarity to seed customers)
│   ├── retention.py   # Data retention policies (TTL, auto-purge, anonymize)
│   ├── lookup.py      # Custom lookup tables (country, title, industry standardization)
│   ├── drift.py       # Schema drift detection (column changes, type shifts, null spikes)
│   ├── bulk_ops.py    # Bulk field operations (update, clear, transform at scale)
│   ├── routing.py     # Lead routing engine (rules, territories, round-robin)
│   ├── ai_columns.py  # Computed columns (formulas, conditionals, patterns, buckets)
│   ├── signals.py     # Buying signal detection + composite scoring
│   ├── export_formats.py  # Multi-format export (CSV, JSON, SQL, HubSpot, Salesforce)
│   ├── sandbox.py     # Sandbox testing (preview operations before commit)
│   ├── dedup_stats.py # Dedup statistics dashboard (match rates, quality trends)
│   ├── territory.py   # Territory management (define, assign, bulk-transfer)
│   ├── webhooks.py    # Outbound webhook management (14 event types)
│   ├── dsar.py        # DSAR automation (GDPR access/deletion/portability requests)
│   ├── job_changes.py # Job change detection (role/company changes via fuzzy diff)
│   ├── rbac.py        # Role-based access control (6 default roles, permission checks)
│   └── web/
│       ├── app.py      # FastAPI — 72 API endpoints for all capabilities
│       └── index.html  # Interactive web platform (14-stage pipeline UI)
├── config/
│   └── default.yaml    # Config-driven rubric, ICP, compliance, validation rules
├── db/
│   └── schema.sql      # PostgreSQL schema (entities, audit log, review queue)
├── data/
│   └── sample_leads.csv
├── tests/              # 63 tests across all modules
├── docker-compose.yml  # Postgres + n8n + Ollama (one command)
└── pyproject.toml
```

---

## Roadmap

### Shipped (Tier 1 — MVP)
- [x] Multi-format ingestion (CSV, JSON, XLSX)
- [x] Column-level profiling with fill rates and anomaly detection
- [x] Email normalization (lowercase, trim, plus-tag removal)
- [x] Domain canonicalization (strip protocol/www/path/UTM)
- [x] Company name cleaning (legal suffix removal)
- [x] Blocking-based deduplication (avoids O(n²))
- [x] Exact + fuzzy matching with configurable thresholds
- [x] 4-C AI-readiness scoring with tier assignment
- [x] Before/after impact reporting with rich CLI output
- [x] Config-driven YAML rubric

### Shipped (Tier 2 — V1)
- [x] Full audit log (field, old, new, source, confidence, timestamp, actor)
- [x] Multi-source enrichment waterfall (DNS + website parse + Wikidata API)
- [x] Email validation suite (syntax, MX records, role-based, disposable detection)
- [x] Per-field enrichment provenance + confidence scores
- [x] Contact categorization (valid/invalid/catch-all/risky/role-based/disposable)
- [x] Deliverability scoring per contact (0-1)
- [x] Tech-stack detection from HTML signatures (20+ technologies)
- [x] Interactive HTML dashboard with dark theme

### Shipped (Tier 3 — V2)
- [x] LLM adjudication module for fuzzy-match gray zone (Ollama integration)
- [x] Job title -> seniority + function classification (rule-based + LLM fallback)
- [x] Industry classification from website copy via LLM
- [x] Freshness/decay monitor (90-day cliff detection, risk tiers)
- [x] Quality trend comparison between pipeline runs
- [x] Full pipeline orchestration (`forge run --full`)

### Shipped (Tier 4 — V3: Enterprise Features)
- [x] **Interactive web platform** — FastAPI + JS, 14-stage pipeline UI with progress bars
- [x] **Phone normalization** — E.164 format via Google libphonenumber, carrier/type detection
- [x] **Country normalization** — pycountry + 50+ TLD-to-country mappings + alias resolution
- [x] **Job title standardization** — 15+ abbreviation patterns expanded automatically
- [x] **PII detection** — regex patterns + field name analysis (SSN, credit card, DOB, IP)
- [x] **GDPR flagging** — EU email TLDs, phone prefixes, country field detection
- [x] **CCPA flagging** — California area codes, state field detection
- [x] **Data masking** — SHA-256 hash, partial mask, full redaction
- [x] **Compliance risk score** — 0-100 composite risk assessment
- [x] **ICP fit scoring** — Multi-dimensional (company size, seniority, department, email quality, completeness, domain)
- [x] **ICP tiering** — Tier A (Ideal) through Tier D (Poor) with configurable thresholds
- [x] **Data validation rules engine** — 13+ built-in rules with auto-detection from column names
- [x] **Data health score** — 0-100 with A-F grading, 5 dimensions (completeness, validity, uniqueness, freshness, compliance)
- [x] **Lead-to-account matching** — Domain-based + fuzzy company name matching
- [x] **Cross-object deduplication** — Find duplicates across different data sources
- [x] **SPF/DKIM/DMARC checking** — Domain email security verification via checkdmarc
- [x] **Tech-stack detection** — Expanded to 200+ technologies across 15 categories
- [x] **Dynamic segment builder** — 16 operators + auto-segment generation
- [x] **Data quality alerts** — Configurable thresholds for completeness, duplicates, staleness
- [x] **Gender detection** — 300+ name dictionary with confidence scoring
- [x] **Bounce/suppression management** — Hard/soft bounces, opt-outs, complaint tracking
- [x] **Email pattern detection** — Detect first.last@, flast@, f.last@ patterns per domain
- [x] **Revenue estimation** — Employee count * industry multiplier with range
- [x] **Timezone detection** — 40+ country-to-timezone auto-mapping
- [x] **LinkedIn URL normalization** — Canonical /in/ format extraction
- [x] **State abbreviation** — Full state name to 2-letter code (all 50 US states)
- [x] **Run-all pipeline** — Single API call to execute entire 13-stage pipeline
- [x] **CSV export** — Download processed data as CSV
- [x] **Real-time duplicate prevention** — Check-before-insert API

### Shipped (Tier 5 — V4: Platform Intelligence)
- [x] **MCP server** — Expose engine as AI agent tool (8 tools for Claude/ChatGPT/etc.)
- [x] **Natural language query** — Ask data questions in English ("find stale records", "top 10 by score")
- [x] **Statistical data profiling** — Full column stats (mean, median, std, quantiles, outliers, correlations)
- [x] **Anomaly detection** — Z-score outliers, null spikes, distribution drift vs baseline
- [x] **Data contracts** — Enforceable quality SLAs (schema, null rates, ranges, freshness)
- [x] **Undo/rollback** — Full snapshot history with undo/redo/rollback-to-point
- [x] **Before/after preview** — Detailed diff of all changes (columns added, fields modified)
- [x] **Verification caching** — Don't re-verify recently checked records (configurable TTL)
- [x] **Waterfall enrichment engine** — Multi-provider sequential enrichment with cost tracking
- [x] **Identity graph** — Persistent entity IDs, deterministic + fuzzy matching, golden records
- [x] **Custom scoring models** — Configurable criteria, weights, tiers (GTM + data quality presets)
- [x] **Data lineage tracking** — Field-level provenance (source, transformation, timestamp)
- [x] **Webhook enrichment** — Real-time single-record enrichment on form submit / CRM trigger
- [x] **Scheduled recurring enrichment** — Configurable intervals (hourly to quarterly)
- [x] **API key authentication** — Create, validate, revoke keys with scopes + expiration
- [x] **Token bucket rate limiting** — Per-key configurable rate limits
- [x] **Lookalike scoring** — Cosine similarity to seed centroid for find-more-like-best

### Shipped (Tier 6 — V5: Enterprise Platform)
- [x] **Data retention policies** — Configurable TTLs, auto-flag/delete/anonymize expired records
- [x] **Custom lookup tables** — Built-in country, title, industry, department standardization (200+ mappings)
- [x] **Schema drift detection** — Detect added/removed columns, type changes, null rate spikes, volume anomalies
- [x] **Bulk field operations** — Conditional update, clear, transform (10+ operations: trim, case, prefix, regex, etc.)
- [x] **Lead routing engine** — Rule-based, territory-based, and round-robin assignment
- [x] **Computed/AI columns** — Formula, conditional, pattern, bucket, completeness, recency columns
- [x] **Buying signal detection** — 6 built-in signals + custom definitions, composite scoring, tier assignment
- [x] **Multi-format export** — CSV, JSON, JSONL, SQL INSERT, HubSpot-ready, Salesforce-ready
- [x] **Sandbox testing** — Preview operations in isolation before committing to live data
- [x] **Dedup statistics dashboard** — Duplicate analysis, field-level dupe rates, domain clustering
- [x] **Territory management** — Define territories, assign records, bulk-transfer ownership
- [x] **Outbound webhooks** — Register webhooks for 14 event types, HMAC signing, delivery log
- [x] **DSAR automation** — GDPR/CCPA data subject access, deletion, and portability requests
- [x] **Job change detection** — Monitor contacts for title/company changes via fuzzy diff
- [x] **Role-based access control** — 6 default roles (admin → viewer), granular permission checks
- [x] **72 REST API endpoints** — Full programmatic access to every capability
- [x] **13,000+ lines of Python** across 53 modules

### Vision (Tier 7)
- [ ] Bi-directional CRM sync (HubSpot / Salesforce)
- [ ] Identity graph visualization (force-directed graph)
- [ ] AI research agent (autonomous web research per prospect)
- [ ] Real-time streaming pipeline (Kafka/Redis pub-sub)

---

## What I'd Improve

- **Scale testing:** Current fuzzy matching works well to ~50K records; beyond that, would add LSH (locality-sensitive hashing) for approximate nearest neighbors
- **Enrichment coverage:** Free sources cap out around ~60% match rate; waterfall architecture is ready for paid providers (Clay, Apollo, ZoomInfo)
- **Observability:** Would add OpenTelemetry spans for pipeline stage timing and Prometheus metrics for quality trend monitoring
- **Persistence:** Identity graph and cache are in-memory; production would use Redis for cache and Neo4j/PostgreSQL for the identity graph
- **Frontend:** Build a full React/Next.js UI for the 72 endpoints — current UI covers the core pipeline but not all platform features
- **Testing:** Expand from 63 integration tests to full unit + property-based testing with hypothesis

---

## License

MIT
