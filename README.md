# AI-Ready Data & Enrichment Governance Engine

> A pipeline that takes a messy CRM export or lead list and returns a clean, deduplicated, enriched, **AI-ready** dataset — scored on a transparent readiness rubric, with a full audit trail and a human-in-the-loop review queue for every low-confidence decision.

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
git clone https://github.com/YOUR_USERNAME/ai-data-governance-engine.git
cd ai-data-governance-engine

# Install (Python 3.11+)
pip install -e ".[email-validation,enrichment]"

# Run the full pipeline (all stages)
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

### With Docker (full stack)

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
| Orchestration | **n8n** (self-hosted) | Free, no node limits, visual workflow |
| Persistence | **PostgreSQL 16** | Real schema, audit trails, SQL chops |
| LLM reasoning | **Ollama** (local) | $0, unlimited, used surgically for gray-zone decisions |
| Human review | **Google Sheets** | Beautiful conditional formatting, accessible |
| Fuzzy matching | **rapidfuzz** | Fast Levenshtein/token_sort for identity resolution |
| Config | **YAML** | Rubric weights, thresholds, field mappings |

---

## Project Structure

```
ai-data-governance-engine/
├── src/engine/
│   ├── cli.py          # Typer CLI — full pipeline orchestration
│   ├── ingest.py       # Multi-format ingestion + column profiling
│   ├── normalize.py    # Email, domain, company, name standardization
│   ├── dedupe.py       # Blocking + exact + fuzzy deduplication
│   ├── scoring.py      # 4-C AI-readiness rubric engine
│   ├── validate.py     # Email validation (MX, SMTP, role-based, disposable)
│   ├── enrich.py       # Enrichment waterfall (DNS, website, Wikidata, tech-stack)
│   ├── llm.py          # LLM adjudication + title/industry classification
│   ├── monitor.py      # Freshness/decay detection + trend tracking
│   ├── audit.py        # Full mutation audit trail with provenance
│   ├── dashboard.py    # Interactive HTML dashboard generator
│   └── report.py       # Terminal-based impact reporting
├── config/
│   └── default.yaml    # Config-driven rubric, thresholds, field weights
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

### Vision (Tier 4)
- [ ] Bi-directional CRM sync (HubSpot / Salesforce)
- [ ] **MCP server** — expose the engine as a tool for AI agents
- [ ] Webhook/API endpoint for real-time enrichment on form submit
- [ ] Multi-source enrichment waterfall with provider fallback
- [ ] Identity-graph visualization
- [ ] PII/compliance flagging (GDPR risk detection)

---

## What I'd Improve

- **Scale testing:** Current fuzzy matching works well to ~50K records; beyond that, would add LSH (locality-sensitive hashing) for approximate nearest neighbors
- **Enrichment coverage:** Free sources cap out around 60% match rate; a production system would add Clay/Apollo/ZoomInfo waterfall
- **Real-time mode:** Currently batch-oriented; the architecture supports webhook triggers but needs an event queue (Redis/Kafka) for true real-time
- **Observability:** Would add OpenTelemetry spans for pipeline stage timing and Prometheus metrics for quality trend monitoring

---

## License

MIT
