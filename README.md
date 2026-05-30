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
pip install -e .

# Run the pipeline on sample data
forge run data/sample_leads.csv

# Profile only (no transforms)
forge profile data/sample_leads.csv

# Export cleaned output
forge run data/sample_leads.csv --output data/cleaned_output.csv

# Use custom config
forge run data/sample_leads.csv --config config/default.yaml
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

**Before:**
```
Records: 12 | Avg fill rate: 71.2% | No dedup | No scoring
```

**After:**
```
┌─────────────────────────────────┐
│   Pipeline Report               │
├─────────────────────────────────┤
│ Records ingested:      12       │
│ Duplicates resolved:   3        │
│ Records output:        9        │
│ Avg fill rate (before): 71.2%   │
├─────────────────────────────────┤
│ AI-Readiness Distribution       │
│ ─────────────────────────────── │
│ AI-Ready:       3  (33.3%)      │
│ Needs Work:     4  (44.4%)      │
│ Not AI-Ready:   2  (22.2%)      │
│ ─────────────────────────────── │
│ Composite Score: 0.643          │
└─────────────────────────────────┘
```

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
│   ├── cli.py          # Typer CLI with rich output
│   ├── ingest.py       # Multi-format ingestion + profiling
│   ├── normalize.py    # Email, domain, company, name standardization
│   ├── dedupe.py       # Blocking + exact + fuzzy deduplication
│   ├── scoring.py      # 4-C AI-readiness rubric engine
│   └── report.py       # Before/after impact reporting
├── config/
│   └── default.yaml    # Configurable rubric, thresholds, field weights
├── db/
│   └── schema.sql      # PostgreSQL schema (entities, audit log, review queue)
├── data/
│   └── sample_leads.csv
├── tests/              # pytest suite
├── docker-compose.yml  # Postgres + n8n + Ollama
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

### In Progress (Tier 2)
- [ ] Full audit log (field, old, new, source, confidence, timestamp)
- [ ] Multi-source enrichment waterfall (Wikidata + website parse)
- [ ] Email validation (MX record + SMTP probe + catch-all detection)
- [ ] Per-field enrichment provenance + confidence scores
- [ ] Phone normalization to E.164
- [ ] Geo standardization (country/state to ISO codes)

### Planned (Tier 3)
- [ ] LLM adjudication for fuzzy-match gray zone (Ollama)
- [ ] Human-in-the-loop review queue (Google Sheets integration)
- [ ] Freshness/decay monitor on schedule (90-day cliff detection)
- [ ] Job title → seniority/function classification via LLM
- [ ] Tech-stack detection from homepage HTML signatures
- [ ] Dataset-level dashboard with readiness distribution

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
