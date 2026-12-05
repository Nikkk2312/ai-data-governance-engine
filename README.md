# AI-Ready Data & Enrichment Governance Engine

[![tests](https://github.com/Nikkk2312/ai-data-governance-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/Nikkk2312/ai-data-governance-engine/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-online-brightgreen.svg)](https://ai-data-governance-engine.onrender.com)
[![Open in Codespaces](https://img.shields.io/badge/Codespaces-run%20in%20browser-24292e.svg?logo=github)](https://codespaces.new/Nikkk2312/ai-data-governance-engine)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Forge takes a messy contact or lead list and gives back a clean one: fields standardised, duplicates merged, emails and phones checked, every record scored, and every change written to an audit log.

![The Deduplicate step on the sample list: 200 records in, 23 merged, 3 pairs sent to a person, 177 out](docs/screenshot-duplicates.png)

## The problem

Contact lists go bad quietly. The same person is in there three times, phone numbers come in five formats, emails are missing, and one job title is written ten ways ("VP Sales", "V.P. of Sales", "vice president, sales").
Every campaign, report and AI model that reads the list then repeats those mistakes.

Gartner predicts that through 2026 organisations will abandon 60% of AI projects that are not supported by AI-ready data, and found that 63% of organisations do not have, or are not sure they have, the right data management practices for AI ([Gartner, February 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)).

## What it does

You give it a CSV, Excel or JSON file. It runs these steps, in the browser or from the command line:

| Step | What happens |
|---|---|
| Profile | Fill rate per column, distinct values, odd values. Common CRM headers ("First Name", "Company Name", "Job Title") are recognised and you are told what was renamed. |
| Normalize | Emails, website domains, company names, people's names, countries and job titles get one spelling. "sr. vp sales" becomes "Senior Vice President of Sales". |
| Phone | Numbers are checked with Google's libphonenumber and written as E.164. |
| Deduplicate | Same email: merged. Same company and near-identical name: merged, with empty fields filled from the copies. Unsure pairs go to a review queue and wait for a person. |
| Validate emails | Format, mail server (MX) lookup, role addresses such as info@, throwaway providers. |
| Enrich | Free sources only: DNS, the company's own home page, Wikidata. Detects 180+ web technologies. Never overwrites a value you supplied. |
| Classify titles | Seniority and function for each job title, by rules. |
| Score | Every record gets a 0 to 1 score on four checks (Complete, Consistent, Connected, Current), a tier, and the reasons it lost points. |
| Compliance | Flags personal data, and records that fall under GDPR or CCPA. |
| ICP fit, lead-to-account, freshness, health | Fit against an ideal customer profile, leads matched to accounts, stale records, and one health grade for the list. |
| Download | The cleaned list as CSV, Excel or JSON, plus the audit log of every change. |

It needs no API keys, no database and no LLM. Optional steps that are switched off say so on the first screen instead of failing.

The code base holds 129 Python modules and 376 API endpoints: the pipeline above plus a wider toolkit (segments, lead routing, lookalike scoring, data contracts, undo and rollback, schema drift checks, an MCP server for AI agents and more). It is an open-source alternative to tools like RingLead, Insycle and Openprise, with no licence fee. Not every module is equally deep. [Honest limits](#honest-limits) says which ones are thin.

| Normalize | Score |
|---|---|
| ![Normalize step with before and after examples](docs/screenshot-normalize.png) | ![Score step with the four checks and the reasons for lost points](docs/screenshot-score.png) |

## Live demo

**[ai-data-governance-engine.onrender.com](https://ai-data-governance-engine.onrender.com)**

Open it, press **Load Sample Data**, then **Run All Steps**. The sample is 200 made-up records with the usual mess in them.

- It runs on a free host that sleeps when idle. The first visit can take about a minute to wake it.
- Uploads are limited to 10 MB and 20,000 rows. Lists are held in server memory for the session only and are dropped after two idle hours.
- There is no login, by design. Do not upload a list with real people in it to a public demo. Run it on your own machine for that.

## Quick start

You need Python 3.11 or newer and git.

macOS and Linux:

```bash
git clone https://github.com/Nikkk2312/ai-data-governance-engine.git
cd ai-data-governance-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Windows (PowerShell):

```powershell
git clone https://github.com/Nikkk2312/ai-data-governance-engine.git
cd ai-data-governance-engine
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

If PowerShell refuses to run the activate script, use `.venv\Scripts\activate.bat` from a Command Prompt window instead.

Then, on any system:

```bash
python -m pytest -q                  # the test suite, offline, under a minute
forge serve                          # web app at http://127.0.0.1:8000
```

Open the address, press **Load Sample Data**, then **Run All Steps**. Press Ctrl+C in the terminal to stop the app. If port 8000 is taken: `forge serve --port 8080`.

![The first screen: upload a file or load the sample, with the status of the optional steps](docs/screenshot-upload.png)

The same pipeline from the command line:

```bash
forge run data/sample_leads.csv              # clean the sample list, results go to forge_output/
forge run data/sample_leads.csv --full       # also validate emails, enrich, classify titles, check freshness
forge run my_list.csv --output cleaned.csv   # your own file, cleaned list written where you say

forge profile data/sample_leads.csv          # profile only, nothing is changed
forge validate data/sample_leads.csv         # email checks only
forge monitor data/sample_leads.csv          # freshness only
forge score data/sample_leads.csv            # score only
forge sample my_copy.csv                     # write a fresh copy of the sample list
python scripts/smoke_test.py                 # start the app, run every step over HTTP, stop it
```

`forge run` on the sample list prints this (shortened):

```text
Records ingested:       200
Duplicates resolved:    23    (20 exact email clusters, 6 fuzzy pairs)
Waiting for a person:   3 pairs, in review_queue.json
Records output:         177
Values cleaned:         377   (emails, domains, company names, job titles)
Phones:                 153 valid, written as E.164

AI-Ready       109   61.6%
Needs Work      68   38.4%
Not AI-Ready     0    0.0%

Completeness    0.995
Consistency     0.996
Connectedness   0.784
Currentness     0.558
COMPOSITE       0.855

forge_output/: cleaned_sample_leads.csv, dashboard.html, review_queue.json, audit_log.json
```

Other ways to run it:

| Option | How | Notes |
|---|---|---|
| uv | `uv sync --extra dev`, then `uv run forge serve` | No virtual environment to activate. |
| GitHub Codespaces | [Open in Codespaces](https://codespaces.new/Nikkk2312/ai-data-governance-engine) | Installs the requirements and starts the web app on port 8000. |
| Docker Compose | `cp .env.example .env`, then `docker compose up -d` | Starts optional Postgres, n8n and Ollama containers only. The engine does not need them. See [Honest limits](#honest-limits). |

## How it works

```mermaid
flowchart LR
    A[Upload CSV, Excel or JSON] --> B[Profile]
    B --> C[Normalize fields and phones]
    C --> D{Duplicate?}
    D -- sure --> E[Merge and fill gaps]
    D -- not sure --> F[Review queue, a person decides]
    E --> G[Validate emails, enrich, classify titles]
    F --> G
    G --> H[Score each record]
    H --> I[Compliance, ICP fit, freshness, health]
    I --> J[Download clean list and audit log]
```

Every step is a plain function over a pandas DataFrame in `src/engine/`. The web app (`src/engine/web/app.py`, FastAPI) and the command line (`src/engine/cli.py`, Typer) call the same functions, so they give the same result. Every change goes through one audit log with the field, the old value, the new value, the source and the time.

### The scoring rubric

Built on the usual definition of AI-ready data: Complete, Consistent, Connected, Current. Each check scores 0 to 1. Each score comes with its reasons.

| Check | Weight | What it measures | How it is scored |
|---|---|---|---|
| **Complete** | 0.30 | Are the key fields filled? | Share of required fields filled (email, first name, last name, company, domain), plus up to 0.2 for optional ones (phone, title, industry, city, country), capped at 1. |
| **Consistent** | 0.25 | Are the formats valid? | Share of format checks passed: email, domain, phone, name casing. |
| **Connected** | 0.25 | Can it be joined to a company? | Has a company name. Email domain matches the company website. Email or domain verified by a lookup (half credit when nothing has been verified yet). |
| **Current** | 0.20 | How fresh is it? | Full score up to 30 days old, a straight line down to 0.1 at 90 days, 0 at 180 days. 0.6 when the record has no date. |

Tiers: AI-Ready (0.80 and up), Needs Work (0.50 to 0.79), Not AI-Ready (below 0.50).

### How duplicates are decided

Comparing every record with every other one does not scale, so the engine works in layers:

1. **Normalize first.** This removes the easy duplicates before any matching.
2. **Blocking.** Records are grouped by email domain or company domain, and only compared inside their group.
3. **Exact match** on the normalised email: merged at once.
4. **Fuzzy match inside a group** with `rapidfuzz.token_sort_ratio` on the name. 92 or higher: merged, unless the two records carry different emails and no shared phone. Below 75: not a match.
5. **The gray zone** (75 to 92, and same name with different emails) goes to the review queue. With `--llm` and a local Ollama model running, the model is asked first and its answer is used only above a confidence of 0.8.
6. **Survivorship.** The most complete record wins, empty fields are filled from the copies, and the merged records are listed in the audit log.

A pair the engine is not sure about is never merged silently.

## Project layout

```text
ai-data-governance-engine/
  src/engine/
    cli.py              the forge command
    ingest.py           file loading and profiling
    columns.py          finds the email, name, company and date columns under their many spellings
    normalize.py        emails, domains, company names, names, countries
    title_standardization.py   job titles
    phone.py            phone checks and E.164
    dedupe.py           blocking, exact and fuzzy matching, merging, lead-to-account
    validate.py         email checks (format, MX, role, throwaway, SPF, DKIM, DMARC)
    enrich.py           DNS, home page, Wikidata, technology detection
    scoring.py          the four-check rubric
    compliance.py       personal data, GDPR and CCPA flags, masking
    icp.py, monitor.py, health.py   ICP fit, freshness, health grade
    audit.py            the audit log
    llm.py              optional local LLM (Ollama) for unclear pairs and titles
    mcp_server.py       the engine as tools for AI agents (MCP)
    web/app.py          FastAPI app, 376 API endpoints
    web/index.html      the web UI, one file, no build step
    ...                 about 110 more toolkit modules
  config/default.yaml   rubric weights, thresholds, field lists
  data/sample_leads.csv 200 made-up records
  scripts/              sample generator, smoke test
  tests/                the test suite
  docs/                 screenshots
  db/schema.sql         a Postgres schema for future persistence (not used yet)
  docker-compose.yml    optional Postgres, n8n and Ollama containers
  render.yaml           settings for the live demo host
  pyproject.toml, requirements.txt
```

| Layer | Tool | Why |
|---|---|---|
| Core engine | Python 3.11+, pandas, rapidfuzz | Plain functions over DataFrames |
| Web app | FastAPI and plain JavaScript | One HTML file, no build step |
| Command line | Typer and Rich | The `forge` command |
| Phone checks | Google libphonenumber | E.164, line type |
| Countries | pycountry | ISO country names |
| Email security | dnspython | MX, SPF, DKIM and DMARC lookups (uses checkdmarc if it is installed) |
| LLM, optional | Ollama on your own machine | Only for gray-zone pairs and titles the rules cannot place |
| Config | YAML | Weights, thresholds, field lists |
| Optional containers | PostgreSQL 16, n8n | In `docker-compose.yml` for later persistence and workflows. The engine does not read or write them yet. |

<details>
<summary>The toolkit modules, by theme</summary>

```text
segment.py            segment builder (16 operators, auto-segments)
transforms.py         name split, LinkedIn URLs, timezones, email patterns, US state codes
alerts.py             data quality alerts with thresholds
gender.py             gender guess from first names (260+ names)
bounces.py            bounce and suppression lists
profiling.py          statistical profiling (distributions, outliers, correlations)
rollback.py           undo and rollback with snapshot history
cache.py              verification result cache with a time limit
contracts.py          data contracts (schema, null rates, ranges, freshness)
waterfall.py          multi-provider enrichment order with fallbacks
lineage.py            field-level lineage
identity.py           identity graph (entity ids, golden records)
scoring_models.py     custom scoring models
nlq.py                questions in plain English ("find stale records")
scheduler.py          schedules for recurring runs
auth.py               API keys and a token bucket rate limiter
lookalike.py          lookalike scoring against seed records
retention.py          retention rules (flag, delete, anonymise)
lookup.py             lookup tables for countries, titles, industries, departments
drift.py              schema drift checks
bulk_ops.py           bulk field updates
routing.py            lead routing (rules, territories, round robin)
ai_columns.py         computed columns (formulas, conditions, patterns, buckets)
signals.py            buying signals and a combined score
export_formats.py     CSV, JSON, JSONL, SQL, HubSpot-ready and Salesforce-ready files
sandbox.py            try an operation before committing it
dedup_stats.py        duplicate statistics
territory.py          territories and bulk transfer
webhooks.py           outbound webhook register (14 event types)
dsar.py               data subject requests (access, deletion, portability)
job_changes.py        job change detection
rbac.py               roles and permission checks (6 default roles)
rules.py              validation rules (13 built in, auto-detected from column names)
dashboard.py          the HTML dashboard
report.py             the terminal report
```

The rest are in `src/engine/`. Each file starts with a line that says what it does.

</details>

## Configuration

Nothing has to be set. These environment variables change the defaults (`.env.example` lists them with comments; the engine reads the environment and does not load a `.env` file by itself):

| Variable | Default | What it does |
|---|---|---|
| `FORGE_MAX_UPLOAD_MB` | 10 | Largest upload the web app accepts |
| `FORGE_MAX_ROWS` | 20000 | Most rows per list in the web app |
| `FORGE_MAX_SESSIONS` | 20 | Lists kept in memory at once |
| `FORGE_SESSION_IDLE_MINUTES` | 120 | Idle time before a list is dropped |
| `FORGE_VALIDATE_BUDGET_SECONDS` | 25 | Time the Validate step may spend on lookups |
| `FORGE_ENRICH_BUDGET_SECONDS` | 40 | Time the Enrich step may spend on lookups |
| `FORGE_CONFIG` | not set | A YAML file to use in place of `config/default.yaml` |
| `FORGE_SUPPRESSION_FILE` | not set | One email or domain per line, for the MCP `check_suppression` tool |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | `http://localhost:11434`, `llama3.1:8b` | The optional local LLM |
| `FORGE_DISABLE_LLM` | not set | Set to 1 to keep the LLM step off |

Rules live in `config/default.yaml`: the rubric weights and required fields, the duplicate thresholds (92 and 75), the staleness limit (90 days), the ICP profile, and the compliance and validation settings. Copy it, change it, and pass it with `forge run my_list.csv --config my.yaml`.

## Tests

```bash
python -m pytest -q             # the whole suite
python scripts/smoke_test.py    # real HTTP against a locally started app
```

The suite switches the network off (`tests/conftest.py`), so it gives the same result anywhere and needs no keys. It includes a small hand-made list with known duplicates, missing fields and messy titles, and checks the exact output: which records merge, which pair goes to review, how each title is rewritten, and that each score follows the rubric above.

GitHub Actions runs the suite, the `forge run` command and the smoke test on every push and pull request, on Linux, Windows and macOS.

## Honest limits

- **Memory only.** Lists, the review queue and the audit log live in the server's memory for the session. A restart clears them. Nothing is written to a database yet. `db/schema.sql` and the Postgres and n8n containers in `docker-compose.yml` are groundwork for that and are not used by the engine.
- **No login.** The web app has no accounts. A session id works like a link: whoever has it can use that list. Fine for a demo or one machine, not for a shared server with real data.
- **Free sources only.** Enrichment reads DNS, the company's home page and Wikidata. It will not find what a paid data provider finds. The order-of-providers module (`waterfall.py`) is ready for more sources.
- **Email checks stop at the mail server.** By default an address is checked for format and a mail server. Asking the server about the mailbox itself is off (`forge validate --smtp` turns it on; many networks block it).
- **The LLM is optional and off by default.** Without Ollama running, rules do the work and unclear pairs wait for a person.
- **Size.** The web app is set for lists up to 20,000 rows. Matching is done inside company groups, so it scales with group size, but it has not been tuned for millions of rows. Two limits keep a worst-case list in check, and the result says so when either applies: a company group of more than 1,000 records is compared in parts, in name order, and the review queue lists at most 2,000 pairs (`max_review_pairs` in `config/default.yaml`); pairs found after that are counted, not listed, and their records are kept unmerged.
- **Thin modules.** The pipeline steps above are real and tested. Some toolkit modules are simpler than their names suggest, and their answers say so:
  - Nothing outside the engine is called: `webhooks` (payloads are built and signed, nothing is sent), `right_to_deletion` (no other system is connected), `waterfall` (its default providers are not set up), `dnc_list` (your own list only, national registers are not consulted), `visitor_tracking` (a sample address table only), `compliance_docs` (draft templates to fill in, not an assessment), `ai_email_writer` and `ai_research` (fixed templates over the fields you give them, no model).
  - Rules, not trained models, whatever the file name says: `bounce_prediction`, `next_best_action`, `recommendations`, `phone_intelligence`, `catch_all_detection`, `ai_icp`, `ai_quality_rules`, `ai_columns`.
  - Registers kept in memory, with real lookups but no storage or timer behind them: `ab_testing`, `bounces`, `cache`, `company_hierarchy`, `competitor_intel`, `compliance_audit`, `consent`, `cross_device`, `dedup_stats`, `enrichment_credits`, `enrichment_history`, `lineage`, `multi_model`, `org_chart`, `ownership_transfer`, `prompt_manager`, `rbac`, `scheduler`, `sync_health`, `tech_change_detection`, `tombstone`.
- **Not exercised here.** The Docker Compose file and the Codespaces setup are not covered by the automated tests.

## Roadmap

- [ ] Persistence: sessions, audit log and review queue in Postgres
- [ ] Two-way CRM sync (HubSpot, Salesforce)
- [ ] Identity graph view
- [ ] Research agent that reads the web for each account
- [ ] Streaming pipeline for records as they arrive
- [ ] Locality-sensitive hashing for fuzzy matching on very large lists
- [ ] Timing and quality metrics per pipeline step

<details>
<summary>What is built so far</summary>

**Core pipeline**
- [x] CSV, JSON and XLSX loading, with separator and encoding detection
- [x] Column profiling with fill rates and odd values
- [x] Email normalisation (lower case, trim, plus-tag removal)
- [x] Domain clean-up (protocol, www, path and tracking tags removed)
- [x] Company name cleaning (legal suffixes removed)
- [x] Duplicate matching in blocks, exact and fuzzy, with thresholds in the config
- [x] Four-check readiness score with tiers and reasons
- [x] Before and after report in the terminal
- [x] Rubric driven by a YAML config

**Trust and enrichment**
- [x] Audit log (field, old, new, source, confidence, time, actor)
- [x] Enrichment from DNS, the home page and Wikidata, with the source kept per field
- [x] Email checks (syntax, MX, role addresses, throwaway providers)
- [x] Contact categories (valid, invalid, catch-all, risky, role-based, disposable)
- [x] Deliverability score per contact
- [x] Technology detection from page signatures (180+ technologies in 16 groups)
- [x] HTML dashboard

**Classification and freshness**
- [x] Optional LLM step for gray-zone duplicate pairs (Ollama)
- [x] Job title to seniority and function (rules first, LLM fallback)
- [x] Industry from website copy (LLM, optional)
- [x] Freshness monitor (90-day limit, risk tiers)
- [x] Quality trend between runs
- [x] Whole pipeline in one command (`forge run --full`)

**Web app and data rules**
- [x] Web app with a 14-screen pipeline: upload, profile and 12 steps
- [x] Phone numbers in E.164 with line type (Google libphonenumber)
- [x] Country names (pycountry, 50 web-suffix-to-country mappings, common aliases)
- [x] Job title standardisation with abbreviations expanded
- [x] Personal data detection (patterns and field names: SSN, card number, date of birth, IP address)
- [x] GDPR flags (EU email suffixes, phone prefixes, country field)
- [x] CCPA flags (California area codes, state field)
- [x] Masking (SHA-256 hash, partial mask, full redaction)
- [x] Compliance risk score, 0 to 100
- [x] ICP fit score on several dimensions, with tiers A to D
- [x] Validation rules (13 built in, picked from column names)
- [x] Health score, 0 to 100, graded A to F
- [x] Lead-to-account matching (domain first, then fuzzy company name)
- [x] Duplicates across two lists
- [x] SPF, DKIM and DMARC lookups
- [x] Segment builder (16 operators)
- [x] Data quality alerts
- [x] Gender guess from first names (260+ names, with confidence)
- [x] Bounce and suppression lists
- [x] Email pattern detection per domain (first.last@, flast@)
- [x] Revenue estimate from head count and industry
- [x] Timezone from country (40+ countries)
- [x] LinkedIn URL clean-up
- [x] US state names to two-letter codes
- [x] One API call that runs the whole pipeline
- [x] CSV, Excel and JSON download
- [x] Check-before-insert duplicate API

**Platform**
- [x] MCP server with 8 tools for AI agents
- [x] Questions in plain English over the list
- [x] Statistical profiling (mean, median, quantiles, outliers, correlations)
- [x] Anomaly checks (z-score outliers, null spikes, drift against a baseline)
- [x] Data contracts
- [x] Undo, redo and rollback to a snapshot
- [x] Before and after preview of changes
- [x] Verification cache
- [x] Enrichment waterfall with cost tracking
- [x] Identity graph with golden records
- [x] Custom scoring models
- [x] Field-level lineage
- [x] Single-record enrichment endpoint for forms and CRM triggers
- [x] Schedules for recurring runs
- [x] API keys with scopes and expiry, token bucket rate limiter
- [x] Lookalike scoring

**Operations**
- [x] Retention rules
- [x] Lookup tables for countries, titles, industries and departments
- [x] Schema drift checks
- [x] Bulk field operations
- [x] Lead routing (rules, territories, round robin)
- [x] Computed columns
- [x] Buying signals (6 built in, plus your own)
- [x] Export as CSV, JSON, JSONL, SQL, HubSpot-ready and Salesforce-ready files
- [x] Sandbox for trying an operation first
- [x] Duplicate statistics
- [x] Territories
- [x] Outbound webhook register (14 event types, HMAC signing)
- [x] Data subject requests (access, deletion, portability)
- [x] Job change detection
- [x] Roles and permission checks (6 default roles)
- [x] 376 API endpoints
- [x] 40,000+ lines of Python in 129 modules

Items that are simulated or memory-only are named under [Honest limits](#honest-limits).

</details>

## Licence

MIT. See [LICENSE](LICENSE).

Personal open-source project.
