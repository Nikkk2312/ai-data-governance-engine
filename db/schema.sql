-- AI-Ready Data Governance Engine — Database Schema
-- Runs on first docker-compose up via init script

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Raw ingested records (immutable source-of-truth)
CREATE TABLE raw_records (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    load_id UUID NOT NULL,
    source_file TEXT,
    row_number INTEGER,
    data JSONB NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_raw_records_load ON raw_records(load_id);

-- Canonical resolved entities (the "golden record")
CREATE TABLE canonical_entities (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_type TEXT NOT NULL DEFAULT 'contact', -- contact | company
    email_normalized TEXT,
    domain_canonical TEXT,
    first_name TEXT,
    last_name TEXT,
    company_name TEXT,
    company_name_clean TEXT,
    title TEXT,
    phone TEXT,
    industry TEXT,
    city TEXT,
    country TEXT,
    website TEXT,

    -- Scoring
    score_completeness REAL,
    score_consistency REAL,
    score_connectedness REAL,
    score_currentness REAL,
    score_composite REAL,
    readiness_tier TEXT, -- AI-Ready | Needs Work | Not AI-Ready

    -- Metadata
    source_record_ids UUID[] DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    last_verified_at TIMESTAMPTZ
);

CREATE INDEX idx_canonical_email ON canonical_entities(email_normalized);
CREATE INDEX idx_canonical_domain ON canonical_entities(domain_canonical);
CREATE INDEX idx_canonical_tier ON canonical_entities(readiness_tier);

-- Audit log (every mutation tracked)
CREATE TABLE audit_log (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_id UUID REFERENCES canonical_entities(id),
    field_name TEXT NOT NULL,
    old_value TEXT,
    new_value TEXT,
    change_type TEXT NOT NULL, -- normalize | dedupe_merge | enrich | validate | manual
    source TEXT, -- wikidata | mx_check | llm | user | fuzzy_match
    confidence REAL, -- 0.0 to 1.0
    actor TEXT DEFAULT 'system', -- system | user:{email}
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_audit_entity ON audit_log(entity_id);
CREATE INDEX idx_audit_time ON audit_log(created_at);

-- Human-in-the-loop review queue
CREATE TABLE review_queue (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_id UUID REFERENCES canonical_entities(id),
    review_type TEXT NOT NULL, -- fuzzy_match | low_confidence | enrichment_conflict
    payload JSONB NOT NULL, -- the records/fields needing review
    confidence REAL,
    status TEXT DEFAULT 'pending', -- pending | approved | rejected | edited
    reviewer TEXT,
    reviewed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_review_status ON review_queue(status);

-- Enrichment provenance (per-field source tracking)
CREATE TABLE enrichment_provenance (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_id UUID REFERENCES canonical_entities(id),
    field_name TEXT NOT NULL,
    value TEXT,
    source TEXT NOT NULL, -- wikidata | website_parse | mx_check | llm | manual
    confidence REAL DEFAULT 1.0,
    verified_at TIMESTAMPTZ DEFAULT NOW(),
    expires_at TIMESTAMPTZ -- for freshness tracking
);

CREATE INDEX idx_provenance_entity ON enrichment_provenance(entity_id);

-- Pipeline runs (for monitoring and trend tracking)
CREATE TABLE pipeline_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    load_id UUID,
    started_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    status TEXT DEFAULT 'running', -- running | completed | failed
    records_ingested INTEGER DEFAULT 0,
    records_output INTEGER DEFAULT 0,
    duplicates_resolved INTEGER DEFAULT 0,
    fields_enriched INTEGER DEFAULT 0,
    avg_score_before REAL,
    avg_score_after REAL,
    config JSONB -- snapshot of the config used
);
