# Architecture & Technical Design

This document complements the main [README.md](../README.md) with low-level architecture details for engineers reviewing or extending the system.

---

## 1. Design Principles

1. **Right Tool for the Job (Hybrid Architecture):** Use LLMs only for unstructured synthesis (Agent 1), strategy design (Agent 2), and copy generation (Agent 3). Keep transactional state, rule matching, reminder evaluation, and metrics deterministic (Agents 4–5).
2. **Configuration Over Hardcoding:** Domain rules live in `config/cluster_config.py` and `config/enrollment_config.py`; prompts live in `prompts/`; database schemas live in `.sql` files. Updating outreach channels, document requirements, or FAQ entries requires zero agent code edits.
3. **Graceful Degradation:** External LLM calls are isolated behind validation, retry, rate-limit backoff, and single-state fallback paths so one transient failure never invalidates an entire batch.
4. **Contract-First Artifacts:** Agents communicate through versioned JSON files (`outputs/*.json`) and normalized SQLite tables, making each stage independently inspectable, testable, and replaceable.

---

## 2. Database Schema (ER Diagrams)

### A. Regional Intelligence Database (`database/iac_database.db`)
Defined in [`database/schema.sql`](../database/schema.sql). Populated with 15 Indian states.

```mermaid
erDiagram
    states ||--|| economic_indicators : "has"
    states ||--|| youth_demographics : "has"
    states ||--|| skill_training : "has"
    states ||--|| clusters : "assigned"

    states {
        int state_id PK
        text state_name UK
        int area_sq_km
        int total_population
        real decadal_growth_rate
        int rural_population
        real rural_pct
        int urban_population
        real urban_pct
        real pop_density_per_sq_km
        int sex_ratio
    }
    economic_indicators {
        int econ_id PK
        int state_id FK
        real literacy_rate_pct
        real gsdp_current_cr_2022_23
        real gsdp_growth_current_pct_2022_23
        real unemp_rate_2023_24
    }
    youth_demographics {
        int youth_id PK
        int state_id FK
        int youth_15_29_total
        int youth_15_29_male
        int youth_15_29_female
        int youth_15_29_rural
        int youth_15_29_urban
        real youth_pct_of_population
    }
    skill_training {
        int skill_id PK
        int state_id FK
        int pmkvy_trained_2023_24
        real pmkvy_rate_per_lakh_youth
    }
    clusters {
        int cluster_row_id PK
        int state_id FK
        int cluster_label
        text cluster_persona
    }
```

### B. Enrollment Database (`iac_gpi_project.db`)
Defined in [`config/enrollment_schema.sql`](../config/enrollment_schema.sql). Auto-initialized by `EnrollmentAgent._init_schema()`.

```mermaid
erDiagram
    enrollment_users ||--o{ enrollment_documents : "uploads"
    enrollment_users ||--o| enrollment_orientation : "books"
    enrollment_users ||--o{ enrollment_activity_log : "logs"

    enrollment_users {
        int user_id PK
        text name
        text state_name
        text contact
        text current_stage
        text status
        text registered_at
        text last_activity_at
        text last_progress_at
    }
    enrollment_documents {
        int doc_id PK
        int user_id FK
        text document_type
        text uploaded_at
    }
    enrollment_orientation {
        int orientation_id PK
        int user_id FK
        text scheduled_date
        text status
    }
    enrollment_activity_log {
        int log_id PK
        int user_id FK
        text action
        text details
        text timestamp
    }
```

---

## 3. LLM Reliability & Batching Flow (Agents 2 & 3)

Agents 2 (`CampaignStrategyAgent`) and 3 (`ContentGenerationAgent`) share the same reliability parameters:

| Constant | Value | Purpose |
|---|---:|---|
| `MAX_STATES_PER_CALL` | `4` | Caps batch size inside a cluster to prevent truncated JSON and homogenized copy |
| `MAX_RETRIES` | `2` | Allows up to 3 total chunk attempts (`MAX_RETRIES + 1`) before falling back |
| `RETRY_WAIT_SECONDS` | `8s` | Backoff between validation/parse retries |
| `RATE_LIMIT_WAIT_SECONDS` | `45s` | Backoff when Gemini returns `RESOURCE_EXHAUSTED` |
| `CALL_DELAY_SECONDS` | `5s` | Pacing between consecutive API calls for free-tier stability |

```mermaid
flowchart LR
    A["Group states by Cluster ID"] --> B["Chunk into groups of <= 4"]
    B --> C["Invoke Gemini (multi-state prompt)"]
    C --> D["Normalize multi-part response & strip markdown fences"]
    D --> E{"Valid JSON AND<br/>all states present?"}
    E -->|Yes| F["Merge into results"]
    E -->|No / Error| G{"Retries left?"}
    G -->|Yes| H["Wait (8s, or 45s on 429)"]
    H --> C
    G -->|No| I["Fallback: single-state prompt per state"]
    I --> J{"Succeeded?"}
    J -->|Yes| F
    J -->|No| K["Insert schema-safe stub with _error: true"]
    K --> F
```

**Temperature Tuning:**
- Agent 1 (`StateIntelligenceAgent`): `0.3` — analytical, factual synthesis.
- Agent 2 (`CampaignStrategyAgent`): `0.4` — structured strategic planning.
- Agent 3 (`ContentGenerationAgent`): `0.5` — engaging, channel-adapted creative writing.

---

## 4. Enrollment Funnel State Machine (Agent 4)

```mermaid
stateDiagram-v2
    [*] --> REGISTERED : register_user()
    REGISTERED --> DOCUMENTS_UPLOADED : upload_document() [all 4 docs uploaded]
    DOCUMENTS_UPLOADED --> ORIENTATION_SCHEDULED : schedule_orientation()
    ORIENTATION_SCHEDULED --> ORIENTATION_SCHEDULED : reschedule
    ORIENTATION_SCHEDULED --> ORIENTATION_COMPLETED : complete_orientation()
    ORIENTATION_COMPLETED --> ENROLLED : mark_enrolled()
    ENROLLED --> [*]
```

**Required Documents (`config/enrollment_config.py`):**
`ID Proof`, `Address Proof`, `Educational Certificate`, `Passport Photo`.

**Guardrails:**
- Invalid document types are rejected immediately with the allowed checklist.
- Duplicate document uploads are idempotent.
- Scheduling orientation before all documents are uploaded returns a clear error.
- Finalizing enrollment before orientation completion is blocked.
- `answer_faq()` updates `last_activity_at` **only**—never `last_progress_at`—preventing reminder starvation for users who ask questions without progressing.

---

## 5. Threshold Configuration Comparison (Agents 4 & 5)

| Funnel Stage | Agent 4 Reminder Threshold | Agent 5 Dropout Risk Flag Threshold |
|---|---:|---:|
| `REGISTERED` | 2 days | 5 days |
| `DOCUMENTS_UPLOADED` | 3 days | 5 days |
| `ORIENTATION_SCHEDULED` | 1 day | 3 days |
| `ORIENTATION_COMPLETED` | — | — |
| `ENROLLED` | — | — |

**Global Strategy Flag Thresholds (Agent 5):**
- `HIGH_DROPOUT_THRESHOLD_PCT = 30.0`
- `LOW_CONVERSION` when `total_registered >= 3` and `conversion_rate_pct < 20.0`
- `LOW_FAQ_MATCH_RATE_THRESHOLD_PCT = 60.0`

---

## 6. Note on `prompts/enrollment_prompt.py`

`prompts/enrollment_prompt.py` contains a dynamic LLM system-prompt template prepared for a future conversational chatbot wrapper around Agent 4. The current `EnrollmentAgent` intentionally runs in deterministic, zero-cost mode for FAQs and funnel management.
