# IAC Agentic AI — Regional Youth Outreach & Enrollment System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Google%20Gemini%20(LangChain)-4285F4?logo=google&logoColor=white)
![ML](https://img.shields.io/badge/ML-K--Means%20%7C%20scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Database](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-Hybrid%205--Agent%20Pipeline-2E7D32)

An end-to-end **hybrid multi-agent AI system** built for **Industry Academy Community (IAC) / Cloud Counselage Foundation** to turn state-level socioeconomic data across India into tailored youth outreach strategies, ready-to-send campaign assets, stateful enrollment workflows, and zero-cost real-time funnel analytics.

> **TL;DR for Reviewers & Hiring Managers:** Instead of throwing an LLM at every step, this system uses **unsupervised ML (K-Means)** for data-driven state segmentation, **Google Gemini** selectively where synthesis and creative copy add value (Agents 1–3), and **deterministic Python + SQLite** where reliability, latency, reproducibility, and zero marginal cost matter (Agents 4–5).

---

## Table of Contents

- [Problem Solved](#problem-solved)
- [Approach & System Architecture](#approach--system-architecture)
- [Key Engineering Decisions](#key-engineering-decisions)
- [The 5-Agent Pipeline](#the-5-agent-pipeline)
- [State Segmentation (ML Layer)](#state-segmentation-ml-layer)
- [Professional Use Cases](#professional-use-cases)
- [Quickstart](#quickstart)
- [Sample Outputs](#sample-outputs)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Known Gaps & Roadmap](#known-gaps--roadmap)
- [Author](#author)

---

## Problem Solved

Large-scale youth skilling and career-readiness programs in India face four compounding operational problems:

1. **One-size-fits-all outreach fails:** States differ drastically in literacy (61.8% in Bihar vs. 94.0% in Kerala), urbanization (11.3% vs. 50.8%), unemployment (0.9% vs. 7.2%), and vocational training density. Running the same digital campaign everywhere wastes budget and misses underserved rural youth.
2. **Manual strategy-to-content bottlenecks:** Translating raw Census, GSDP, unemployment, and PMKVY indicators into localized campaign plans and channel-specific copy (WhatsApp, SMS, email, posters, community announcements) across 15 states is slow and inconsistent.
3. **Enrollment drop-off without stateful tracking:** Prospective learners stall between registration, document upload, and orientation. Without stage-aware tracking and timely reminders, acquisition spend leaks before enrollment completes.
4. **LLM cost, latency, and fragility:** Naive agentic pipelines burn API quota with one-call-per-state prompts, break on malformed JSON or multi-part responses, and needlessly invoke LLMs for rule-based tasks like FAQs, reminders, and metrics.

**This project solves all four** with a modular, config-driven pipeline connecting public socioeconomic data → K-Means segmentation → grounded LLM strategy/content generation → deterministic enrollment & analytics feedback loop.

---

## Approach & System Architecture

```mermaid
flowchart TD
    A["Public Datasets (15 Indian States)<br/>Census · GSDP · Unemployment · Youth 15–29 · PMKVY"] --> B["Feature Engineering & StandardScaler<br/>(Notebooks/IAC_Master_ML_Dataset.ipynb)"]
    B --> C["K-Means Clustering (K = 4)<br/>(Notebooks/KMeans_final_model_agentic_AI.ipynb)"]
    C --> D[("database/iac_database.db<br/>5 normalized tables")]
    C --> M["models/<br/>kmeans_model_new.pkl · scaler_new.pkl"]

    subgraph LLM ["LLM Layer — Google Gemini via LangChain (Selective & Batched)"]
        direction TB
        A1["Agent 1: State Intelligence<br/>Generates structured state reports"]
        A2["Agent 2: Campaign Strategy<br/>Cluster-batched (max 4 states/call)"]
        A3["Agent 3: Content Generation<br/>Multi-channel ready-to-send assets"]
        A1 -->|"outputs/state_intelligence.json"| A2
        A1 -.->|"persona & demographics"| A3
        A2 -->|"outputs/campaign_strategy.json"| A3
    end

    D --> A1

    subgraph DET ["Deterministic Layer — Python + SQLite (Zero API Cost)"]
        direction TB
        A4["Agent 4: Enrollment Agent<br/>Funnel state machine · FAQs · Reminders"]
        DB2[("iac_gpi_project.db<br/>4 enrollment tables")]
        A5["Agent 5: Monitoring & Analytics<br/>Conversion · Dropout risk · Strategy flags"]
        A4 <--> DB2
        DB2 --> A5
    end

    A3 -->|"outputs/content_pack.json"| OUT["Campaign Assets Ready for Dispatch"]
    A1 -.->|"cluster/persona context"| A5
    A2 -.->|"channel/priority context"| A5
    A5 -->|"strategy_flags (outputs/analytics_report.json)"| FB["Feedback Loop → Tune Agent 2 / Outreach"]
```

---

## Key Engineering Decisions

These choices reflect production engineering trade-offs rather than demo shortcuts:

| Decision | Why It Matters |
|---|---|
| **Hybrid LLM + Deterministic Split** | Agents 1–3 use Gemini for synthesis and creative writing. Agents 4–5 use pure SQL + Python for funnel integrity, FAQ lookup, reminder scheduling, and analytics—delivering **0 API cost, sub-second execution, and 100% deterministic reproducibility**. |
| **K = 4 over K = 2 despite lower Silhouette** | `K=2` scored higher (`0.3903`) but collapsed 15 states into an unusable **14 vs. 1** split. `K=4` (`0.2026`) produced balanced, actionable outreach segments (`1, 7, 3, 4` states). Documented in `Notebooks/KMeans_final_model_agentic_AI.ipynb`. |
| **Cluster-Batched LLM Calls with Fallback** | Agents 2 and 3 batch states by cluster (`MAX_STATES_PER_CALL = 4`) to cut API usage without causing JSON truncation or copy-pasted output. Every response is validated for valid JSON and missing keys, retried with rate-limit backoff (`RESOURCE_EXHAUSTED`), and falls back to **single-state prompts** on persistent batch failure. |
| **Strict Grounding Hierarchy** | Agent 2 injects Agent 1's actual state metrics and findings; Agent 3 *expresses* Agent 2's strategy rather than inventing a new one—minimizing drift and hallucinations across stages. |
| **Multi-Part Response Normalization** | `_extract_response_text()` / `extract_text()` handles both plain string and list/dict multi-part payloads returned by `langchain-google-genai`, preventing fragile parser crashes. |
| **Dual Timestamp Tracking in Enrollment** | `enrollment_users` tracks `last_activity_at` (any interaction, including FAQs) separately from `last_progress_at` (funnel-advancing actions only). A chatty user who never uploads documents **still receives stalled-stage reminders**. |
| **Separation of Concerns & API Readiness** | Business rules (`config/cluster_config.py`, `config/enrollment_config.py`), prompt templates (`prompts/`), and SQL schemas (`database/schema.sql`, `config/enrollment_schema.sql`) live outside agent logic. Every `EnrollmentAgent` method takes primitives and returns plain dicts, ready to mount behind FastAPI/Flask without rewriting. |

> For the complete technical design—ER schema, retry state machine, and threshold configs—see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## The 5-Agent Pipeline

| # | Agent | Module | Execution Mode | Primary Input | Output Artifact |
|---|---|---|---|---|---|
| 1 | **State Intelligence Agent** | [`agents/state_agent.py`](agents/state_agent.py) | Gemini LLM | `database/iac_database.db`, `cluster_config.py` | `outputs/state_intelligence.json` |
| 2 | **Campaign Strategy Agent** | [`agents/campaign_agent.py`](agents/campaign_agent.py) | Gemini LLM (batched) | `outputs/state_intelligence.json` | `outputs/campaign_strategy.json` |
| 3 | **Content Generation Agent** | [`agents/content_agent.py`](agents/content_agent.py) | Gemini LLM (batched) | Agent 1 + Agent 2 JSON outputs | `outputs/content_pack.json` |
| 4 | **Enrollment Agent** | [`agents/enrollment_agent.py`](agents/enrollment_agent.py) | Deterministic (SQLite) | User actions & `enrollment_config.py` | `iac_gpi_project.db` (4 tables) |
| 5 | **Monitoring & Analytics Agent** | [`agents/analytics_agent.py`](agents/analytics_agent.py) | Deterministic (SQL + Python) | `iac_gpi_project.db` + Agent 1/2 context | `outputs/analytics_report.json` |

**Enrollment Funnel Managed by Agent 4:**
```text
REGISTERED → DOCUMENTS_UPLOADED → ORIENTATION_SCHEDULED → ORIENTATION_COMPLETED → ENROLLED
```

**Strategy Flags Raised by Agent 5:**
- `HIGH_DROPOUT`: Active stalled users ≥ **30%** in a state (`5 days` at `REGISTERED` / `DOCUMENTS_UPLOADED`, `3 days` at `ORIENTATION_SCHEDULED`).
- `LOW_CONVERSION`: Conversion rate `< 20%` (for states with ≥ 3 registrations).
- `FAQ_KNOWLEDGE_GAP`: FAQ keyword match rate `< 60%`, signaling updates needed in `FAQ_KNOWLEDGE_BASE`.

---

## State Segmentation (ML Layer)

Clustering uses **7 standardized features** (`StandardScaler` + `KMeans(n_clusters=4, random_state=42, n_init=20)`):
`literacy_rate_pct`, `urban_pct`, `pop_density_per_sq_km`, `gsdp_growth_current_pct_2022_23`, `unemp_rate_2023_24`, `youth_pct_of_population`, and `pmkvy_rate_per_lakh_youth`.

| Cluster | Outreach Persona (`cluster_config.py`) | Priority | Recommended Channels | States (n = 15) |
|---:|---|---|---|---|
| **0** | Skilling Active but Employment Gap | Medium | WhatsApp, Email, Skill Workshops | Kerala *(1)* |
| **1** | Emerging Growth States | Medium | WhatsApp, SMS, Community Meetings | Andhra Pradesh, Assam, Gujarat, Madhya Pradesh, Odisha, Rajasthan, Telangana *(7)* |
| **2** | Highly Educated Urban Workforce | Low | WhatsApp, Email, LinkedIn, Career Webinars | Karnataka, Maharashtra, Tamil Nadu *(3)* |
| **3** | High Priority Rural Youth | **High** | SMS, WhatsApp, Community Champions, Posters, Village Awareness Drives | Bihar, Jharkhand, Uttar Pradesh, West Bengal *(4)* |

---

## Professional Use Cases

This architecture generalizes directly beyond IAC to any multi-region outreach, onboarding, or program-delivery workflow:

- **NGOs & Skilling Foundations:** Prioritize high-need districts with data-backed channel mixes and track learner onboarding from inquiry to enrollment.
- **Corporate CSR & Workforce Initiatives:** Generate auditable, region-specific awareness campaigns and monitor conversion/dropout KPIs across states.
- **EdTech & Regional Customer Acquisition:** Segment geographies by readiness indicators, produce grounded multi-channel copy batches, and operate rule-based lead nurturing.
- **Public-Sector & Mission Programs:** Pair open government datasets (Census, economic, skilling metrics) with structured AI reporting and human-in-the-loop community outreach.

---

## Quickstart

### 1. Clone and set up a virtual environment

```bash
git clone https://github.com/akankshajadhav786/Agentic-AI-project-.git
cd Agentic-AI-project-
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your Google Gemini API key (only needed for Agents 1–3):

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_key>
```

> **No API key yet?** Agents 4 and 5 are fully deterministic and work immediately against the included synthetic demo database (`iac_gpi_project.db`).

### 3. Run the pipeline

**Option A — Single state (recommended for a quick, low-quota demo):**
```bash
python -m app.run_state_agents Bihar
```
*(Or omit the state argument to choose interactively, or pass `all` for all 15 states.)*

**Option B — Full sequential pipeline (all 15 states + enrollment simulation + analytics):**
```bash
python -m app.run_all_agents
```

**Option C — Run individual agents / checks:**
```bash
python -m app.test_database          # Verify SQLite state query (no API key)
python -m app.test_agent1            # Agent 1 for Bihar only
python -m app.test_all_states        # Agent 1 for all 15 states
python -m app.test_campaign_agent    # Agent 2 (requires Agent 1 output)
python -m app.test_content_agent     # Agent 3 (requires Agents 1 & 2 outputs)
python -m app.test_enrollment_agent  # Agent 4 end-to-end simulation (no API key)
python -m app.test_analytics_agent   # Agent 5 analytics report (no API key)
```

---

## Sample Outputs

Verified sample artifacts from a live pipeline run for **Bihar** (Cluster 3 — *High Priority Rural Youth*) are committed under [`outputs/`](outputs/) so reviewers can inspect real outputs without running an API key:

- [`outputs/state_intelligence.json`](outputs/state_intelligence.json) — Structured profile, summary, strengths, challenges, strategy, and recommendation.
- [`outputs/campaign_strategy.json`](outputs/campaign_strategy.json) — Phased 14-week campaign plan (*"Bihar Hunar-Se-Udyog"*), channels, KPIs, and expected outcomes.
- [`outputs/content_pack.json`](outputs/content_pack.json) — Ready-to-send copy for WhatsApp, SMS, email, posters, social media, and village announcements.
- [`outputs/analytics_report.json`](outputs/analytics_report.json) — Deterministic funnel counts, conversion rates, dropout risk, FAQ match rate, and strategy flags.

<details>
<summary><b>Snippet from <code>outputs/analytics_report.json</code></b></summary>

```json
{
    "generated_by": "AnalyticsAgent",
    "generation_method": "rule-based (deterministic, no LLM calls)",
    "total_users": 1,
    "overall_funnel": {
        "REGISTERED": 0,
        "DOCUMENTS_UPLOADED": 0,
        "ORIENTATION_SCHEDULED": 0,
        "ORIENTATION_COMPLETED": 0,
        "ENROLLED": 1
    },
    "conversion_rates_by_state": {
        "Bihar": { "total_registered": 1, "enrolled": 1, "conversion_rate_pct": 100.0 }
    },
    "faq_analytics": {
        "total_faq_questions": 1, "matched": 1, "unmatched": 0, "match_rate_pct": 100.0
    },
    "strategy_flags": []
}
```
</details>

---

## Project Structure

```text
.
├── agents/
│   ├── state_agent.py          # Agent 1: SQLite profile -> Gemini state intelligence
│   ├── campaign_agent.py       # Agent 2: Cluster-batched campaign strategy + retries
│   ├── content_agent.py        # Agent 3: Grounded multi-channel content generation
│   ├── enrollment_agent.py     # Agent 4: Deterministic stateful enrollment funnel
│   └── analytics_agent.py      # Agent 5: Deterministic funnel, dropout & flag analytics
├── app/
│   ├── run_state_agents.py     # CLI runner for a single state or all states
│   ├── run_all_agents.py       # Sequential end-to-end runner (Agents 1–5)
│   └── test_*.py               # Individual agent & DB runner/simulation scripts
├── config/
│   ├── settings.py             # Loads GOOGLE_API_KEY from .env
│   ├── cluster_config.py       # Cluster -> persona, priority, channel business rules
│   ├── enrollment_config.py    # Funnel stages, required docs, reminder rules, FAQs
│   ├── enrollment_schema.sql   # DDL for Agent 4's 4 SQLite tables
│   └── test_gemini.py          # Standalone Gemini connectivity check
├── data/
│   ├── README.md               # Data dictionary & provenance
│   ├── raw dataset/            # Source Census, GSDP & Unemployment files
│   ├── Cleaned datasets/       # Cleaned individual datasets + Youth & PMKVY
│   └── processed datasets/     # Merged master, ML, scaled & clustered CSVs
├── database/
│   ├── schema.sql              # DDL for the 5-table regional intelligence schema
│   └── iac_database.db         # Pre-built SQLite DB (15 Indian states)
├── docs/
│   └── ARCHITECTURE.md         # Deep-dive technical & design documentation
├── graph/
│   └── workflow.py             # Placeholder scaffold for future LangGraph orchestration
├── models/
│   ├── kmeans_model_new.pkl    # Trained K-Means model (K=4)
│   └── scaler_new.pkl          # Fitted StandardScaler
├── Notebooks/
│   ├── IAC_Master_ML_Dataset.ipynb       # Data audit, join, feature selection & scaling
│   └── KMeans_final_model_agentic_AI.ipynb # Elbow/Silhouette eval & model export
├── outputs/                    # Sample JSON artifacts (Bihar run)
├── prompts/                    # Decoupled prompt templates (Agents 1–4)
├── utils/
│   └── database.py             # SQLite DatabaseManager wrapper
├── iac_gpi_project.db          # Enrollment SQLite DB (synthetic demo rows only)
├── requirements.txt            # Pinned runtime + notebook dependencies
├── .env.example                # Environment variable template
├── CONTRIBUTING.md             # Contributor & development guidelines
└── README.md
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, database ER diagram, retry/fallback flow, and enrollment state machine.
- [data/README.md](data/README.md) — Dataset provenance, schema dictionary, and transformation pipeline.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Local setup notes and coding conventions.

---

## Known Gaps & Roadmap

Being transparent about current boundaries is part of good engineering:

- **Orchestration:** `graph/workflow.py` is currently an empty placeholder; agents are orchestrated via `app/run_all_agents.py` and `app/run_state_agents.py`. Planned upgrade: LangGraph state-graph orchestration with automated feedback routing from Agent 5 back to Agent 2.
- **Regional-Language Content:** Agent 3 currently generates English copy only (a `language` field is already reserved in the JSON schema for Hindi/regional localization).
- **Live Messaging Integration:** Agent 4 returns simulated reminder payloads rather than dispatching via WhatsApp Business or SMS gateways.
- **Web API Layer:** `EnrollmentAgent` is already API-ready (plain dict inputs/outputs) and ready to be wrapped with FastAPI + authentication.
- **Database Unification & Config Hygiene:**
  - `database/iac_database.db` holds state intelligence (Agents 1–3), while `iac_gpi_project.db` holds enrollment records (Agents 4–5); consolidating into one configurable DB path is a natural cleanup.
  - Agents 1–3 instantiate `gemini-3-flash-preview`, while saved output metadata and `config/test_gemini.py` still reference `gemini-2.5-flash` (moving model name to `config/settings.py` will eliminate drift).
  - `config/test_gemini.py` uses `from settings import GOOGLE_API_KEY`, so it must be run from inside `config/` (changing to `from config.settings import ...` will support `python -m`).
- **Metric Interpretation Note:** In the raw CSV and `outputs/state_intelligence.json`, `pmkvy_rate_per_lakh_youth` represents trained youth per lakh youth population (e.g., `93.55` for Bihar) and `urban_pct` is stored as a decimal ratio (`0.1129` = 11.29%); tightening the prompt description in Agent 1 will ensure the LLM never reads `93.55` as a percentage.
- **Automated Tests:** Current scripts in `app/test_*.py` are simulation/runner scripts; adding `pytest` unit tests with mocked LLM calls is next on the engineering roadmap.

---

## Author

**Akanksha Ramdas Jadhav**
- GitHub: [@akankshajadhav786](https://github.com/akankshajadhav786)
- Repository: [Agentic-AI-project-](https://github.com/akankshajadhav786/Agentic-AI-project-)

*Built as an Agentic AI project for Industry Academy Community (IAC) / Cloud Counselage Foundation.*
