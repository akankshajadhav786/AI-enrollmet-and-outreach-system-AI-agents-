# IAC Agentic AI — Regional Youth Outreach & Enrollment System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Google%20Gemini%20(LangChain)-4285F4?logo=google&logoColor=white)
![ML](https://img.shields.io/badge/ML-K--Means%20%7C%20scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Database](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-Hybrid%205--Agent%20Pipeline-2E7D32)

An end-to-end **hybrid multi-agent AI system** that transforms state-level socioeconomic data across India into tailored youth outreach strategies, ready-to-send campaign assets, automated enrollment tracking, and zero-cost real-time funnel analytics.

> **Why it stands out:** Rather than using an LLM blindly for every step, this system pairs **unsupervised ML (K-Means)** for data-driven segmentation, **Google Gemini** selectively where synthesis and creativity add value (Agents 1–3), and **deterministic Python + SQLite** where reliability, speed, and zero API cost matter (Agents 4–5).

---

## 🎥 Project Demo Video

> **[▶️ Watch the Full Demo Walkthrough](https://YOUR-VIDEO-LINK-HERE)** *(Replace with your YouTube / Loom / Google Drive link)*
>
> *Recommended 2–3 minute walkthrough: problem overview → architecture → live pipeline run for a state → generated campaign & content pack → enrollment funnel & analytics output.*

---

## Table of Contents

- [Problem Solved](#problem-solved)
- [Approach & System Architecture](#approach--system-architecture)
- [Key Engineering Highlights](#key-engineering-highlights)
- [The 5-Agent Pipeline](#the-5-agent-pipeline)
- [State Segmentation (ML Layer)](#state-segmentation-ml-layer)
- [Professional Use Cases](#professional-use-cases)
- [Sample Output](#sample-output)
- [Quickstart](#quickstart)
- [Project Structure](#project-structure)
- [Future Enhancements](#future-enhancements)
- [Documentation](#documentation)
- [Author](#author)

---

## Problem Solved

Large-scale youth skilling and career-readiness programs in India face four core operational challenges:

1. **One-size-fits-all outreach fails:** States vary dramatically in literacy (61.8% vs. 94.0%), urbanization (11.3% vs. 50.8%), unemployment (0.9% vs. 7.2%), and vocational training reach. Generic digital campaigns waste budget and under-serve rural youth.
2. **Manual strategy-to-content bottlenecks:** Converting raw Census, GSDP, unemployment, and PMKVY datasets into state-specific strategies and multi-channel copy (WhatsApp, SMS, email, posters, community announcements) across 15 states is slow and inconsistent.
3. **Enrollment drop-off without stateful tracking:** Prospective learners stall between registration, document upload, and orientation. Without stage-aware nudges, acquisition effort leaks before enrollment completes.
4. **Unnecessary LLM cost & fragility:** Naive AI pipelines invoke an LLM per state and per rule-based task—wasting quota, adding latency, and failing on malformed responses.

**This system solves all four** with a modular, config-driven pipeline spanning data science, generative AI orchestration, stateful backend design, and real-time analytics.

---

## Approach & System Architecture

```mermaid
flowchart TD
    A["Public Datasets (15 Indian States)<br/>Census · GSDP · Unemployment · Youth 15–29 · PMKVY"] --> B["Feature Engineering & StandardScaler<br/>(Notebooks/IAC_Master_ML_Dataset.ipynb)"]
    B --> C["K-Means Segmentation (K = 4)<br/>(Notebooks/KMeans_final_model_agentic_AI.ipynb)"]
    C --> D[("database/iac_database.db<br/>5 normalized tables")]
    C --> M["models/<br/>kmeans_model_new.pkl · scaler_new.pkl"]

    subgraph LLM ["LLM Layer — Google Gemini via LangChain (Selective & Batched)"]
        direction TB
        A1["Agent 1: State Intelligence<br/>Structured state diagnostics"]
        A2["Agent 2: Campaign Strategy<br/>Cluster-batched planning (≤ 4 states/call)"]
        A3["Agent 3: Content Generation<br/>Multi-channel ready-to-send assets"]
        A1 -->|"state_intelligence.json"| A2
        A1 -.->|"persona & demographics"| A3
        A2 -->|"campaign_strategy.json"| A3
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

    A3 -->|"content_pack.json"| OUT["Campaign Assets Ready for Dispatch"]
    A1 -.->|"cluster/persona context"| A5
    A2 -.->|"channel/priority context"| A5
    A5 -->|"strategy_flags (analytics_report.json)"| FB["Closed-Loop Feedback → Optimize Outreach"]
```

---

## Key Engineering Highlights

| Capability | Design Choice & Business Impact |
|---|---|
| **Hybrid LLM + Deterministic Design** | LLMs run strictly where reasoning and copywriting add value (Agents 1–3). Funnel state, FAQs, reminders, and analytics (Agents 4–5) are pure Python + SQLite — **zero marginal API cost, instant execution, and 100% reproducible results**. |
| **Business-Aligned ML Segmentation** | Evaluated `K = 2..6` using Elbow & Silhouette analysis and deliberately selected **`K = 4`** to yield actionable, balanced outreach cohorts (`1, 7, 3, 4` states) rather than an unusable `14 vs. 1` binary split. |
| **Cost-Optimized, Resilient LLM Calls** | Agents 2 & 3 batch states by cluster (`MAX_STATES_PER_CALL = 4`) to reduce API usage while avoiding JSON truncation. Responses pass schema & key validation, retry with rate-limit backoff (`RESOURCE_EXHAUSTED`), and fall back to single-state prompts on failure. |
| **Grounded Multi-Stage Generation** | Agent 2 injects Agent 1's actual state metrics and insights; Agent 3 strictly *expresses* Agent 2's approved strategy—minimizing drift and hallucinations across the pipeline. |
| **Smart Stalled-User Reminders** | Tracks `last_activity_at` (any interaction, including FAQs) separately from `last_progress_at` (stage-advancing actions only), ensuring users who ask questions without progressing still receive timely nudges. |
| **Clean Separation of Concerns** | Business rules (`config/`), prompt templates (`prompts/`), SQL schemas (`database/`, `config/`), and agent logic (`agents/`) are decoupled. Every `EnrollmentAgent` method uses plain inputs/dicts, ready to mount behind FastAPI or Flask. |

---

## The 5-Agent Pipeline

| # | Agent | Module | Mode | Output |
|---|---|---|---|---|
| 1 | **State Intelligence** | [`agents/state_agent.py`](agents/state_agent.py) | Gemini LLM | `outputs/state_intelligence.json` |
| 2 | **Campaign Strategy** | [`agents/campaign_agent.py`](agents/campaign_agent.py) | Gemini LLM (batched) | `outputs/campaign_strategy.json` |
| 3 | **Content Generation** | [`agents/content_agent.py`](agents/content_agent.py) | Gemini LLM (batched) | `outputs/content_pack.json` |
| 4 | **Enrollment** | [`agents/enrollment_agent.py`](agents/enrollment_agent.py) | Deterministic (SQLite) | `iac_gpi_project.db` |
| 5 | **Monitoring & Analytics** | [`agents/analytics_agent.py`](agents/analytics_agent.py) | Deterministic (SQL + Python) | `outputs/analytics_report.json` |

**Enrollment Funnel (Agent 4):**
```text
REGISTERED → DOCUMENTS_UPLOADED → ORIENTATION_SCHEDULED → ORIENTATION_COMPLETED → ENROLLED
```

**Automated Strategy Flags (Agent 5):**
- **`HIGH_DROPOUT`** — Active stalled users ≥ **30%** in a state (`5 days` at `REGISTERED` / `DOCUMENTS_UPLOADED`, `3 days` at `ORIENTATION_SCHEDULED`).
- **`LOW_CONVERSION`** — Conversion `< 20%` (for states with ≥ 3 registrations).
- **`FAQ_KNOWLEDGE_GAP`** — FAQ match rate `< 60%`, flagging knowledge-base updates.

---

## State Segmentation (ML Layer)

Trained on **7 standardized socioeconomic features** (`StandardScaler` + `KMeans(n_clusters=4, random_state=42, n_init=20)`):
`literacy_rate_pct`, `urban_pct`, `pop_density_per_sq_km`, `gsdp_growth_current_pct_2022_23`, `unemp_rate_2023_24`, `youth_pct_of_population`, and `pmkvy_rate_per_lakh_youth`.

| Cluster | Outreach Persona | Priority | Recommended Channels | States (n = 15) |
|---:|---|---|---|---|
| **0** | Skilling Active but Employment Gap | Medium | WhatsApp, Email, Skill Workshops | Kerala *(1)* |
| **1** | Emerging Growth States | Medium | WhatsApp, SMS, Community Meetings | Andhra Pradesh, Assam, Gujarat, Madhya Pradesh, Odisha, Rajasthan, Telangana *(7)* |
| **2** | Highly Educated Urban Workforce | Low | WhatsApp, Email, LinkedIn, Career Webinars | Karnataka, Maharashtra, Tamil Nadu *(3)* |
| **3** | High Priority Rural Youth | **High** | SMS, WhatsApp, Community Champions, Posters, Village Awareness Drives | Bihar, Jharkhand, Uttar Pradesh, West Bengal *(4)* |

---

## Professional Use Cases

This architecture transfers directly to any multi-region outreach, growth, or onboarding operation:

- **NGOs & Skilling Foundations:** Target underserved regions with data-backed channel mixes and guide learners end-to-end through enrollment.
- **Corporate CSR & Workforce Programs:** Generate auditable, localized campaign plans and monitor conversion and dropout KPIs across states.
- **EdTech & Regional Growth Teams:** Segment geographies by readiness indicators, produce grounded multi-channel copy at scale, and run automated lead nurturing.
- **Public-Sector Outreach Missions:** Turn open government datasets (Census, economic, skilling indicators) into structured strategy briefs and measurable field operations.

---

## Sample Output

Below is an excerpt generated by the live pipeline for **Bihar** *(Cluster 3 — High Priority Rural Youth)*, showing how raw metrics translate into a tailored strategy and ready-to-send campaign assets:

```json
{
  "Bihar": {
    "campaign_summary": "The 'Bihar Hunar-Se-Udyog' initiative prioritizes high-touch, visual, and community-led engagement tailored to a 61.8% literacy rate and 88.71% rural population.",
    "campaign_priority": "High",
    "campaign_duration": "14 Weeks",
    "communication_channels": ["SMS", "WhatsApp", "Community Champions", "Posters", "Village Awareness Drives"],
    "marketing_message": "Sarkari training se udyog tak ka safar—IAC ke saath judiye aur apne hunar ko naukri mein badaliye."
  }
}
```

Explore the full generated artifacts under [`outputs/`](outputs/):
- [`state_intelligence.json`](outputs/state_intelligence.json) · [`campaign_strategy.json`](outputs/campaign_strategy.json) · [`content_pack.json`](outputs/content_pack.json) · [`analytics_report.json`](outputs/analytics_report.json)

---

## Quickstart

```bash
# 1. Clone and install dependencies
git clone https://github.com/akankshajadhav786/Agentic-AI-project-.git
cd Agentic-AI-project-
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure Gemini API key (required for Agents 1–3)
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_key>

# 3. Run the pipeline for a single state (recommended quick demo)
python -m app.run_state_agents Bihar

# Or run the full 5-agent pipeline across all 15 states
python -m app.run_all_agents
```

**Run individual modules:**
```bash
python -m app.test_database          # Verify SQLite state query
python -m app.test_enrollment_agent  # Run Agent 4 end-to-end simulation
python -m app.test_analytics_agent   # Generate Agent 5 analytics report
```

---

## Project Structure

```text
.
├── agents/          # 5 modular agents (3 LLM-powered, 2 deterministic)
├── app/             # CLI pipeline runners & agent simulation scripts
├── config/          # Business rules, funnel config, SQL schema & env loader
├── data/            # Raw, cleaned & processed datasets (15 Indian states)
├── database/        # SQLite schema & pre-built state intelligence DB
├── docs/            # Deep-dive architecture & ER diagrams
├── models/          # Trained K-Means model & fitted StandardScaler
├── Notebooks/       # Feature engineering, model evaluation & clustering
├── outputs/         # Sample JSON artifacts generated by the pipeline
├── prompts/         # Decoupled prompt templates (Agents 1–4)
├── utils/           # SQLite DatabaseManager wrapper
├── requirements.txt
└── README.md
```

---

## Future Enhancements

- **Multilingual Localization:** Extend Agent 3's output schema (already includes a `language` field) to generate Hindi and regional-language campaign packs.
- **Automated Channel Dispatch:** Connect Agent 4's reminder engine and Agent 3's content pack to WhatsApp Business API and SMS gateways.
- **Web API & Dashboard Layer:** Wrap `EnrollmentAgent` with FastAPI and surface Agent 5's funnel metrics in an interactive operations dashboard.
- **Graph-Based Orchestration:** Upgrade sequential orchestration to LangGraph for automated closed-loop routing from analytics flags back to strategy regeneration.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — ER diagrams, LLM batching/retry flow, enrollment state machine, and threshold configurations.
- [data/README.md](data/README.md) — Dataset provenance, feature dictionary, and transformation pipeline.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Local setup and engineering conventions.

---

## Author

**Akanksha Ramdas Jadhav**
- GitHub: [@akankshajadhav786](https://github.com/akankshajadhav786)
- Repository: [Agentic-AI-project-](https://github.com/akankshajadhav786/Agentic-AI-project-)
