# Contributing

Thanks for your interest in improving the IAC Agentic AI Outreach & Enrollment System.

## Ground Rules

1. **Never commit secrets:** Keep API keys strictly inside `.env` (already gitignored). Use `.env.example` when introducing new environment variables.
2. **Preserve separation of concerns:**
   - Business rules belong in `config/`.
   - Prompt templates belong in `prompts/`.
   - SQL DDL belongs in `database/` or `config/*.sql`.
   - Agent logic belongs in `agents/`.
3. **Respect deterministic boundaries:** Keep Agents 4 and 5 free of LLM calls unless explicitly designing an optional wrapper.
4. **Verify before opening a PR:**
   - `python -m app.test_database`
   - `python -m app.test_enrollment_agent`
   - `python -m app.test_analytics_agent`
   - For LLM agent changes, run a single-state smoke test first (`python -m app.run_state_agents Bihar`) to conserve quota.

## Good First Improvements

- Move the Gemini model identifier into `config/settings.py` so Agents 1–3 and output metadata stay in sync.
- Add `pytest` unit tests covering `EnrollmentAgent`, `AnalyticsAgent`, and JSON parsing/retry paths with mocked LLM responses.
- Implement regional-language generation in `ContentGenerationAgent` using the reserved `language` schema field.
- Wrap `EnrollmentAgent` in a FastAPI service with request validation.
- Wire the multi-agent pipeline and Agent 5 feedback loop into `graph/workflow.py` using LangGraph.
