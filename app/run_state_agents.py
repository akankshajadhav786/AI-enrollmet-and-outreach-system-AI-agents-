"""Run the agent pipeline for one state or for every state."""

from __future__ import annotations

import argparse

from agents.analytics_agent import AnalyticsAgent
from agents.campaign_agent import CampaignStrategyAgent
from agents.content_agent import ContentGenerationAgent
from agents.state_agent import StateIntelligenceAgent


def available_states():
    agent = StateIntelligenceAgent()
    try:
        return sorted(row[0] for row in agent.db.get_all_states())
    finally:
        agent.close()


def choose_state(requested_state):
    states = available_states()
    if requested_state:
        selection = requested_state.strip()
    else:
        selection = input("Enter a state name, or 'all': ").strip()

    if selection.lower() == "all":
        return None

    matches = {state.casefold(): state for state in states}
    state_name = matches.get(selection.casefold())
    if state_name is None:
        choices = ", ".join(states)
        raise ValueError(f"Unknown state '{selection}'. Choose one of: {choices}, all")
    return state_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", nargs="?", help="State name or 'all'.")
    args = parser.parse_args()

    state_name = choose_state(args.state)
    label = state_name or "all states"
    print(f"\nRunning agents for: {label}\n")

    state_agent = StateIntelligenceAgent()
    try:
        if state_name:
            state_agent.analyse_states([state_name])
        else:
            state_agent.analyse_all_states()
    finally:
        state_agent.close()

    CampaignStrategyAgent().run(state_name)
    ContentGenerationAgent().run(state_name)
    AnalyticsAgent().run(state_name)

    print(f"\nCompleted state pipeline for: {label}")
    print("Enrollment is ready for this state through EnrollmentAgent.register_user(..., state_name).")


if __name__ == "__main__":
    main()