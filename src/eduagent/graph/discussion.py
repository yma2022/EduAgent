"""Discussion Agent pair — LangGraph graph that runs Analyst ↔ Planner rounds."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from eduagent.agents.llm import get_llm
from eduagent.config import Settings
from eduagent.models.schemas import UserProfile
from eduagent.prompts.discussion import ANALYST_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT

MAX_ROUNDS = 6
CONSENSUS_MARKER = "[CONSENSUS]"


# ── State ──────────────────────────────────────────────────────────────────


class DiscussionState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_profile: dict
    round: int
    max_rounds: int
    consensus: bool


# ── Helpers ────────────────────────────────────────────────────────────────


def _format_profile(profile: dict) -> dict[str, str]:
    """Return template variables from a user profile dict."""
    interests = profile.get("interests", [])
    return {
        "name": profile.get("name", "Learner"),
        "experience_level": profile.get("experience_level", "unknown"),
        "goals": profile.get("goals", ""),
        "interests": ", ".join(interests) if interests else "none specified",
    }


# ── Nodes ──────────────────────────────────────────────────────────────────


def analyst_node(state: DiscussionState, settings: Settings | None = None) -> dict:
    """Analyst evaluates the learner and responds to the Planner."""
    llm = get_llm(streaming=False, settings=settings)
    profile_vars = _format_profile(state["user_profile"])
    system = SystemMessage(content=ANALYST_SYSTEM_PROMPT.format(**profile_vars))

    # Build the conversation from the analyst's perspective
    response = llm.invoke([system, *state["messages"]])
    # Tag message so we can distinguish speakers
    analyst_msg = AIMessage(content=response.content, name="analyst")
    return {"messages": [analyst_msg]}


def planner_node(state: DiscussionState, settings: Settings | None = None) -> dict:
    """Planner proposes/refines the learning path."""
    llm = get_llm(streaming=False, settings=settings)
    profile_vars = _format_profile(state["user_profile"])
    system = SystemMessage(content=PLANNER_SYSTEM_PROMPT.format(**profile_vars))

    response = llm.invoke([system, *state["messages"]])
    planner_msg = AIMessage(content=response.content, name="planner")

    consensus = CONSENSUS_MARKER in response.content
    new_round = state["round"] + 1
    return {"messages": [planner_msg], "round": new_round, "consensus": consensus}


def should_continue(state: DiscussionState) -> str:
    """Decide whether to continue the discussion or stop."""
    if state["consensus"]:
        return "end"
    if state["round"] >= state["max_rounds"]:
        return "end"
    return "continue"


# ── Graph Builder ──────────────────────────────────────────────────────────


def build_discussion_graph() -> StateGraph:
    """Build and return the compiled discussion graph."""
    graph = StateGraph(DiscussionState)

    graph.add_node("analyst", analyst_node)
    graph.add_node("planner", planner_node)

    graph.set_entry_point("analyst")
    graph.add_edge("analyst", "planner")
    graph.add_conditional_edges(
        "planner",
        should_continue,
        {"continue": "analyst", "end": END},
    )

    return graph.compile()


def run_discussion(
    user_profile: UserProfile,
    *,
    max_rounds: int = MAX_ROUNDS,
    settings: Settings | None = None,
) -> list[BaseMessage]:
    """Run the full discussion and return the message history.

    This is the main entry point for callers.
    """
    graph = build_discussion_graph()

    # Seed the conversation with the learner context as a HumanMessage
    seed = HumanMessage(
        content=(
            f"We need to plan a system design learning path for {user_profile.name}. "
            f"They are at the {user_profile.experience_level.value} level. "
            f"Their goals: {user_profile.goals}. "
            f"Interests: {', '.join(user_profile.interests) if user_profile.interests else 'none specified'}."
        ),
        name="system",
    )

    initial_state: DiscussionState = {
        "messages": [seed],
        "user_profile": user_profile.model_dump(mode="json"),
        "round": 0,
        "max_rounds": max_rounds,
        "consensus": False,
    }

    # Inject settings into nodes via config
    # LangGraph passes config to nodes if they accept **kwargs or we use closures.
    # For simplicity, we rely on the default get_llm() (reads .env).
    # Tests mock at the LLM level.
    final_state = graph.invoke(initial_state)
    return final_state["messages"]
