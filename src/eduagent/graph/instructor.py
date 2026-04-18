"""Instructor Agent — LangGraph graph that teaches syllabus sections one at a time."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from eduagent.agents.llm import get_llm
from eduagent.models.schemas import Syllabus
from eduagent.prompts.instructor import (
    EVALUATE_SYSTEM_PROMPT,
    QUESTION_SYSTEM_PROMPT,
    TEACH_SYSTEM_PROMPT,
)

PASS_MARKER = "[PASS]"
FAIL_MARKER = "[FAIL]"


# ── State ──────────────────────────────────────────────────────────────────


class InstructorState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    syllabus: dict
    current_section_index: int
    mode: str  # "teach" | "wait_for_input" | "evaluate" | "completed"
    passed: bool
    experience_level: str


# ── Helpers ────────────────────────────────────────────────────────────────


def _get_current_section(state: InstructorState) -> dict:
    """Return the current section dict from the syllabus."""
    sections = state["syllabus"].get("sections", [])
    idx = state["current_section_index"]
    if 0 <= idx < len(sections):
        return sections[idx]
    return {}


def _template_vars(state: InstructorState) -> dict[str, str]:
    """Build template variables for prompt formatting."""
    section = _get_current_section(state)
    return {
        "section_topic": section.get("topic", "Unknown"),
        "subtopics": ", ".join(section.get("subtopics", [])),
        "learning_objectives": ", ".join(section.get("learning_objectives", [])),
        "experience_level": state.get("experience_level", "intermediate"),
    }


# ── Nodes ──────────────────────────────────────────────────────────────────


def teach_node(state: InstructorState) -> dict:
    """Teach the current section topic."""
    llm = get_llm(streaming=False)
    tvars = _template_vars(state)
    system = SystemMessage(content=TEACH_SYSTEM_PROMPT.format(**tvars))
    response = llm.invoke([system, *state["messages"]])
    return {"messages": [AIMessage(content=response.content, name="instructor")]}


def question_node(state: InstructorState) -> dict:
    """Ask a comprehension question about the taught topic."""
    llm = get_llm(streaming=False)
    tvars = _template_vars(state)
    system = SystemMessage(content=QUESTION_SYSTEM_PROMPT.format(**tvars))
    response = llm.invoke([system, *state["messages"]])
    return {
        "messages": [AIMessage(content=response.content, name="instructor")],
        "mode": "wait_for_input",
    }


def evaluate_node(state: InstructorState) -> dict:
    """Evaluate the student's answer."""
    llm = get_llm(streaming=False)
    tvars = _template_vars(state)
    system = SystemMessage(content=EVALUATE_SYSTEM_PROMPT.format(**tvars))
    response = llm.invoke([system, *state["messages"]])
    passed = PASS_MARKER in response.content
    return {
        "messages": [AIMessage(content=response.content, name="instructor")],
        "passed": passed,
    }


def advance_node(state: InstructorState) -> dict:
    """Advance to next section or stay for re-teaching."""
    sections = state["syllabus"].get("sections", [])
    if state["passed"]:
        next_idx = state["current_section_index"] + 1
        if next_idx >= len(sections):
            return {"current_section_index": next_idx, "mode": "completed"}
        return {"current_section_index": next_idx, "mode": "teach"}
    # Failed — stay on same section for re-teaching
    return {"mode": "teach"}


# ── Routing ────────────────────────────────────────────────────────────────


def _router_node(state: InstructorState) -> dict:
    """No-op node used as conditional entry point."""
    return {}


def _route(state: InstructorState) -> str:
    """Route to the correct subgraph based on mode."""
    mode = state.get("mode", "teach")
    if mode == "evaluate":
        return "evaluate"
    return "teach"


# ── Graph Builder ──────────────────────────────────────────────────────────


def build_instructor_graph():
    """Build and return the compiled instructor graph.

    Two execution paths:
      teach mode:    router → teach → question → END  (mode becomes wait_for_input)
      evaluate mode: router → evaluate → advance → END (mode becomes teach or completed)
    """
    graph = StateGraph(InstructorState)

    graph.add_node("router", _router_node)
    graph.add_node("teach", teach_node)
    graph.add_node("question", question_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("advance", advance_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", _route, {
        "teach": "teach",
        "evaluate": "evaluate",
    })

    graph.add_edge("teach", "question")
    graph.add_edge("question", END)

    graph.add_edge("evaluate", "advance")
    graph.add_edge("advance", END)

    return graph.compile()


# ── Public API ─────────────────────────────────────────────────────────────


def make_initial_state(
    syllabus: Syllabus,
    experience_level: str = "intermediate",
) -> InstructorState:
    """Create the initial instructor state from a syllabus."""
    return InstructorState(
        messages=[],
        syllabus=syllabus.model_dump(mode="json"),
        current_section_index=0,
        mode="teach",
        passed=False,
        experience_level=experience_level,
    )


def run_instructor_turn(state: InstructorState) -> InstructorState:
    """Run one turn of the instructor graph.

    For teach mode: teaches the section and asks a question, then returns
    with mode="wait_for_input".

    For evaluate mode: evaluates the user's answer and advances or
    re-teaches, returning with mode="teach" or mode="completed".
    """
    graph = build_instructor_graph()
    return graph.invoke(state)
