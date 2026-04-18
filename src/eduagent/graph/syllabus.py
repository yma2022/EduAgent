"""Syllabus Generator — produces a structured Syllabus from discussion output."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from eduagent.agents.llm import get_llm
from eduagent.graph.discussion import _format_profile
from eduagent.models.schemas import Syllabus, SyllabusSection, UserProfile
from eduagent.prompts.syllabus import SYLLABUS_SYSTEM_PROMPT


# ── LLM output schema (subset without auto-generated fields) ──────────────


class SyllabusSectionOutput(BaseModel):
    """Schema for a single section in the LLM structured output."""
    topic: str
    subtopics: list[str] = Field(default_factory=list)
    estimated_depth: str = "medium"
    learning_objectives: list[str] = Field(default_factory=list)


class SyllabusOutput(BaseModel):
    """Schema the LLM fills in. Converted to full Syllabus after validation."""
    title: str
    sections: list[SyllabusSectionOutput]


# ── Generator ──────────────────────────────────────────────────────────────


def _build_transcript(messages: list[BaseMessage]) -> str:
    """Flatten discussion messages into a readable transcript."""
    lines: list[str] = []
    for msg in messages:
        speaker = getattr(msg, "name", None) or msg.type
        lines.append(f"[{speaker}]: {msg.content}")
    return "\n\n".join(lines)


def generate_syllabus(
    user_profile: UserProfile,
    discussion_messages: list[BaseMessage],
    *,
    max_retries: int = 2,
) -> Syllabus:
    """Generate a validated Syllabus from the discussion transcript.

    Uses structured output (JSON mode + Pydantic parsing) to get a
    well-typed response from the LLM. Retries with higher temperature
    on validation failure.
    """
    profile_vars = _format_profile(user_profile.model_dump(mode="json"))
    system_prompt = SYLLABUS_SYSTEM_PROMPT.format(**profile_vars)
    transcript = _build_transcript(discussion_messages)

    user_msg = HumanMessage(
        content=(
            "Here is the planning discussion transcript:\n\n"
            f"{transcript}\n\n"
            "Based on this discussion, generate the syllabus."
        )
    )

    temperature = 0.4
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            llm = get_llm(streaming=False, temperature=temperature)
            structured_llm = llm.with_structured_output(SyllabusOutput)
            result: SyllabusOutput = structured_llm.invoke(
                [SystemMessage(content=system_prompt), user_msg]
            )

            # Convert to full Syllabus model with auto-generated fields
            sections = [
                SyllabusSection(
                    topic=s.topic,
                    subtopics=s.subtopics,
                    estimated_depth=s.estimated_depth,
                    learning_objectives=s.learning_objectives,
                )
                for s in result.sections
            ]

            return Syllabus(
                user_profile_id=user_profile.id,
                title=result.title,
                sections=sections,
            )

        except Exception as exc:
            last_error = exc
            # Increase temperature slightly for retry
            temperature = min(temperature + 0.2, 1.0)

    raise RuntimeError(
        f"Syllabus generation failed after {max_retries + 1} attempts: {last_error}"
    )
