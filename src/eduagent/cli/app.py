"""EduAgent CLI — main Typer application."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from eduagent.config import get_settings
from eduagent.models.schemas import (
    ChatMessage,
    ExperienceLevel,
    MessageRole,
    Progress,
    SectionStatus,
    Session,
    SessionStatus,
    Syllabus,
    UserProfile,
)
from eduagent.storage.database import get_connection, init_db
from eduagent.storage.session_repo import SessionRepo
from eduagent.storage.syllabus_repo import SyllabusRepo
from eduagent.storage.user_repo import UserRepo

console = Console()

app = typer.Typer(
    name="eduagent",
    help="AI-agent-powered education tool for learning system design.",
    no_args_is_help=True,
)


# ── Helpers ────────────────────────────────────────────────────────────────


def _get_repo() -> UserRepo:
    """Return a UserRepo backed by the configured database."""
    settings = get_settings()
    init_db(settings.db_path)
    conn = get_connection(settings.db_path)
    return UserRepo(conn)


def _get_syllabus_repo() -> SyllabusRepo:
    """Return a SyllabusRepo backed by the configured database."""
    settings = get_settings()
    init_db(settings.db_path)
    conn = get_connection(settings.db_path)
    return SyllabusRepo(conn)


def _get_session_repo() -> SessionRepo:
    """Return a SessionRepo backed by the configured database."""
    settings = get_settings()
    init_db(settings.db_path)
    conn = get_connection(settings.db_path)
    return SessionRepo(conn)


def _require_profile() -> UserProfile:
    """Load the latest profile or abort with a helpful message."""
    repo = _get_repo()
    profile = repo.get_latest()
    if profile is None:
        console.print("[red]No profile found. Run [bold]onboard[/bold] first.[/red]")
        raise typer.Exit(code=1)
    return profile


def _display_profile(profile: UserProfile) -> None:
    """Pretty-print a user profile."""
    interests = ", ".join(profile.interests) if profile.interests else "none"
    text = (
        f"[bold]Name:[/bold] {profile.name}\n"
        f"[bold]Level:[/bold] {profile.experience_level.value}\n"
        f"[bold]Goals:[/bold] {profile.goals}\n"
        f"[bold]Interests:[/bold] {interests}"
    )
    console.print(Panel(text, title="Your Profile", border_style="green"))


def _collect_profile(existing: UserProfile | None = None) -> UserProfile:
    """Interactively collect profile fields from the user."""
    defaults = {
        "name": existing.name if existing else "",
        "level": existing.experience_level.value if existing else "beginner",
        "goals": existing.goals if existing else "",
        "interests": ", ".join(existing.interests) if existing else "",
    }

    name = Prompt.ask(
        "[bold cyan]Your name[/bold cyan]",
        default=defaults["name"] or None,
    )

    level_choices = [e.value for e in ExperienceLevel]
    level = Prompt.ask(
        "[bold cyan]Experience level[/bold cyan]",
        choices=level_choices,
        default=defaults["level"],
    )

    goals = Prompt.ask(
        "[bold cyan]Learning goals[/bold cyan]",
        default=defaults["goals"] or None,
    )

    raw_interests = Prompt.ask(
        "[bold cyan]Areas of interest[/bold cyan] (comma-separated)",
        default=defaults["interests"] or None,
    )
    interests = [i.strip() for i in raw_interests.split(",") if i.strip()]

    if existing:
        return UserProfile(
            id=existing.id,
            name=name,
            experience_level=ExperienceLevel(level),
            goals=goals,
            interests=interests,
            created_at=existing.created_at,
        )

    return UserProfile(
        name=name,
        experience_level=ExperienceLevel(level),
        goals=goals,
        interests=interests,
    )


# ── Commands ───────────────────────────────────────────────────────────────


@app.command()
def hello():
    """Smoke-test — confirms EduAgent is installed."""
    console.print("[green]EduAgent is ready.[/green] Run --help to see available commands.")


@app.command()
def onboard():
    """Collect user background and create a learning profile."""
    repo = _get_repo()
    existing = repo.get_latest()

    if existing:
        console.print("\n[yellow]An existing profile was found:[/yellow]")
        _display_profile(existing)
        update = Confirm.ask("Would you like to update it?", default=True)
        if not update:
            console.print("[dim]Keeping existing profile.[/dim]")
            return

    console.print("\n[bold]Let's set up your learning profile![/bold]\n")
    profile = _collect_profile(existing)
    repo.save(profile)
    console.print()
    _display_profile(profile)
    console.print("[green]Profile saved![/green]")


def _display_syllabus(syllabus: Syllabus) -> None:
    """Pretty-print a syllabus as a Rich table."""
    console.print(Panel(f"[bold]{syllabus.title}[/bold]", border_style="blue"))
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=4)
    table.add_column("Topic")
    table.add_column("Subtopics")
    table.add_column("Depth", width=8)
    for i, section in enumerate(syllabus.sections, 1):
        subtopics = ", ".join(section.subtopics) if section.subtopics else "—"
        table.add_row(str(i), section.topic, subtopics, section.estimated_depth)
    console.print(table)


@app.command()
def generate():
    """Run discussion agents and generate a personalized syllabus."""
    from eduagent.graph.discussion import run_discussion
    from eduagent.graph.syllabus import generate_syllabus

    profile = _require_profile()
    console.print()
    _display_profile(profile)

    # Check for existing syllabus
    syllabus_repo = _get_syllabus_repo()
    existing = syllabus_repo.get_by_user(profile.id)
    if existing:
        console.print("\n[yellow]You already have a syllabus:[/yellow]")
        _display_syllabus(existing)
        regenerate = Confirm.ask("Regenerate syllabus?", default=False)
        if not regenerate:
            console.print("[dim]Keeping existing syllabus.[/dim]")
            return

    # Run discussion agents
    console.print("\n[bold]Running discussion agents...[/bold]")
    with console.status("[cyan]Agents are discussing your learning path..."):
        messages = run_discussion(profile)
    console.print(f"[green]Discussion complete — {len(messages)} messages exchanged.[/green]")

    # Generate syllabus
    console.print("\n[bold]Generating syllabus...[/bold]")
    with console.status("[cyan]Building your personalized syllabus..."):
        syllabus = generate_syllabus(profile, messages)

    # Persist
    syllabus_repo.save(syllabus)

    # Display
    console.print()
    _display_syllabus(syllabus)
    console.print("[green]Syllabus saved![/green]")


@app.command()
def learn():
    """Start or resume an interactive teaching session."""
    from langchain_core.messages import AIMessage, HumanMessage

    from eduagent.graph.instructor import (
        PASS_MARKER,
        InstructorState,
        make_initial_state,
        run_instructor_turn,
    )

    profile = _require_profile()
    syllabus_repo = _get_syllabus_repo()
    syllabus = syllabus_repo.get_by_user(profile.id)
    if syllabus is None:
        console.print("[red]No syllabus found. Run [bold]generate[/bold] first.[/red]")
        raise typer.Exit(code=1)

    session_repo = _get_session_repo()
    total_sections = len(syllabus.sections)

    # Resume or create session
    session = session_repo.get_active_session(profile.id)
    if session is None:
        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
        )
        session_repo.save_session(session)
        console.print("\n[bold green]Starting a new learning session![/bold green]")
    else:
        console.print("\n[bold green]Resuming your learning session.[/bold green]")

    # Build instructor state
    state: InstructorState = make_initial_state(
        syllabus, experience_level=profile.experience_level.value
    )
    state["current_section_index"] = session.current_section_index

    # Check if already completed
    if session.current_section_index >= total_sections:
        console.print("[green]You have completed all sections! 🎉[/green]")
        return

    console.print(
        f"[dim]Section {session.current_section_index + 1}/{total_sections}[/dim]\n"
    )

    # Main teach-ask-evaluate loop
    try:
        while state["current_section_index"] < total_sections:
            section_idx = state["current_section_index"]
            section = syllabus.sections[section_idx]
            console.print(
                Panel(
                    f"[bold]{section.topic}[/bold]",
                    title=f"Section {section_idx + 1}/{total_sections}",
                    border_style="blue",
                )
            )

            # Mark section in-progress
            _save_section_progress(
                session_repo, session.id, section_idx, SectionStatus.IN_PROGRESS
            )

            # ── Teach + Question ───────────────────────────────────────
            state["mode"] = "teach"
            with console.status("[cyan]Instructor is preparing the lesson..."):
                state = run_instructor_turn(state)

            # Display teaching content and question
            ai_msgs = [
                m for m in state["messages"]
                if isinstance(m, AIMessage) and m.name == "instructor"
            ]
            # The last two AI messages are the lesson and the question
            if len(ai_msgs) >= 2:
                console.print(
                    Panel(ai_msgs[-2].content, title="Lesson", border_style="green")
                )
                console.print(
                    Panel(ai_msgs[-1].content, title="Question", border_style="yellow")
                )
            elif ai_msgs:
                console.print(Panel(ai_msgs[-1].content, border_style="green"))

            # ── Get user answer ────────────────────────────────────────
            answer = Prompt.ask("\n[bold cyan]Your answer[/bold cyan]")
            if answer.lower() in ("quit", "exit", "q"):
                _save_session_state(session_repo, session, state)
                console.print("[yellow]Session saved. Run [bold]learn[/bold] to resume.[/yellow]")
                return

            # Save user message
            session_repo.save_message(
                ChatMessage(
                    session_id=session.id,
                    role=MessageRole.USER,
                    content=answer,
                )
            )

            # ── Evaluate ───────────────────────────────────────────────
            state["messages"].append(HumanMessage(content=answer))
            state["mode"] = "evaluate"
            with console.status("[cyan]Evaluating your answer..."):
                state = run_instructor_turn(state)

            # Display evaluation
            eval_msgs = [
                m for m in state["messages"]
                if isinstance(m, AIMessage) and m.name == "instructor"
            ]
            if eval_msgs:
                eval_content = eval_msgs[-1].content
                # Strip markers from display
                display_content = eval_content.replace(PASS_MARKER, "").replace("[FAIL]", "").strip()
                passed = PASS_MARKER in eval_content
                style = "green" if passed else "red"
                label = "✓ Correct" if passed else "✗ Needs Review"
                console.print(Panel(display_content, title=label, border_style=style))

                # Save evaluation message
                session_repo.save_message(
                    ChatMessage(
                        session_id=session.id,
                        role=MessageRole.INSTRUCTOR,
                        content=eval_content,
                    )
                )

                if passed:
                    _save_section_progress(
                        session_repo, session.id, section_idx, SectionStatus.COMPLETED
                    )
                    console.print(f"[green]Section {section_idx + 1} complete![/green]\n")
                else:
                    console.print("[yellow]Let's review this topic again.[/yellow]\n")

            # Update session state
            _save_session_state(session_repo, session, state)

    except KeyboardInterrupt:
        _save_session_state(session_repo, session, state)
        console.print("\n[yellow]Session saved. Run [bold]learn[/bold] to resume.[/yellow]")
        return

    # All sections done
    session.status = SessionStatus.COMPLETED
    session_repo.save_session(session)
    console.print("[bold green]Congratulations! You completed the entire syllabus! 🎉[/bold green]")


def _save_section_progress(
    session_repo: SessionRepo,
    session_id: str,
    section_index: int,
    status: SectionStatus,
) -> None:
    """Save or update progress for a section."""
    existing = session_repo.get_section_progress(session_id, section_index)
    if existing:
        existing.status = status
        session_repo.save_progress(existing)
    else:
        session_repo.save_progress(
            Progress(session_id=session_id, section_index=section_index, status=status)
        )


def _save_session_state(
    session_repo: SessionRepo, session: Session, state: InstructorState
) -> None:
    """Persist current section index back to the session row."""
    session.current_section_index = state["current_section_index"]
    session_repo.save_session(session)


@app.command()
def progress():
    """Display a progress table for the current syllabus."""
    profile = _require_profile()
    syllabus_repo = _get_syllabus_repo()
    syllabus = syllabus_repo.get_by_user(profile.id)
    if syllabus is None:
        console.print("[red]No syllabus found. Run [bold]generate[/bold] first.[/red]")
        raise typer.Exit(code=1)

    session_repo = _get_session_repo()
    session = session_repo.get_active_session(profile.id)

    # Build a lookup of section_index → Progress
    progress_map: dict[int, Progress] = {}
    if session is not None:
        for p in session_repo.get_progress(session.id):
            progress_map[p.section_index] = p

    total = len(syllabus.sections)
    completed = sum(
        1 for p in progress_map.values() if p.status == SectionStatus.COMPLETED
    )
    pct = (completed / total * 100) if total else 0

    # Status icons
    _STATUS_ICON = {
        SectionStatus.COMPLETED: "[green]✅ Done[/green]",
        SectionStatus.IN_PROGRESS: "[yellow]🔄 In Progress[/yellow]",
        SectionStatus.NOT_STARTED: "[dim]⬜ Not Started[/dim]",
    }

    table = Table(
        title="Learning Progress",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("#", style="dim", width=4)
    table.add_column("Topic")
    table.add_column("Status", width=16)
    table.add_column("Score", width=8, justify="right")

    for i, section in enumerate(syllabus.sections):
        p = progress_map.get(i)
        status = p.status if p else SectionStatus.NOT_STARTED
        icon = _STATUS_ICON.get(status, "⬜")
        score = f"{p.score:.0f}%" if p and p.score is not None else "—"
        table.add_row(str(i + 1), section.topic, icon, score)

    console.print()
    console.print(table)
    console.print(
        f"\n[bold]Overall:[/bold] {completed}/{total} sections completed "
        f"([{'green' if pct == 100 else 'cyan'}]{pct:.0f}%[/{'green' if pct == 100 else 'cyan'}])"
    )


if __name__ == "__main__":
    app()
