# EduAgent 🎓

An AI-agent-powered education tool for learning system design. Multiple
LangGraph-orchestrated agents collaborate to analyze your background,
generate a personalized syllabus, and deliver adaptive instruction through
an interactive CLI.

## How It Works

```
┌─────────────┐     ┌──────────────────┐     ┌────────────────┐     ┌────────────────┐
│   Onboard   │ ──▶ │    Discussion    │ ──▶ │   Syllabus     │ ──▶ │   Instructor   │
│  (profile)  │     │ Analyst+Planner  │     │   Generator    │     │  Teach & Quiz  │
└─────────────┘     └──────────────────┘     └────────────────┘     └────────────────┘
```

1. **Onboard** — You provide your experience level, goals, and interests.
2. **Discussion** — An Analyst and a Planner agent debate the best learning path until they reach consensus.
3. **Syllabus** — The discussion is fed to an LLM that produces a structured syllabus (topics, subtopics, objectives).
4. **Instructor** — A teaching agent walks you through each section, asks comprehension questions, evaluates your answers, and advances you when ready.

Progress is persisted to a local SQLite database so you can resume anytime.

## Requirements

- Python 3.11+
- An OpenAI API key

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/EduAgent.git
cd EduAgent

# Create a virtual environment and install
uv venv && uv pip install -e ".[dev]"
# — or with plain pip —
python -m venv .venv
.venv/Scripts/activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -e ".[dev]"
```

### Environment Setup

Copy the example env file and add your OpenAI API key:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...
```

## Quick Start

Run all commands with `python -m eduagent <command>`.

### 1. Create your learner profile

```bash
python -m eduagent onboard
```

You'll be prompted for your name, experience level, goals, and interests.

### 2. Generate a personalized syllabus

```bash
python -m eduagent generate
```

The Discussion agents debate your learning path, then the Syllabus agent
produces a structured curriculum.

### 3. Start an interactive learning session

```bash
python -m eduagent learn
```

The Instructor agent teaches each section, asks questions, and evaluates
your answers. Type your responses when prompted. Your progress is saved
automatically.

### 4. Check your progress

```bash
python -m eduagent progress
```

Displays a table of syllabus sections with completion status.

### 5. Say hello

```bash
python -m eduagent hello
```

Quick smoke-test that the CLI is working.

## Project Structure

```
EduAgent/
├── pyproject.toml
├── .env.example
├── src/
│   └── eduagent/
│       ├── __init__.py
│       ├── __main__.py          # python -m eduagent entry point
│       ├── config.py            # Settings (API key, model, DB path)
│       ├── agents/
│       │   └── llm.py           # LLM factory (get_llm)
│       ├── cli/
│       │   └── app.py           # Typer CLI commands
│       ├── graph/
│       │   ├── discussion.py    # Analyst ↔ Planner multi-agent graph
│       │   ├── syllabus.py      # Structured syllabus generation
│       │   └── instructor.py    # Teach → Question → Evaluate loop
│       ├── models/
│       │   └── schemas.py       # Pydantic models & enums
│       ├── prompts/
│       │   ├── discussion.py    # Discussion prompt templates
│       │   ├── syllabus.py      # Syllabus prompt templates
│       │   └── instructor.py    # Instructor prompt templates
│       └── storage/
│           ├── database.py      # SQLite init & connection
│           ├── user_repo.py     # UserProfile CRUD
│           ├── syllabus_repo.py # Syllabus CRUD
│           └── session_repo.py  # Session, Message & Progress CRUD
└── tests/
    ├── test_models.py           # Schema validation (16 tests)
    ├── test_storage.py          # Repository layer (20 tests)
    ├── test_discussion.py       # Discussion graph (8 tests)
    ├── test_syllabus.py         # Syllabus generation (9 tests)
    ├── test_instructor.py       # Instructor graph (18 tests)
    ├── test_cli.py              # CLI commands (25 tests)
    └── test_integration.py      # Full pipeline (3 tests)
```

## Architecture

```
User ──▶ CLI (Typer/Rich)
              │
              ├──▶ graph/discussion.py   ← Analyst + Planner agents (LangGraph)
              │         │
              │         ▼
              ├──▶ graph/syllabus.py     ← Structured output → Syllabus model
              │         │
              │         ▼
              ├──▶ graph/instructor.py   ← Teach/Question/Evaluate loop (LangGraph)
              │
              └──▶ storage/*_repo.py     ← SQLite persistence
```

- **LangGraph** orchestrates multi-step agent workflows with conditional edges.
- **Pydantic** models define all data schemas and LLM structured output.
- **SQLite** stores profiles, syllabi, sessions, messages, and progress locally.
- **Prompt templates** live in `prompts/` — no inline prompt strings in graph code.

## Running Tests

```bash
python -m pytest -v
```

All 99 tests use mocked LLM responses — no API key needed to run the suite.

## License

MIT