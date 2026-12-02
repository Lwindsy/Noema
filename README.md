# Noema

Noema is a general-purpose **agent runtime** implemented in Python. It provides a local, extensible foundation for coordinating model inference, tool calls, permissions, long-term memory, skills, skill evolution, external MCP tools, subagents, and session recovery.

The project focuses on the **agent harness**. The model handles reasoning and proposes tool calls, while the runtime checks permissions, executes tools, feeds results back to the model, compacts context, and retains reusable experience. Noema is designed for studying how agents work and for building personal assistants, project analysis tools, and domain-specific agents.

> The CI repair agent built on this runtime lives in its own repository: [Lwindsy/Noema-CI](https://github.com/Lwindsy/Noema-CI).

## Highlights

- **General-purpose agent runtime**: coordinates models, tools, permissions, context, memory, skills, and external extensions.
- **Complete agent loop**: connects model requests, tool-call parsing, permission checks, tool execution, result feedback, continued reasoning, and session persistence.
- **OpenAI and Anthropic protocols**: supports both OpenAI-compatible and Anthropic-compatible APIs.
- **Tools and permission controls**: provides file reading and writing, precise edits, search, shell commands, skills, subagents, and MCP tools. Plan mode restricts file changes and shell execution while allowing the designated plan file to be written.
- **Skills**: stores reusable methods in project-level and user-level `SKILL.md` files, with retrieval, invocation, inline or forked execution, and versioned evolution.
- **Long-term memory**: isolates memory by a hash of the project path and retains user preferences, project context, past decisions, and references.
- **Skill evolution**: extracts reusable rules from user feedback and adds them to new or existing `SKILL.md` files.
- **External MCP tools**: uses a custom stdio JSON-RPC client to expose MCP server tools as `mcp__server__tool`.
- **Subagents**: supports `explore`, `plan`, `general`, and custom agent types.
- **Session recovery and context compaction**: automatically saves sessions, supports `--resume` and `/compact`, and truncates or persists large tool results.

## Architecture

![Noema architecture overview](wiki/assets/architecture/01-overall-architecture.svg)

The main execution flow:

```text
User input
  -> agents/main.py
  -> Agent.chat()
  -> Build prompt / retrieve skills / prefetch memory / initialize MCP
  -> Call an OpenAI-compatible or Anthropic-compatible model
  -> Receive text or tool calls
  -> Check permissions in the runtime
  -> Execute tools / skills / MCP calls / subagents
  -> Send tool results back to the model
  -> Save the session
  -> Track skill usage and run online skill evolution in the background
```

## Project Structure

```text
Noema/
├── agents/
│   ├── main.py                    # CLI entry point, REPL, and argument parsing
│   ├── agent.py                   # Runtime, model calls, tool scheduling, and context compaction
│   ├── tools.py                   # Built-in tools and permission system
│   ├── shell_safety.py            # Shell command risk analysis (tokenized, nested shells, inline code)
│   ├── pricing.py                 # Model price table for cost estimates
│   ├── prompt.py                  # Dynamic system prompt construction
│   ├── skills.py                  # Skill loading, retrieval, execution, creation, and evolution
│   ├── online_skill_evolution.py  # Online extraction and add/merge/discard decisions
│   ├── skill_evolution.py         # Skill persistence, version snapshots, and audit statistics
│   ├── memory.py                  # Long-term memory
│   ├── mcp_client.py              # MCP stdio JSON-RPC client
│   ├── subagent.py                # Subagent configuration
│   ├── session.py                 # Session persistence and recovery
│   └── ui.py                      # Terminal UI
├── .noema/
│   ├── skills/                    # Project-level skills
│   └── skill-evolution/           # Local skill evolution audit artifacts
├── eval/                          # Reproducible GAIA evaluation (fold / nofold ablation)
├── tests/                         # Unit tests and mock-LLM end-to-end tests
├── scripts/                       # One-click Windows eval scripts, CI workflow template
├── wiki/
│   └── assets/                    # Architecture diagrams and other visual assets
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Set Up the Environment

Recommended environment:

- Python 3.10+
- Windows, macOS or Linux (CI runs the tests on Ubuntu and Windows)
- Git
- ripgrep (optional, recommended)
- Access to an OpenAI-compatible or Anthropic-compatible model API

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"          # installs the `noema` command; runtime deps only: pip install -r requirements.txt
```

### 2. Configure `.env`

Noema automatically loads `.env` from the current directory or a parent directory.

Anthropic-compatible configuration:

```env
APIKEY=sk-your-api-key
API=https://your-host/anthropic
MODEL=claude-sonnet-4-6
```

OpenAI-compatible configuration:

```env
OPENAI_API_KEY=sk-your-api-key
OPENAI_BASE_URL=https://your-host/v1
MODEL=gpt-4o
```

You can also use the generic variables:

```env
APIKEY=sk-your-api-key
API=https://your-host/v1
MODEL=deepseek-chat
```

Protocol and model selection:

- An `API` or `--api-base` URL whose path ends in `/anthropic` or contains `/anthropic/` selects the Anthropic-compatible protocol.
- Otherwise, a configured OpenAI-compatible base URL selects the OpenAI protocol.
- `--model` overrides `MODEL` and `NOEMA_MODEL` from the environment. If both environment variables are set, `MODEL` takes precedence.

### 3. Start the REPL

```bash
python3 -m agents.main
```

Enter a task, for example:

```text
Read this project and explain how the agent loop works.
```

### 4. Run a One-Shot Task

```bash
python3 -m agents.main "Summarize this project's directory structure and core modules."
```

### 5. Use Plan Mode

Plan mode is useful for refactoring, complex fixes, and changes across multiple files. The agent first analyzes the project and writes a plan, then proceeds to execution after approval.

```bash
python3 -m agents.main --plan "Analyze how to improve skill retrieval."
```

You can also toggle plan mode in the REPL:

```text
/plan
```

### 6. Resume the Latest Session

```bash
python3 -m agents.main --resume
```

## Skill Evolution

**Skill evolution** extracts reusable rules from explicit user feedback and adds them to new or existing project-level or user-level `SKILL.md` files.

### 1. Enable Automatic Evolution

`NOEMA_AUTO_SKILL_EVOLUTION` is enabled by default. To configure it explicitly, add the following to `.env`:

```env
NOEMA_AUTO_SKILL_EVOLUTION=1
NOEMA_AUTO_SKILL_TARGET=project
```

- `NOEMA_AUTO_SKILL_EVOLUTION=1` enables online skill evolution.
- `NOEMA_AUTO_SKILL_TARGET=project` stores automatically created skills in the current project's `.noema/skills/` directory.

To create personal skills shared across projects, use:

```env
NOEMA_AUTO_SKILL_TARGET=user
```

Storage locations:

```text
project: <project>/.noema/skills/<skill_name>/SKILL.md
user:    ~/.noema/skills/<skill_name>/SKILL.md
```

### 2. Start with a Permission Mode That Allows Writes

Automatic background skill writes require a permission mode that allows file changes. Use:

```bash
NOEMA_AUTO_SKILL_EVOLUTION=1 \
NOEMA_AUTO_SKILL_TARGET=project \
python3 -m agents.main --accept-edits
```

The runtime also provides a mode that skips all confirmation prompts:

```bash
python3 -m agents.main --yolo
```

Use `--accept-edits` for everyday work. `--yolo` bypasses confirmation and is best reserved for situations where you intend to allow unrestricted execution.

### 3. Give Reusable Feedback

Skill evolution is intended for stable, explicit rules that apply to future tasks of the same kind.

A one-off request is a weak candidate for a reusable skill:

```text
Write a 500-word government report.
```

A reusable preference is a stronger candidate:

```text
When writing government reports, work summaries, or research briefs, start with a usable draft instead of asking repeated follow-up questions. Use this structure: title, background, current situation, problem analysis, actions, and next steps. Keep the language formal and restrained.
```

Feedback can also refine an existing skill:

```text
For future government reports of this kind, include key quantitative indicators rather than relying only on conceptual statements.
```

### 4. How the Evolution Pipeline Works

```text
Turn N: user task
  -> Agent produces a response
  -> Save a pending extraction window
Turn N+1: user feedback
  -> Add feedback to the previous window
  -> online_ingest()
  -> Extractor proposes a candidate skill
  -> Maintainer chooses add / merge / discard
  -> create_skill_file() or evolve_skill_file()
  -> Write SKILL.md
  -> Record provenance, usage statistics, and version snapshots
```

Core implementation files:

```text
agents/agent.py
agents/online_skill_evolution.py
agents/skills.py
agents/skill_evolution.py
```

Local audit artifacts:

```text
.noema/skill-evolution/usage.jsonl
.noema/skill-evolution/online_provenance.jsonl
.noema/skill-evolution/online_skill_provenance.json
.noema/skill-evolution/skill_usage_stats.json
.noema/skill-evolution/history/
```

## Tests

```bash
python -m pytest
```

The tests never call a real model. `tests/mock_llm.py` is a local server that speaks both the OpenAI and
Anthropic streaming protocols and, like the real APIs, rejects requests where a tool call has no matching
result. Coverage includes:

- The agent loop on both protocols: several tool calls in one turn, denied tools, a turn budget that runs
  out mid-turn, tool exceptions, `compact_context` folding, and the utilization gate for folding
- Shell risk analysis: `/bin/rm`, `find -delete`, inline `python -c` / `node -e` code, `curl | sh` and
  nested shells are flagged; ordinary commands are not
- Prompt caching: byte-stable request prefixes, Anthropic cache breakpoints, token accounting with caching
- Permission rules, BM25 skill retrieval, sessions, frontmatter, API configuration, pricing, MCP shutdown
- The GAIA harness: scoring, statistics, budget guard and the worker end to end

## Evaluation

See [eval/README.md](eval/README.md) for the GAIA harness and [data/README.md](data/README.md) for
obtaining the benchmark data (it is not distributed with this repository).

## Further Reading

- [Agent runtime](agents/agent.py)
- [Tools and permissions](agents/tools.py)
- [Skill retrieval and execution](agents/skills.py)
- [Online skill evolution](agents/online_skill_evolution.py)
- [Skill persistence and version history](agents/skill_evolution.py)
- [Architecture diagrams](wiki/assets/architecture/)

Additional Markdown study notes are kept locally under `wiki/` and excluded from version control. Visual assets under `wiki/assets/` are included in the repository so the diagrams referenced by this README remain available on GitHub.
