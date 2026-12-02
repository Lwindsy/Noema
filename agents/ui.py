# Terminal presentation: Rich panels, streamed text, tool summaries, plan-approval options, and catalog tables.
# The UI only renders results; callers retain control of permissions, tool calls, and persistence.
# The spinner uses a shared background thread; the protocol layer stops it when streamed text arrives.

"""Terminal UI rendering — colored output, spinner, tool display."""

from __future__ import annotations

import sys
import threading
import time

from rich import box
from rich.align import Align
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console(highlight=False)

# ─── Basic output ──────────────────────────────────────────


# Convert display values to encodable UTF-8 text so unusual characters do not interrupt terminal output.
def _safe_text(value: object) -> str:
    return str(value).encode("utf-8", errors="replace").decode("utf-8")


# Write and flush stdout immediately for shared use by streamed text and the spinner.
def _safe_stdout_write(text: object) -> None:
    sys.stdout.write(_safe_text(text))
    sys.stdout.flush()


NOEMA_MARK = r"""
          .
      .   |   .
       \  |  /
    ----  *  ----
       /  |  \
      .   |   .
          .
"""


# Display Noema branding and common commands as the initial REPL interface.
def print_welcome() -> None:
    title = Text("Noema", style="bold #f6c177")
    subtitle = Text("Evolvable Coding Agent CLI", style="bold cyan")
    mark = Text(NOEMA_MARK, style="bold #d19a66")

    commands = Table.grid(padding=(0, 2))
    commands.add_column(style="bold cyan", no_wrap=True)
    commands.add_column(style="dim")
    commands.add_row("/plan", "read-only planning workflow")
    commands.add_row("/skills", "list reusable skills")
    commands.add_row("/skill-create", "create a reusable skill")
    commands.add_row("/skill-stats", "show skill evolution stats")
    commands.add_row("/memory", "list long-term memories")
    commands.add_row("/compact", "compact current context")
    commands.add_row("exit", "quit the session")

    body = Table.grid()
    body.add_row(Align.center(mark))
    body.add_row(Align.center(title))
    body.add_row(Align.center(subtitle))
    body.add_row("")
    body.add_row(Panel(commands, title="Quick Commands", border_style="cyan", box=box.ROUNDED))

    console.print()
    console.print(
        Panel(
            body,
            title="[bold #f6c177] Noema ready [/bold #f6c177]",
            subtitle="[dim]Type your request below[/dim]",
            border_style="#d19a66",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )
    console.print()


# Print an input prompt without a newline so input can continue on the same line.
def print_user_prompt() -> None:
    console.print("\n[bold #f6c177]Noema[/bold #f6c177] [dim]❯[/dim] ", end="")


# Print model text chunks preserving the stream's original newlines and order.
def print_assistant_text(text: str) -> None:
    _safe_stdout_write(text)


# Display tool types and compact argument summaries without executing or validating tools in the UI.
def print_tool_call(name: str, inp: dict) -> None:
    icon = _get_tool_icon(name)
    summary = _get_tool_summary(name, inp)
    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold yellow", no_wrap=True)
    table.add_column(style="white")
    table.add_row("tool", f"{icon} {name}")
    if summary:
        table.add_row("input", _safe_text(summary))
    console.print(
        Panel(
            table,
            title="[bold yellow]Tool Call[/bold yellow]",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Show successful file changes in diff panels and other results as bounded previews.
def print_tool_result(name: str, result: str) -> None:
    result = _safe_text(result)
    if (name in ("edit_file", "write_file")) and not result.startswith("Error"):
        _print_file_change_result(name, result)
        return
    max_len = 500
    truncated = result
    if len(result) > max_len:
        truncated = result[:max_len] + f"\n  ... ({len(result)} chars total)"
    console.print(
        Panel(
            _safe_text(truncated),
            title=f"[dim]{name} result[/dim]",
            border_style="dim",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Distinguish diff position, deletion, and addition lines and limit display length.
def _print_file_change_result(_name: str, result: str) -> None:
    lines = result.split("\n")
    console.print(
        Panel(
            _safe_text(lines[0]),
            title="[bold green]File Change[/bold green]",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    max_display = 40
    content_lines = lines[1:]
    display_lines = content_lines[:max_display]

    for line in display_lines:
        if not line.strip():
            continue
        if line.startswith("@@"):
            console.print(f"[cyan]  {line}[/cyan]")
        elif line.startswith("- "):
            console.print(f"[red]  {line}[/red]")
        elif line.startswith("+ "):
            console.print(f"[green]  {line}[/green]")
        else:
            console.print(f"[dim]  {line}[/dim]")
    if len(content_lines) > max_display:
        console.print(f"[dim]  ... ({len(content_lines) - max_display} more lines)[/dim]")


# Show caller-provided errors in a consistent error panel.
def print_error(msg: str) -> None:
    console.print(
        Panel(
            _safe_text(msg),
            title="[bold red]Error[/bold red]",
            border_style="red",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Display an operation awaiting confirmation; an interaction callback reads the user's approval.
def print_confirmation(command: str) -> None:
    console.print(
        Panel(
            _safe_text(command),
            title="[bold yellow]Dangerous command[/bold yellow]",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Print a divider after a main conversation turn, distinct from the end of a single streamed response.
def print_divider() -> None:
    console.rule("[dim]turn complete[/dim]", style="dim")


# Show estimated accumulated cost at fixed local rates using agent-provided measurements.
def print_cost(
    input_tokens: int, output_tokens: int, cost: float | None = None, priced: bool = True, cache_read_tokens: int = 0
) -> None:
    if cost is None:
        from .pricing import DEFAULT_PRICE

        cost = (input_tokens * DEFAULT_PRICE.input + output_tokens * DEFAULT_PRICE.output) / 1_000_000
        priced = False
    table = Table.grid(padding=(0, 2))
    table.add_column(style="cyan")
    table.add_column(style="white")
    table.add_row("input", f"{input_tokens} tokens")
    if cache_read_tokens:
        table.add_row("cached", f"{cache_read_tokens} tokens")
    table.add_row("output", f"{output_tokens} tokens")
    note = "" if priced else "  (unknown model: default $3/$15 per MTok; set NOEMA_PRICE_IN/OUT)"
    table.add_row("estimate", f"${cost:.4f}{note}")
    console.print(Panel(table, title="Cost", border_style="cyan", box=box.ROUNDED))


# Display retry count and reason without scheduling retries or waiting.
def print_retry(attempt: int, max_retries: int, reason: str) -> None:
    console.print(_safe_text(f"\n  [yellow]↻ Retry {attempt}/{max_retries}: {reason}[/yellow]"))


# Display general information such as runtime state, command results, and mode changes.
def print_info(msg: str) -> None:
    console.print(
        Panel(
            _safe_text(msg),
            title="[bold cyan]Info[/bold cyan]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Display runtime notices requiring attention with consistent warning styling.
def print_warning(msg: str) -> None:
    console.print(
        Panel(
            _safe_text(msg),
            title="[bold yellow]Notice[/bold yellow]",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Print the REPL exit message without saving sessions or terminating the process itself.
def print_goodbye() -> None:
    console.print(
        Panel(
            Text("Bye. See you next time with Noema.", style="bold #f6c177"),
            border_style="#d19a66",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Report interruption of the main request and explain the next exit interaction.
def print_interrupted() -> None:
    print_warning("Interrupted. Press Ctrl+C again to exit.")


# ─── Spinner ──────────────────────────────────────────────

SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

_spinner_thread: threading.Thread | None = None
_spinner_stop = threading.Event()


# Prevent duplicate shared animation threads and clear the previous stop signal.
def start_spinner(label: str = "Thinking") -> None:
    global _spinner_thread
    if _spinner_thread is not None:
        return
    _spinner_stop.clear()

    # Update the same terminal line at a fixed interval and use an Event to respond to stop requests.
    def _run() -> None:
        frame = 0
        _safe_stdout_write(f"\n  {SPINNER_FRAMES[0]} {label}...")
        while not _spinner_stop.is_set():
            time.sleep(0.08)
            frame = (frame + 1) % len(SPINNER_FRAMES)
            _safe_stdout_write(f"\r  {SPINNER_FRAMES[frame]} {label}...")

    _spinner_thread = threading.Thread(target=_run, daemon=True)
    _spinner_thread.start()


# Signal stop, wait briefly for the thread, and clear the terminal line used by the animation.
def stop_spinner() -> None:
    global _spinner_thread
    if _spinner_thread is None:
        return
    _spinner_stop.set()
    _spinner_thread.join(timeout=1)
    _spinner_thread = None
    _safe_stdout_write("\r\033[K")


# ─── Plan approval display ──────────────────────────────────


# Show a bounded plan preview; the caller retains the complete content.
def print_plan_for_approval(plan_content: str) -> None:
    lines = plan_content.split("\n")
    max_lines = 60
    preview = "\n".join(lines[:max_lines])
    if len(lines) > max_lines:
        preview += f"\n\n... ({len(lines) - max_lines} more lines)"
    console.print(
        Panel(
            _safe_text(preview),
            title="[bold cyan]Plan for Approval[/bold cyan]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )


# Display four plan-approval options matching the REPL callback contract.
def print_plan_approval_options() -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column("choice", style="bold yellow", no_wrap=True)
    table.add_column("action", style="white")
    table.add_column("detail", style="dim")
    table.add_row("1", "Clear context and execute", "fresh start with auto-accept edits")
    table.add_row("2", "Execute", "keep context, auto-accept edits")
    table.add_row("3", "Manually approve edits", "keep context, confirm each edit")
    table.add_row("4", "Keep planning", "provide feedback to revise")
    console.print(
        Panel(table, title="[bold yellow]Choose an option[/bold yellow]", border_style="yellow", box=box.ROUNDED)
    )


# ─── Sub-agent display ──────────────────────────────────────


# Show the subtask type and description without spawning an execution instance.
def print_sub_agent_start(agent_type: str, description: str) -> None:
    console.print(
        Panel(
            _safe_text(description),
            title=f"[bold magenta]Sub-agent started: {agent_type}[/bold magenta]",
            border_style="magenta",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Mark the end of subtask display; the caller's result text reports success or failure.
def print_sub_agent_end(agent_type: str, _description: str) -> None:
    console.print(
        Panel(
            "completed",
            title=f"[bold magenta]Sub-agent finished: {agent_type}[/bold magenta]",
            border_style="magenta",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )


# Show memory type, name, and description without printing all memory content.
def print_memory_entries(memories: list[object]) -> None:
    table = Table(box=box.ROUNDED, header_style="bold cyan", border_style="cyan")
    table.add_column("Type", style="bold #f6c177", no_wrap=True)
    table.add_column("Name", style="white")
    table.add_column("Description", style="dim")
    for m in memories:
        table.add_row(
            _safe_text(getattr(m, "type", "")),
            _safe_text(getattr(m, "name", "")),
            _safe_text(getattr(m, "description", "")),
        )
    console.print(Panel(table, title="[bold cyan]Memories[/bold cyan]", border_style="cyan", box=box.ROUNDED))


# Show skill source and execution mode, prefixing manually invocable names with a slash.
def print_skill_entries(skills: list[object]) -> None:
    table = Table(box=box.ROUNDED, header_style="bold cyan", border_style="cyan")
    table.add_column("Skill", style="bold #f6c177", no_wrap=True)
    table.add_column("Source", style="cyan", no_wrap=True)
    table.add_column("Mode", style="magenta", no_wrap=True)
    table.add_column("Description", style="white")
    for s in skills:
        name = getattr(s, "name", "")
        tag = f"/{name}" if getattr(s, "user_invocable", False) else name
        table.add_row(
            _safe_text(tag),
            _safe_text(getattr(s, "source", "")),
            _safe_text(getattr(s, "context", "")),
            _safe_text(getattr(s, "description", "")),
        )
    console.print(Panel(table, title="[bold cyan]Skills[/bold cyan]", border_style="cyan", box=box.ROUNDED))


# ─── Tool icons and summaries ───────────────────────────────

_TOOL_ICONS = {
    "read_file": "📖",
    "write_file": "✏️",
    "edit_file": "🔧",
    "list_files": "📁",
    "grep_search": "🔍",
    "run_shell": "💻",
    "skill": "⚡",
    "skill_create": "🍪",
    "skill_evolve": "🧬",
    "agent": "🤖",
}


# Choose icons for known tools and use a generic fallback for unknown or external tools.
def _get_tool_icon(name: str) -> str:
    return _TOOL_ICONS.get(name, "🔨")


# Extract a readable one-line argument summary; preview only the opening of long shell commands.
def _get_tool_summary(name: str, inp: dict) -> str:
    if name == "read_file":
        return inp.get("file_path", "")
    if name == "write_file":
        return inp.get("file_path", "")
    if name == "edit_file":
        return inp.get("file_path", "")
    if name == "list_files":
        return inp.get("pattern", "")
    if name == "grep_search":
        return f'"{inp.get("pattern", "")}" in {inp.get("path", ".")}'
    if name == "run_shell":
        cmd = inp.get("command", "")
        return cmd[:60] + "..." if len(cmd) > 60 else cmd
    if name == "skill":
        return inp.get("skill_name", "")
    if name == "skill_create":
        return inp.get("name", "")
    if name == "skill_evolve":
        return inp.get("skill_name", "")
    if name == "agent":
        return f"[{inp.get('type', 'general')}] {inp.get('description', '')}"
    return ""
