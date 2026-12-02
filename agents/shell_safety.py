"""Static risk analysis for shell commands proposed by the model.

The previous implementation matched a regex blacklist against the raw string,
which both missed simple variants (``/bin/rm``, ``find . -delete``,
``python -c "import shutil; shutil.rmtree('.')"``) and flagged harmless text
(``npm run format -- src``). This module tokenizes the command instead:

1. Unwrap nested shells: ``$(...)``, backticks, ``bash -c``, ``cmd /c``,
   ``powershell -Command``, ``eval``.
2. Split into simple commands on ``; && || | &`` and newlines.
3. Skip env assignments and wrappers (``env``, ``nohup``, ``timeout`` ...).
4. Judge the real program name (basename, case-insensitive, ``.exe`` stripped)
   plus its arguments, and inspect inline interpreter code.

This is a guard rail that decides when to ask the user, not a sandbox: a
command that passes is "not known to be risky", never "proven safe".
"""

from __future__ import annotations

import re
import shlex

# Programs that are risky whatever their arguments.
DESTRUCTIVE_PROGRAMS = {
    # POSIX
    "rm",
    "rmdir",
    "unlink",
    "shred",
    "dd",
    "mkfs",
    "fdisk",
    "sfdisk",
    "parted",
    "wipefs",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "init",
    "kill",
    "pkill",
    "killall",
    "sudo",
    "su",
    "doas",
    "chown",
    "crontab",
    # Windows cmd
    "del",
    "erase",
    "rd",
    "format",
    "taskkill",
    "diskpart",
    "cipher",
    "takeown",
    "icacls",
    # PowerShell (and common aliases)
    "remove-item",
    "ri",
    "stop-process",
    "spps",
    "clear-content",
    "format-volume",
    "remove-itemproperty",
    "clear-disk",
    "restart-computer",
    "stop-computer",
}

# Wrappers that run another program given in their arguments.
WRAPPERS = {"env", "nohup", "nice", "ionice", "time", "command", "builtin", "exec", "stdbuf", "chronic"}
WRAPPERS_WITH_ARG = {"timeout": 1, "nice": 0}

SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish", "busybox"}
POWERSHELLS = {"powershell", "pwsh"}
INTERPRETERS = {"python", "python3", "python2", "py", "node", "deno", "bun", "perl", "ruby", "php"}

GIT_RISKY = {"push", "reset", "clean", "restore", "rebase", "filter-branch", "filter-repo", "update-ref", "gc", "prune"}

# Dangerous APIs inside inline interpreter code (python -c, node -e, ...).
INLINE_CODE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"shutil\s*\.\s*rmtree",
        r"\bos\s*\.\s*(remove|unlink|rmdir|removedirs|system|popen|kill)\b",
        r"\.\s*(rmSync|rm|unlink|unlinkSync|rmdir|rmdirSync)\s*\(",
        r"\bsubprocess\b",
        r"\bpty\s*\.\s*spawn",
        r"\bfs\s*\.\s*(rm|rmSync|unlink|unlinkSync|rmdir|rmdirSync)\b",
        r"\bchild_process\b",
        r"\brimraf\b",
        r"\bFileUtils\s*\.\s*rm",
        r"\bunlink\b",
        r"\brmtree\b",
        r"\bsystem\s*\(",
        r"`[^`]+`",
    )
]

_SPLIT_OPERATORS = {";", "&&", "||", "|", "&", "\n", ";;", "|&"}
_SUBSHELL_RE = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_DEVICE_WRITE_RE = re.compile(r"(^|[\s>])>+\s*/dev/(sd|hd|nvme|disk|mmcblk|xvd)|\bof=/dev/", re.IGNORECASE)


def _program_name(token: str) -> str:
    name = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for ext in (".exe", ".cmd", ".bat", ".com", ".ps1"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    return name


def _tokenize(command: str) -> list[str] | None:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = []
        for tok in lexer:
            tokens.append(tok)
        return tokens
    except ValueError:
        return None


def _split_segments(tokens: list[str]) -> list[list[str]]:
    segments: list[list[str]] = [[]]
    for tok in tokens:
        if tok in _SPLIT_OPERATORS or (tok and set(tok) <= set(";&|\n")):
            segments.append([])
        else:
            segments[-1].append(tok)
    return [s for s in segments if s]


def _strip_prefix(tokens: list[str]) -> list[str]:
    """Drop env assignments and wrapper programs so tokens[0] is the real program."""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        name = _program_name(tok)
        if _ASSIGNMENT_RE.match(tok):
            i += 1
        elif name in WRAPPERS_WITH_ARG and name not in WRAPPERS:
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
            i += WRAPPERS_WITH_ARG[name]
        elif name in WRAPPERS:
            i += 1
            while i < len(tokens) and (tokens[i].startswith("-") or _ASSIGNMENT_RE.match(tokens[i])):
                i += 1
        elif name == "xargs":
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
        else:
            break
    return tokens[i:]


def _flag_value(args: list[str], flags: tuple[str, ...]) -> str | None:
    lowered = [a.lower() for a in args]
    for flag in flags:
        if flag in lowered:
            idx = lowered.index(flag)
            if idx + 1 < len(args):
                return " ".join(args[idx + 1 :]) if flag in ("/c", "/k") else args[idx + 1]
    return None


def _analyze_segment(tokens: list[str], depth: int) -> list[str]:
    tokens = _strip_prefix(tokens)
    if not tokens:
        return []
    name = _program_name(tokens[0])
    args = tokens[1:]
    lowered = [a.lower() for a in args]
    reasons: list[str] = []

    if tokens[0].startswith("$"):
        reasons.append("program name comes from a variable and cannot be checked")
    elif name in DESTRUCTIVE_PROGRAMS or name.startswith("mkfs."):
        reasons.append(f"runs destructive or privileged program '{name}'")
    elif name == "git" and args:
        sub_idx = 0
        while sub_idx < len(args) and args[sub_idx].startswith("-"):
            sub_idx += 2 if args[sub_idx] in ("-C", "-c") else 1
        sub = lowered[sub_idx] if sub_idx < len(args) else ""
        rest = lowered[sub_idx + 1 :]
        if sub in GIT_RISKY:
            reasons.append(f"git {sub} can discard work or rewrite remote history")
        elif sub == "checkout" and ("." in rest or "--" in rest or "-f" in rest or "--force" in rest):
            reasons.append("git checkout discards local changes")
        elif sub == "branch" and any(a in ("-d", "--delete") for a in rest):
            reasons.append("git branch deletion")
        elif sub == "stash" and rest[:1] and rest[0] in ("drop", "clear"):
            reasons.append("git stash drop/clear loses stashed work")
    elif name == "find" and ("-delete" in lowered or any(a in ("-exec", "-execdir", "-ok") for a in lowered)):
        if "-delete" in lowered:
            reasons.append("find -delete removes files")
        else:
            exec_idx = next(i for i, a in enumerate(lowered) if a in ("-exec", "-execdir", "-ok"))
            inner = [a for a in args[exec_idx + 1 :] if a not in (";", "\\;", "+", "{}")]
            inner_reasons = _analyze_segment(inner, depth + 1) if inner else []
            reasons.extend(f"find -exec: {r}" for r in inner_reasons)
    elif name in ("chmod", "chgrp") and any(a in ("-r", "--recursive") for a in lowered):
        reasons.append(f"recursive {name}")
    elif name in ("mv", "move", "move-item") and args and _program_name(args[-1]) in ("null", "nul"):
        reasons.append("moves files to the null device")
    elif name in ("truncate",):
        reasons.append("truncate overwrites file contents")

    # Nested shells: analyze the inner command string.
    if depth < 4:
        inner = None
        if name in SHELLS:
            # Accept combined flags such as `bash -lc "..."`.
            for i, a in enumerate(args):
                if re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", a) and i + 1 < len(args):
                    inner = args[i + 1]
                    break
        elif name == "cmd":
            inner = _flag_value(args, ("/c", "/k"))
        elif name in POWERSHELLS:
            inner = _flag_value(args, ("-c", "-command", "-encodedcommand"))
            if "-encodedcommand" in lowered or "-enc" in lowered or "-e" in lowered:
                reasons.append("PowerShell encoded command cannot be inspected")
        elif name == "eval":
            inner = " ".join(args)
        elif name in ("iex", "invoke-expression"):
            reasons.append("Invoke-Expression runs arbitrary code")
        if inner:
            reasons.extend(_analyze(inner, depth + 1))

    # Inline interpreter code.
    if name in INTERPRETERS or re.fullmatch(r"python\d(\.\d+)?", name):
        code = _flag_value(args, ("-c", "-e", "--eval", "-r"))
        if code and any(p.search(code) for p in INLINE_CODE_PATTERNS):
            reasons.append(f"inline {name} code touches the filesystem or spawns processes")

    return reasons


def _analyze(command: str, depth: int = 0) -> list[str]:
    reasons: list[str] = []
    if _DEVICE_WRITE_RE.search(command):
        reasons.append("writes directly to a block device")

    for m in _SUBSHELL_RE.finditer(command):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        if inner and depth < 4:
            reasons.extend(_analyze(inner, depth + 1))

    # Heredoc fed to an interpreter (python - <<EOF ...): scan the whole body.
    if re.search(r"<<-?\s*['\"]?\w+", command) and any(p.search(command) for p in INLINE_CODE_PATTERNS):
        if re.search(r"\b(python\d*(\.\d+)?|py|node|perl|ruby|php)\b", command, re.IGNORECASE):
            reasons.append("heredoc script touches the filesystem or spawns processes")

    # Newlines separate commands just like `;`.
    tokens = _tokenize(command.replace("\r\n", "\n").replace("\n", " ; "))
    if tokens is None:
        # Unbalanced quotes: fall back to whitespace tokens so we still see program names.
        tokens = command.replace(";", " ; ").replace("|", " | ").replace("&", " & ").split()
    segments = _split_segments(tokens)

    for idx, seg in enumerate(segments):
        reasons.extend(_analyze_segment(seg, depth))
        # Download piped into an interpreter: curl ... | sh
        if idx + 1 < len(segments):
            first = _program_name(_strip_prefix(seg)[0]) if _strip_prefix(seg) else ""
            nxt = _strip_prefix(segments[idx + 1])
            nxt_name = _program_name(nxt[0]) if nxt else ""
            if first in ("curl", "wget", "iwr", "invoke-webrequest", "irm", "invoke-restmethod") and (
                nxt_name in SHELLS | INTERPRETERS | POWERSHELLS | {"iex", "invoke-expression"}
            ):
                reasons.append(f"pipes downloaded content from {first} into {nxt_name}")

    # De-duplicate while keeping order.
    seen: set[str] = set()
    return [r for r in reasons if not (r in seen or seen.add(r))]


def split_simple_commands(command: str) -> list[str] | None:
    """Split a command line into its simple commands, e.g. ``a && b | c`` -> ``["a", "b", "c"]``.

    Returns None for constructs that cannot be split reliably (command substitution,
    heredocs, process substitution, unbalanced quotes); callers must then treat the
    command as a whole and never auto-approve it.
    """
    if _SUBSHELL_RE.search(command) or "<<" in command or "<(" in command or ">(" in command:
        return None
    tokens = _tokenize(command.replace("\r\n", "\n").replace("\n", " ; "))
    if tokens is None:
        return None
    return [shlex.join(seg) for seg in _split_segments(tokens)]


def analyze_command(command: str) -> list[str]:
    """Return human-readable reasons why ``command`` needs confirmation (empty if none found)."""
    if not command or not command.strip():
        return []
    return _analyze(command)


def is_dangerous(command: str) -> bool:
    return bool(analyze_command(command))
