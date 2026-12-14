"""Add the FOXES MCP server to the MCP clients on this computer: ``helio-foxes-mcp --register``.

Every client that's installed gets a server named ``foxes`` at the given URL:

- Claude Code, through ``claude mcp add`` (user scope, so in every project);
- Codex, OpenAI's coding agent (its CLI, IDE extension and app share one
  config), through ``codex mcp add``, or ``~/.codex/config.toml`` without the CLI;
- Gemini CLI (``~/.gemini/settings.json``), Cursor (``~/.cursor/mcp.json``)
  and VS Code (its user ``mcp.json``), by adding the entry to that file.

A client that already has a ``foxes`` server keeps it, and a config file that
can't be read (VS Code allows comments, for one) is left alone, with a note
to add the server by hand. ChatGPT can't be added from here: it only connects
to servers on the internet.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: The server's name in every client.
NAME = "foxes"
DOCS = "https://griffin-goodwin.github.io/FOXES/mcp.html"
NOT_INSTALLED = "not installed"


class _Unreadable(Exception):
    """A client's config file exists but can't be parsed, so it isn't touched."""


def register(url: str) -> list[tuple[str, str]]:
    """Add the server at ``url`` to each client: ``(client, what happened)``, in a fixed order."""
    results = []
    for client, add in CLIENTS:
        try:
            outcome = add(url)
        except _Unreadable as exc:
            outcome = f"couldn't read {exc}; add it by hand"
        except Exception as exc:  # One client's trouble mustn't stop the others.
            outcome = f"failed ({exc}); add it by hand"
        results.append((client, outcome))
    return results


def report(url: str, results: list[tuple[str, str]]) -> str:
    """What :func:`register` did, for the terminal."""
    width = max(len(client) for client, _ in results)
    lines = [f"Adding the FOXES MCP server ({url}) to the MCP clients on this computer:"]
    lines += [f"  {client:<{width}}  {outcome}" for client, outcome in results]
    if any(outcome.startswith("added") for _, outcome in results):
        lines.append("Restart a client (or start a new session in it) to see the FOXES tools.")
    lines.append(f"ChatGPT only connects to servers on the internet, so it can't be added from here: "
                 f"see {DOCS}#chatgpt")
    return "\n".join(lines)


# The clients.
#
# One function per client, each taking the server's URL and returning what
# happened, as shown in the terminal: "not installed", "already set up", or
# "added ...". Each first checks whether the client is installed (its command
# on PATH, or its config folder), then leaves an existing "foxes" entry
# alone. A client with its own "mcp add" command is set up through that
# (Claude Code, and Codex when its CLI is there), since the command knows
# its config format best; the others get an entry added to their JSON file.
# To support a new client, write its function and add it to CLIENTS.


def _claude_code(url: str) -> str:
    cli = shutil.which("claude")
    if cli is None:
        return NOT_INSTALLED
    if _run([cli, "mcp", "get", NAME]).returncode == 0:
        return "already set up"
    _check(_run([cli, "mcp", "add", "--scope", "user", "--transport", "http", NAME, url]))
    return "added"


def _codex(url: str) -> str:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    config = home / "config.toml"
    cli = shutil.which("codex")
    if cli is None and not home.is_dir():
        return NOT_INSTALLED
    servers = _toml(config).get("mcp_servers", {})
    if NAME in servers:
        return _already(servers[NAME], url)
    if cli is not None:  # Its own command knows its format best.
        _check(_run([cli, "mcp", "add", NAME, "--url", url]))
        return "added"
    text = config.read_text(encoding="utf-8") if config.exists() else ""
    home.mkdir(parents=True, exist_ok=True)
    with config.open("a", encoding="utf-8") as file:
        file.write(("\n" if text and not text.endswith("\n") else "") + f'\n[mcp_servers.{NAME}]\nurl = "{url}"\n')
    return f"added to {config}"


def _gemini(url: str) -> str:
    home = Path.home() / ".gemini"
    if shutil.which("gemini") is None and not home.is_dir():
        return NOT_INSTALLED
    return _add_to_json(home / "settings.json", "mcpServers", {"httpUrl": url}, url)  # httpUrl: streamable HTTP.


def _cursor(url: str) -> str:
    home = Path.home() / ".cursor"
    if not home.is_dir():
        return NOT_INSTALLED
    return _add_to_json(home / "mcp.json", "mcpServers", {"url": url}, url)


def _vscode(url: str) -> str:
    user = _vscode_user_dir()
    if not user.is_dir():
        return NOT_INSTALLED
    return _add_to_json(user / "mcp.json", "servers", {"type": "http", "url": url}, url)


def _vscode_user_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Code" / "User"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Code" / "User"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "Code" / "User"


CLIENTS: list[tuple[str, Callable[[str], str]]] = [
    ("Claude Code", _claude_code),
    ("Codex", _codex),
    ("Gemini CLI", _gemini),
    ("Cursor", _cursor),
    ("VS Code", _vscode),
]


# Helpers.
#
# Reading and writing client config files without damaging them: a file that
# can't be parsed raises _Unreadable and is never rewritten.


def _add_to_json(path: Path, key: str, entry: dict[str, str], url: str) -> str:
    """Add ``entry`` as ``data[key]["foxes"]`` in the JSON file at ``path`` (made if missing)."""
    data: Any = {}
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if text.strip():
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise _Unreadable(f"{path} ({exc.msg}, line {exc.lineno})") from exc
    servers = data.setdefault(key, {}) if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise _Unreadable(f"{path} (not the expected layout)")
    if NAME in servers:
        return _already(servers[NAME], url)
    servers[NAME] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"added to {path}"


def _toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise _Unreadable(f"{path} ({exc})") from exc


def _already(entry: Any, url: str) -> str:
    """A ``foxes`` server is already there: say so, and whether it points somewhere else."""
    existing = None
    if isinstance(entry, dict):  # Clients name the address "url" or, in Gemini CLI, "httpUrl".
        existing = entry.get("url") or entry.get("httpUrl") or None
    if existing is None or existing == url:
        return "already set up"
    return f"already has a '{NAME}' server at {existing}; left as it is"


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)


def _check(result: subprocess.CompletedProcess[str]) -> None:
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(message[-1] if message else f"exit code {result.returncode}")
