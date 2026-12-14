"""``helio-foxes-mcp --register`` adds the server to installed MCP clients, and never clobbers their configs."""

import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from helio_foxes.mcp import _clients
from helio_foxes.mcp.server import main

URL = "http://127.0.0.1:8123/mcp/"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home folder, no client CLIs on the PATH, and VS Code's user folder under the home."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(_clients.shutil, "which", lambda name: None)
    monkeypatch.setattr(_clients, "_vscode_user_dir", lambda: tmp_path / "Code" / "User")
    monkeypatch.setattr(_clients, "_run", lambda command: pytest.fail(f"Ran {command} with no CLI installed"))
    return tmp_path


def outcomes(url=URL):
    return dict(_clients.register(url))


def install_all(home):
    for folder in (".codex", ".gemini", ".cursor", "Code/User"):
        (home / folder).mkdir(parents=True)


def test_nothing_installed_writes_nothing(home):
    assert set(outcomes().values()) == {"not installed"}
    assert not any(home.iterdir())


def test_adds_to_every_installed_client_once(home):
    install_all(home)
    (home / ".codex" / "config.toml").write_text('model = "o4"\n\n[mcp_servers.other]\ncommand = "x"')
    first = outcomes()
    assert first["Claude Code"] == "not installed"  # Its CLI is the only way in.
    assert all(first[client].startswith("added to") for client in ("Codex", "Gemini CLI", "Cursor", "VS Code"))

    codex = tomllib.loads((home / ".codex" / "config.toml").read_text())
    assert codex["model"] == "o4" and codex["mcp_servers"]["other"] == {"command": "x"}  # Kept.
    assert codex["mcp_servers"]["foxes"] == {"url": URL}
    assert json.loads((home / ".gemini" / "settings.json").read_text()) == {"mcpServers": {"foxes": {"httpUrl": URL}}}
    assert json.loads((home / ".cursor" / "mcp.json").read_text()) == {"mcpServers": {"foxes": {"url": URL}}}
    assert json.loads((home / "Code/User/mcp.json").read_text()) == {"servers": {"foxes": {"type": "http", "url": URL}}}

    again = outcomes()
    assert all(again[client] == "already set up" for client in ("Codex", "Gemini CLI", "Cursor", "VS Code"))


def test_keeps_other_settings_and_an_existing_foxes_server(home):
    install_all(home)
    cursor = home / ".cursor" / "mcp.json"
    cursor.write_text(json.dumps({"mcpServers": {"foxes": {"url": "http://elsewhere:9000/mcp/"}, "x": {}}}))
    gemini = home / ".gemini" / "settings.json"
    gemini.write_text(json.dumps({"theme": "dark", "mcpServers": {"x": {"command": "y"}}}))
    result = outcomes()
    assert result["Cursor"] == "already has a 'foxes' server at http://elsewhere:9000/mcp/; left as it is"
    assert json.loads(cursor.read_text())["mcpServers"]["foxes"]["url"] == "http://elsewhere:9000/mcp/"
    settings = json.loads(gemini.read_text())
    assert settings["theme"] == "dark" and set(settings["mcpServers"]) == {"x", "foxes"}


@pytest.mark.parametrize("text", ['{\n  // My servers\n  "servers": {}\n}', "[1, 2]", '{"servers": []}'])
def test_leaves_a_file_it_cannot_read_untouched(home, text):
    install_all(home)
    vscode = home / "Code/User/mcp.json"
    vscode.write_text(text)
    assert outcomes()["VS Code"].startswith(f"couldn't read {vscode}")
    assert outcomes()["VS Code"].endswith("add it by hand")
    assert vscode.read_text() == text


def test_uses_the_claude_and_codex_commands_when_installed(home, monkeypatch):
    commands = []

    def run(command):
        commands.append(command[1:])
        missing = command[1:3] == ["mcp", "get"]  # Claude Code doesn't have it yet.
        return subprocess.CompletedProcess(command, 1 if missing else 0, "", "")

    monkeypatch.setattr(_clients.shutil, "which", lambda name: f"/bin/{name}" if name in ("claude", "codex") else None)
    monkeypatch.setattr(_clients, "_run", run)
    result = outcomes()
    assert result["Claude Code"] == result["Codex"] == "added"
    assert commands == [["mcp", "get", "foxes"],
                        ["mcp", "add", "--scope", "user", "--transport", "http", "foxes", URL],
                        ["mcp", "add", "foxes", "--url", URL]]
    assert not (home / ".codex").exists()  # The CLI wrote its own config.


def test_a_failing_client_does_not_stop_the_others(home, monkeypatch):
    install_all(home)
    monkeypatch.setattr(_clients.shutil, "which", lambda name: "/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(_clients, "_run", lambda command: subprocess.CompletedProcess(command, 1, "", "boom\nno"))
    result = outcomes()
    assert result["Claude Code"] == "failed (no); add it by hand"
    assert result["Cursor"].startswith("added to")


def test_register_flag_reports_and_does_not_start_the_server(home, capsys, monkeypatch):
    install_all(home)
    monkeypatch.setattr("helio_foxes.mcp.server.service", lambda: pytest.fail("Started the server"))
    main(["--register", "--port", "9000", "--path", "/tools"])
    out = capsys.readouterr().out
    assert "http://127.0.0.1:9000/tools/" in out
    assert "Restart a client" in out and "#chatgpt" in out
    assert json.loads((home / ".cursor" / "mcp.json").read_text())["mcpServers"]["foxes"]["url"].endswith(":9000/tools/")


@pytest.mark.parametrize("platform, expected", [
    ("darwin", "Library/Application Support/Code/User"), ("linux", ".config/Code/User"),
])
def test_vscode_user_folder(tmp_path, monkeypatch, platform, expected):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(_clients.sys, "platform", platform)
    assert _clients._vscode_user_dir() == tmp_path / expected
