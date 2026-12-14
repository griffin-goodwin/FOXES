#!/usr/bin/env bash
# Run the FOXES MCP server on macOS or Linux: no Python, pip or git needed. It
# installs uv (a single binary), which installs helio-foxes, and serves MCP at
# http://127.0.0.1:8123/mcp/.
#
# It asks for the name of a conda environment to create and installs FOXES
# there, so you can also `conda activate` it and use FOXES from Python or
# Jupyter. Without conda, it offers to install Miniforge (conda) first. Answer
# none (or no) and uv fetches its own Python and keeps FOXES in its cache, so
# nothing else on your machine changes. Later runs reuse the answer.
#
#   curl -LsSf https://raw.githubusercontent.com/griffin-goodwin/FOXES/main/scripts/run_foxes_mcp.sh | bash
#
# or, from a copy of the repository: bash scripts/run_foxes_mcp.sh
#
# Settings (all optional):
#   JSOC_EMAIL      your email registered at http://jsoc.stanford.edu/ajax/register_email.html
#                   (asked for if unset; without it, only already-downloaded times work)
#   FOXES_CONDA_ENV the conda environment to install in, instead of asking (created if
#                   it doesn't exist), or none to use uv's cache; kept for later runs
#   FOXES_SOURCE    where to install helio-foxes from (default: helio-foxes from PyPI).
#                   A local folder or a git URL also works, e.g. ~/FOXES or
#                   "git+https://github.com/griffin-goodwin/FOXES" (git URLs need git installed)
#   FOXES_PORT      port to serve on (default 8123)
#   FOXES_PYTHON    Python version for a new environment (default 3.12)
#   FOXES_REGISTER  0 to skip adding the server to your MCP clients
set -euo pipefail

SOURCE="${FOXES_SOURCE:-helio-foxes}"
PORT="${FOXES_PORT:-8123}"
PYTHON_VERSION="${FOXES_PYTHON:-3.12}"
DEFAULT_ENV=helio-foxes
URL="http://127.0.0.1:${PORT}/mcp/"
if [ "$SOURCE" = helio-foxes ]; then FROM="PyPI"; else FROM="$SOURCE"; fi

say() { printf '\033[1m==> %s\033[0m\n' "$*" >&2; }
have_tty() { { : </dev/tty; } 2>/dev/null; }  # A terminal to ask on, even when piped from curl.
ask() {  # Prints the answer to the question $1; nothing if there's no terminal.
  local answer=""
  if have_tty; then
    printf '%s' "$1" >&2
    read -r answer </dev/tty || true
  fi
  printf '%s' "$answer"
}

# 1. uv: installs Python and packages, no admin rights needed.
if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"  # Where uv's installer puts it.
fi
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv (https://docs.astral.sh/uv/)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. JSOC email, needed to download AIA images and active regions.
if [ -z "${JSOC_EMAIL:-}" ] && [ -z "${FOXES_JSOC_EMAIL:-}" ]; then
  JSOC_EMAIL="$(ask 'JSOC email (registered at jsoc.stanford.edu; Enter to skip): ')"
  if [ -n "$JSOC_EMAIL" ]; then
    export JSOC_EMAIL
  else
    say "No JSOC email: only times already downloaded will work"
  fi
fi

# 3. Something already on the port? Say so instead of failing halfway.
if curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/ping" 2>/dev/null; then
  say "A FOXES server is already running at $URL"
  exit 0
fi

# 4. itipy, which FOXES uses to process AIA images, lists packages FOXES never
#    needs (Jupyter, wandb, Google Cloud, ...): these overrides leave them out,
#    about 95 packages and 220 MB.
OVERRIDES="${XDG_CACHE_HOME:-$HOME/.cache}/helio_foxes/uv-overrides.txt"
mkdir -p "$(dirname "$OVERRIDES")"
cat >"$OVERRIDES" <<'EOF'
jupyter ; sys_platform == 'never'
wandb ; sys_platform == 'never'
google ; sys_platform == 'never'
google-cloud-storage ; sys_platform == 'never'
pytorch-fid ; sys_platform == 'never'
sunpy-soar ; sys_platform == 'never'
EOF

# 5. Where to install: a conda environment, so FOXES also works from your own
#    Python and Jupyter, or uv's cache. The answer is kept for later runs.
CHOICE_FILE="$(dirname "$OVERRIDES")/mcp-conda-env"  # An environment name, or none.
find_conda() {  # conda's path, if it's on PATH or in a usual place.
  local conda
  for conda in "${CONDA_EXE:-}" "$(command -v conda 2>/dev/null || true)" \
      "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" \
      /opt/miniforge3/bin/conda /opt/miniconda3/bin/conda /opt/anaconda3/bin/conda \
      /opt/homebrew/Caskroom/miniforge/base/bin/conda; do
    if [ -n "$conda" ] && [ -x "$conda" ]; then printf '%s' "$conda"; return; fi
  done
}
install_miniforge() {  # Miniforge: conda set up for conda-forge, no admin rights needed.
  local folder
  folder="$(mktemp -d)"  # The installer only runs from a file ending in .sh.
  say "Installing Miniforge (conda) in $HOME/miniforge3"
  if ! curl -fLsS -o "$folder/miniforge.sh" \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" ||
     ! bash "$folder/miniforge.sh" -b -p "$HOME/miniforge3"; then
    rm -rf "$folder"
    say "Installing Miniforge failed (see above). Run again and answer no to use uv instead."
    exit 1
  fi
  rm -rf "$folder"
  CONDA="$HOME/miniforge3/bin/conda"
  NEW_CONDA=1
  # So `conda activate` works in new terminals.
  "$CONDA" init "$(basename "${SHELL:-bash}")" >/dev/null ||
    say "Couldn't set conda up for your shell; run: $CONDA init"
}
conda_prefix() {  # The folder of conda environment $1, or nothing if there's none.
  "$CONDA" env list | awk -v name="$1" '!/^#/ && NF >= 2 && $1 == name { print $NF }'
}

CONDA="$(find_conda)"
NEW_CONDA=""
CONDA_ENV="${FOXES_CONDA_ENV:-}"
ASKED=""  # The name was typed just now, rather than set or remembered.
if [ -z "$CONDA_ENV" ] && [ -f "$CHOICE_FILE" ]; then
  CONDA_ENV="$(cat "$CHOICE_FILE")"
  if [ "$CONDA_ENV" = none ]; then
    say "Using uv's cache, as last time (FOXES_CONDA_ENV=<name> to use conda)"
  elif [ -n "$CONDA" ]; then
    say "Using conda environment '$CONDA_ENV', as last time (FOXES_CONDA_ENV to change)"
  else
    CONDA_ENV=""  # conda has gone since: ask again.
  fi
fi
if [ -z "$CONDA_ENV" ] && have_tty; then
  if [ -z "$CONDA" ]; then
    case "$(ask "conda isn't installed. Install Miniforge (conda, in ~/miniforge3) so you can also use FOXES from Python and Jupyter? [y/N] ")" in
      [yY]*) install_miniforge ;;
      *) CONDA_ENV=none ;;
    esac
  fi
  if [ -z "$CONDA_ENV" ]; then
    CONDA_ENV="$(ask "Name of a conda environment to install FOXES in [$DEFAULT_ENV], or none to skip conda: ")"
    CONDA_ENV="${CONDA_ENV:-$DEFAULT_ENV}"
    ASKED=1
  fi
fi
if [ "$CONDA_ENV" = none ]; then
  printf 'none\n' >"$CHOICE_FILE"
  CONDA_ENV=""
fi

if [ -n "$CONDA_ENV" ]; then
  if [ -z "$CONDA" ]; then
    say "FOXES_CONDA_ENV is set, but conda isn't installed (or isn't on PATH)"
    exit 1
  fi
  case "$CONDA_ENV" in
    *[!A-Za-z0-9._-]*)
      say "'$CONDA_ENV' can't be used as an environment name: use letters, digits, '.', '_' and '-'"
      exit 1 ;;
  esac
  PREFIX="$(conda_prefix "$CONDA_ENV")"
  if [ -z "$PREFIX" ]; then
    say "Creating conda environment '$CONDA_ENV' with Python $PYTHON_VERSION"
    # conda-forge only: Anaconda's default channel stops scripts that haven't
    # accepted its terms of service.
    "$CONDA" create --yes --quiet --name "$CONDA_ENV" \
      --channel conda-forge --override-channels "python=$PYTHON_VERSION"
    PREFIX="$(conda_prefix "$CONDA_ENV")"
    if [ -z "$PREFIX" ]; then
      say "conda made '$CONDA_ENV' but 'conda env list' doesn't show where"
      exit 1
    fi
  elif [ -n "$ASKED" ]; then
    # An environment you already had: installing PyTorch and the rest can change it.
    case "$(ask "Conda environment '$CONDA_ENV' already exists. Install helio-foxes in it anyway? This can change its packages. [y/N] ")" in
      [yY]*) ;;
      *)
        say "Left '$CONDA_ENV' alone. Run again and choose a new name (or none)."
        exit 1 ;;
    esac
  fi
  printf '%s\n' "$CONDA_ENV" >"$CHOICE_FILE"
  say "Installing helio-foxes from $FROM in conda environment '$CONDA_ENV'"
  if ! uv pip install --python "$PREFIX/bin/python" --overrides "$OVERRIDES" \
      --upgrade-package helio-foxes --reinstall-package helio-foxes "$SOURCE"; then
    say "Installing helio-foxes in '$CONDA_ENV' failed (see above)"
    exit 1
  fi
  PYTHON=("$PREFIX/bin/python")
  SERVER=("$PREFIX/bin/helio-foxes-mcp")
else
  # uv installs on first use and caches it; --refresh-package picks up a new
  # helio-foxes release instead of a cached older one.
  UV_RUN=(uv tool run --python "$PYTHON_VERSION" --overrides "$OVERRIDES"
          --refresh-package helio-foxes --from "$SOURCE")
  PYTHON=("${UV_RUN[@]}" python)
  SERVER=("${UV_RUN[@]}" helio-foxes-mcp)
  say "Installing helio-foxes from $FROM (Python $PYTHON_VERSION)"
fi

# 6. Check helio-foxes has the MCP server. The first run downloads Python,
#    PyTorch and the package (about 1 GB on macOS, several GB on Linux with
#    CUDA; several minutes); later runs take seconds. -I: check the installed
#    package, not a helio_foxes folder in the current directory.
CHECK_LOG="$(mktemp)"
if ! VERSION="$("${PYTHON[@]}" -I -c '
import importlib.metadata as metadata
print(metadata.version("helio-foxes"), flush=True)
import helio_foxes.mcp
' 2>"$CHECK_LOG")"; then
  if grep -q "No module named 'helio_foxes.mcp'" "$CHECK_LOG"; then
    say "helio-foxes ${VERSION:-?} from $FROM has no MCP server: it needs a newer release."
    say "Until one is out, install from the repository instead:"
    say "  FOXES_SOURCE='git+https://github.com/griffin-goodwin/FOXES' bash run_foxes_mcp.sh"
  else
    say "Installing helio-foxes from $FROM failed:"
    tail -n 20 "$CHECK_LOG" >&2
  fi
  rm -f "$CHECK_LOG"
  exit 1
fi
rm -f "$CHECK_LOG"
say "helio-foxes $VERSION is ready"

# 7. Add it to the MCP clients installed here (Claude Code, Codex, Gemini CLI,
#    Cursor, VS Code) as 'foxes'. Clients that already have it are left alone.
if [ "${FOXES_REGISTER:-1}" != 0 ]; then
  "${SERVER[@]}" --register --port "$PORT" ||
    say "Couldn't add the server to your MCP clients; point them at $URL"
fi

# 8. Run it. Model weights download on the first prediction. Ctrl-C stops it.
if [ -n "$NEW_CONDA" ]; then
  say "To use FOXES from Python or Jupyter: open a new terminal, then: conda activate $CONDA_ENV"
elif [ -n "$CONDA_ENV" ]; then
  say "To use FOXES from Python or Jupyter: conda activate $CONDA_ENV"
fi
say "Starting the FOXES MCP server at $URL"
exec "${SERVER[@]}" --host 127.0.0.1 --port "$PORT"
