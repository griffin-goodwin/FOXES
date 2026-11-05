# Additional FOXES tutorials

Start with the combined [FOXES workshop](../FOXES_Workshop.ipynb). This folder preserves the original MCP and agent tutorials and their helpers. The [saved workshop observations](../saved_observations/README.md) are beside the main workshop notebook.

> **Reading this in the CORE repo?** This folder is a copy of
> [`foxes-reflex/tutorials/`](https://github.com/FrontierDevelopmentLab/2026-HL-FOXES-UI/tree/main/foxes-reflex/tutorials)
> from the 2026-HL-FOXES-UI repo. The notebooks keep their outputs, so
> you can read every result here without running anything. To run
> them you need the FOXES MCP server and dashboard, which live only in
> the UI repo: clone 2026-HL-FOXES-UI and follow the setup below from
> its `foxes-reflex/` folder, opening the notebooks from there. Notebook
> 3's Part D, `list_models` and the optional `helio_foxes` sections need
> a helio-foxes 2.0.2 server (the UI repo's `main` branch), where the
> default `foxes` model is the Uncertainty checkpoint.

Jupyter notebooks that teach FOXES by calling its MCP tools directly
from Python. Parts 0 to 3 use no AI agent and no API key: each cell
calls one tool by name, the same way an agent would, and shows what
comes back as a table or an image. The optional Part 4 hands the same
tools to an AI agent (Gemini or Claude, your choice) that answers
questions in plain English. The optional Part 5 is a guided tour of
the browser dashboard instead, with almost no code.

Underneath, the MCP server runs **`helio_foxes`**, the FOXES
Python package. Notebooks 0 to 4 each end with an optional section that makes
the same call with `helio_foxes` directly and checks that both give the
same answer (setup step 5).

| Notebook | You will learn to | Time | Tools used |
|---|---|---|---|
| `00_setup_and_connect.ipynb` | Connect to the server and make a first call | 15 min | `predict_with_envelope`, `get_patch_flux_heatmap` |
| `01_first_prediction.ipynb` | Explain what FOXES predicts, and compare it with GOES | 30 min | `find_flare_events`, `predict_with_envelope` |
| `02_where_xrays_come_from.ipynb` | Find which active region produced a flare, and build your own AIA composite | 30 min | `get_patch_flux_heatmap`, `get_flux_map_overlay`, `check_harp_availability`, `get_active_region_flux`, `get_active_region_flux_curve` |
| `03_accuracy_and_trust.ipynb` | Check accuracy by flare class, judge how far to trust the split by region, and compare models' uncertainty | 20 min (+10 for optional Part D) | `query_predictions`, `get_active_region_flux`, `list_models` |
| `04_ask_in_plain_english.ipynb` (optional) | Ask questions in English and watch an AI agent choose the tools | 20 min | any, chosen by the agent (needs a Gemini or Claude API key) |
| `05_explore_the_website.ipynb` (optional) | Find the same data in the browser dashboard, no Python | 30 min | none (it's a tour of every panel on `/demo`) |

Parts 0 to 3 cover all nine FOXES MCP tools in about 1.5 hours.

**Prefer one file?** `FOXES_Agent_and_MCP_Usage_Tutorials.ipynb` holds
all six parts in order, with the same content. Use either the single
notebook or the separate ones, not both.

## Setup

You need Python 3.13 or newer and [`uv`](https://docs.astral.sh/uv/).
All commands below run from the `foxes-reflex/` folder.

### 1. Install

```bash
uv sync
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Then set `FOXES_JSOC_EMAIL` to an email address registered with JSOC
(free, at <http://jsoc.stanford.edu/ajax/register_email.html>). The
workshop flares are already cached and don't need it, but any other
timestamp downloads fresh images from JSOC and fails without it.

**Optional, for Part 4 only:** add an API key to the same file:
`GEMINI_API_KEY=...` (free, instant signup at
[aistudio.google.com](https://aistudio.google.com), click "Get API
key") or `ANTHROPIC_API_KEY=...` (from
[console.anthropic.com](https://console.anthropic.com)). Either one
works; `foxes_agent.ask()` auto-detects which you set (Gemini wins if
you set both; pass `provider="claude"` to `ask()` to force Claude
instead). Questions are billed by
whichever provider you use. Without either key, Parts 0 to 3 and
Part 5 still work.

### 3. Start the two servers

Use two separate terminals and leave both running:

```bash
# Terminal 1: the MCP server the notebooks call (port 8123)
uv run foxes mcp --transport http --port 8123

# Terminal 2: the dashboard, which serves the images (port 8000)
uv run reflex run
```

The MCP server is ready when it prints `Uvicorn running on
http://0.0.0.0:8123`.

### 4. Open the notebooks
In a third terminal:

```bash
uv run --with jupyterlab jupyter lab tutorials/
```

Start with `00_setup_and_connect.ipynb`, or open
`FOXES_Agent_and_MCP_Usage_Tutorials.ipynb` to do everything in one
notebook.

### 5. Optional: the FOXES checkpoints, for the `helio_foxes` sections

The optional "with helio_foxes" sections load the FOXES checkpoints and
saved observations from the CORE repository. Clone it next to this
repository and download its large files:

```bash
# From the folder that contains this repository
git clone https://github.com/FrontierDevelopmentLab/2026-HL-FOXES-CORE.git
cd 2026-HL-FOXES-CORE
git lfs pull
```

If you cloned it somewhere else, set `FOXES_CORE_DIR` to its path
before starting Jupyter. Running the notebooks from inside the CORE
repository instead? Then CORE is already here: run `git lfs pull` at
its root. Notebook 0 shows whether every file is ready.
Without it, skip those sections: nothing else depends on them.

## Good to know

- **Use the workshop flares.** The four timestamps in
  `WORKSHOP_FLARES` (in `foxes_tutorial.py`) are already cached, so
  every call returns in under a second. Any other timestamp runs a
  live JSOC download plus model inference, which takes from about 30
  seconds to a few minutes.
- **The first prediction is slow.** It loads the model into memory,
  which takes up to a minute. `00_setup_and_connect.ipynb` does this
  for you.
- **Always pass `cadence_seconds` to `get_active_region_flux_curve`.**
  Without it the tool can choose up to 200 samples, and the uncached
  ones can take over an hour in total. The work also keeps running on
  the server after the notebook gives up.
- **`query_predictions` returns at most 1000 rows per call.** Use the
  `cached_predictions` helper, which pages through all of them.

## Troubleshooting

| Message | Fix |
|---|---|
| `Could not reach the FOXES MCP server` | Start terminal 1 (step 3). |
| `Could not load http://localhost:8000/...` | Start terminal 2 (step 3). |
| `... FOXES_JSOC_EMAIL ...` | Set it in `.env` (step 2), then restart terminal 1. |
| A call runs for minutes | The timestamp isn't cached. Wait, or use a workshop flare. |
| `... not found. Clone 2026-HL-FOXES-CORE ...` or `... is a Git LFS pointer ...` | Only the optional `helio_foxes` sections need it: see step 5. |

## For instructors

**Before the workshop:**

- Run notebooks 0 to 4 once on the machine you will use (in
  JupyterLab: Run > Run All Cells). That loads the model and confirms
  that the cache and images work. Notebook 5 has no tool calls to warm
  up; just confirm the dashboard (Terminal 2) is reachable.
- If you change `WORKSHOP_FLARES`, the new timestamps must be cached
  before the session. Running the notebooks once does that.
- Notebook 3, Part C uses Aatiya's per-region flare catalog, included as
  `Utilities/flare_catalog_abcmx_full.csv` alongside these notebooks (about 27 MB), and
  reads it automatically. The scripts that built it (on the DGX) are on
  the `aatiya` branch of the CORE repo. If the file is missing, Part C is
  skipped and everything else still runs.

**One server for the whole room:** participants can point their
notebooks at a shared server instead of running their own:

```bash
export FOXES_TUTORIAL_MCP_URL=http://<server-host>:8123/mcp/
```

On the server, set `FOXES_WEB_BASE_URL=http://<server-host>:8000`
before starting it. Otherwise the image links point at `localhost`,
which means each participant's own laptop. The server has no
authentication, so only run it on a trusted network.

**What to expect from the data** (checked 2026-10-30 against the
current cache):

- X3.9 flare at 2024-05-10T06:54: FOXES predicts X2.2, a bit over half
  the GOES value. About 99% of the flux falls inside region boxes,
  most of it in the AR13664/AR13668 box.
- Median ratio of FOXES to GOES across about 31,600 cached predictions:
  B 1.00, C 0.98, M 1.10, X 0.99 (only 19 X flares).
- Share of flux inside any region box: 82 to 97% for the three big
  workshop flares, 18% for the C8.1 flare.
