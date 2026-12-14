# MCP Server

`helio_foxes.mcp` serves FOXES over the
[Model Context Protocol](https://modelcontextprotocol.io), so an AI assistant
(Claude Code, or any MCP client) can make predictions, see which active
regions the flux comes from, find flares, and draw flux maps and light curves.

The server is a thin layer over the Python API, with one tool per piece of
it. For the same time, model, and HARP box expansion, a tool and a notebook
report the same numbers.

## Quick Start

No Python needed: one command installs everything, adds the server to the MCP
clients you have (Claude Code, Codex, Gemini CLI, Cursor, VS Code; see
[Connect a Client](#connect-a-client)), and starts it. On macOS or Linux:

```bash
curl -LsSf https://raw.githubusercontent.com/griffin-goodwin/FOXES/main/scripts/run_foxes_mcp.sh | bash
```

On Windows, install `helio-foxes` yourself and [run it](#run-it).

The script installs [uv](https://docs.astral.sh/uv/), which installs
`helio-foxes`, then asks two things:

- **Your [JSOC email](http://jsoc.stanford.edu/ajax/register_email.html)**,
  needed to download data (set `JSOC_EMAIL` to skip the question).
- **Where to install.** If you have conda, it asks for the name of a conda
  environment to create (default `helio-foxes`) and installs FOXES there, so
  you can also `conda activate helio-foxes` and use FOXES from Python or
  Jupyter. If you don't, it offers to install
  [Miniforge](https://conda-forge.org/download/) (conda, in `~/miniforge3`)
  first. Answer `none` (or no) and uv keeps its own Python and `helio-foxes` in
  its cache instead, so nothing else on your machine changes. Naming an
  environment you already have asks before installing in it.

It then serves `http://127.0.0.1:8123/mcp/`; press Ctrl-C to stop it. The
first run downloads about 1 GB on macOS (several GB on Linux, where PyTorch
brings CUDA) and takes several minutes. Run the same command again to start
the server again: it remembers where you installed, so later runs start in
seconds without asking. If the `helio-foxes` it finds is too old to include
the server, it says so and stops.

To install from somewhere other than PyPI, set `FOXES_SOURCE` to a folder
(such as a copy of this repository) or a git URL. `FOXES_CONDA_ENV` names the
conda environment ahead of time (or `none` for uv's cache), and the script
remembers it; `FOXES_PORT` and `FOXES_PYTHON` change the port and the Python
version of a new environment (default 3.12). From a copy of the repository,
`bash scripts/run_foxes_mcp.sh` does the same.

## Run It

If you have installed `helio-foxes` yourself, the server comes with it; no
extra install is needed.

```bash
export JSOC_EMAIL=you@example.com   # registered at jsoc.stanford.edu
helio-foxes-mcp
```

That serves MCP at `http://127.0.0.1:8123/mcp/`, plus the PNGs the plot
tools link to, on the same port. `python -m helio_foxes.mcp` does the same.
Options:

- `--port 8123` and `--host 127.0.0.1`. Use `--host 0.0.0.0` to accept
  connections from other machines.
- `--path /mcp/`, the MCP endpoint.
- `--transport stdio` for clients that start the server themselves. Image
  links don't work in this mode, because nothing serves them.
- `--register` adds the server to your MCP clients and exits; see below.

## Connect a Client

The quick-start scripts do this for you (set `FOXES_REGISTER=0` to stop
them). To do it yourself:

```bash
helio-foxes-mcp --register   # Add --port if you serve on another port.
```

It adds a server named `foxes` to every MCP client it finds: Claude Code and
Codex through their own `mcp add` commands (Codex's config at
`~/.codex/config.toml` if only its app or IDE extension is installed), and
Gemini CLI, Cursor and VS Code by adding it to their config files. A client
that already has a `foxes` server keeps it, and a config file it can't read
(VS Code allows comments in its) is left alone, with a note to add the server
by hand. Restart a client, or start a new session in it, to see the tools.

By hand, the server is a streamable-HTTP MCP server at
`http://127.0.0.1:8123/mcp/`:

| Client | How to add it |
| --- | --- |
| Claude Code | `claude mcp add --scope user --transport http foxes http://127.0.0.1:8123/mcp/` |
| Codex | `codex mcp add foxes --url http://127.0.0.1:8123/mcp/` |
| Gemini CLI | `gemini mcp add --scope user --transport http foxes http://127.0.0.1:8123/mcp/` |
| Cursor | In `~/.cursor/mcp.json`: `{"mcpServers": {"foxes": {"url": "http://127.0.0.1:8123/mcp/"}}}` |
| VS Code | In your user `mcp.json`: `{"servers": {"foxes": {"type": "http", "url": "http://127.0.0.1:8123/mcp/"}}}` |

For one project only, Claude Code also reads the project's `.mcp.json`:
`{"mcpServers": {"foxes": {"type": "http", "url": "http://127.0.0.1:8123/mcp/"}}}`.

### ChatGPT

ChatGPT can't use a server on your computer by itself: it only connects to
MCP servers it can reach over the internet, and adding one is done by hand in
ChatGPT on the web. OpenAI offers this on Business and Enterprise/Edu plans,
where it's often limited to workspace admins
([OpenAI Help](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt)).
With Plus or Pro, use Codex, OpenAI's coding agent, instead: it uses the
server directly, and the scripts add it when Codex is installed.

To connect ChatGPT anyway:

- **OpenAI's Secure MCP Tunnel**
  ([guide](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)).
  Run OpenAI's `tunnel-client` beside the server, pointed at it, then in
  ChatGPT open **Plugins**, select **+**, then **Add custom MCP server**, and
  under **Connection** choose **Tunnel**. It needs a tunnel ID and tunnel
  permissions on your OpenAI Platform organization. Nothing on your computer
  is opened to the internet.
- **A public HTTPS address** for the server, from a tunnelling service. The
  server has no login, so anyone who finds the address can use it, including
  `save_results`, which writes files on your computer. Use it only for a
  session you're watching, and stop the tunnel afterwards.

Either way, image links still point at `localhost`, and open in your browser
because the server runs on your computer.

## Tools

| Tool | API | Returns |
| --- | --- | --- |
| `predict_flux` | {py:meth}`~helio_foxes.FOXESModel.predict` | The full-disk flux, its flare class and intervals, the GOES measurement, and every active region's flux and share |
| `plot_flux_map` | {py:meth}`~helio_foxes.Prediction.plot_flux_map`, {py:meth}`~helio_foxes.Prediction.plot_uncertainty_map` | A link to the flux (or standard-deviation) map, alone or over an AIA channel, with labelled region boxes, and the map as text art with the strongest regions outlined by letter and a key of their fluxes |
| `plot_light_curve` | {py:meth}`~helio_foxes.PredictionTimeSeries.plot_light_curves` | A link to a light curve: the strongest active regions (a panel each, or overlaid), the full disk and GOES, and by default the flux map over the AIA image at the peak |
| `find_flares` | (NOAA SWPC, through the HEK) | Flares in a time range, to pick times worth predicting |
| `save_results` | `full_disk_light_curve`, `harp_light_curves`, the plots above | CSV, JSON and PNG files in a new folder (default `~/Desktop/FOXES`) |

Every argument has a description in the tool's schema, and each tool's
description says when to use it, so a client can work out the workflow on
its own: find a flare, predict at its peak, then plot. Times are UTC in any
format {py:func}`~helio_foxes.parse_timestamp` accepts, or `"latest"` for the
newest complete AIA record. `model` is `uncertainty` (the default) or one of
the legacy deterministic models.

`predict_flux` and `find_flares` return `structured_content={"result": ...}`.
When a tool fails, `is_error` is set and the message is in `content[0].text`.
`predict_flux` also returns an envelope in `_meta`: a `validation_status`
against GOES, the strongest region, warnings (uncalibrated uncertainty, no
regions because JSOC hasn't published that far), and on failure an
`error_type`.

How `predict_flux` maps onto the API:

| Field | API |
| --- | --- |
| `total_flux` | `Prediction.total_flux` |
| `prediction_intervals` | `Prediction.prediction_intervals` |
| `flux_std` | `sqrt(sum(Prediction.flux_std_map**2))` |
| `ground_truth` | `Prediction.ground_truth` (GOES XRS-B from `SXRProcessor`) |
| `flux_map`, `flux_std_map` (with `include_flux_map`) | `Prediction.flux_map`, `Prediction.flux_std_map` |
| `harp_regions[i].total_flux`, `.flux_std` | `Prediction.harp_contributions[i]["total_flux"]`, `["flux_std"]` |
| `harp_regions[i].share_of_total_pct` | region `total_flux` / `Prediction.total_flux` |

The patch map sums to `total_flux`. HARP boxes overlap after expansion, so
region shares can add up to more than 100%. The uncertainty model's intervals
and standard deviations are model-derived and not calibrated.

The images are FOXES' own plots, called with their defaults, so a change to
`plot_flux_map`, `plot_uncertainty_map` or `plot_light_curves` shows up in
the server's images unchanged. The server only adds a title and an optional
dark theme. `plot_light_curve`'s
`snapshot_time` (`"peak"` by default, a time, or `"none"`) picks the moment
shown beside the curves, as `predict_time_series(snapshot_time=...)` does.

## Examples

Every output here is real: the server running on the workshop's prepared
observations of the X1.1 flare of 23 March 2024, with the uncertainty model.
Your assistant reads the text; the image links open in your browser.

### Questions to Ask

You don't call the tools yourself. Ask your assistant in plain English, and it
picks the tools and their arguments, often several in a row. Some questions to
start with, and the tools an assistant usually uses for them:

| Ask your assistant | Tools it uses |
| --- | --- |
| "What flares happened on 23 March 2024?" | `find_flares` |
| "What did FOXES predict at the peak of the X1.1 flare? How close was GOES?" | `predict_flux` |
| "Which active region produced most of the X-rays?" | `predict_flux` |
| "Show me where on the Sun the X-rays come from." | `plot_flux_map` |
| "Now put that over the 131 Å image." | `plot_flux_map` with `aia_wavelength=131` |
| "How sure is the model about each part of the map?" | `plot_flux_map` with `layer="uncertainty"` |
| "How did each region evolve through the flare?" | `plot_light_curve` |
| "Put all the regions on one chart instead." | `plot_light_curve` with `layout="overlay"` |
| "Compare the uncertainty model with a legacy model at the peak." | `predict_flux`, once with each `model` |
| "Save the numbers and plots for the peak to my desktop." | `save_results` |

### find_flares

```text
find_flares(start="2024-03-23T00:00:00", end="2024-03-23T04:00:00")
```

One line per flare:

```text
C8.3 peaking 2024-03-22T23:58:00 UTC (AR13615)
X1.1 peaking 2024-03-23T01:33:00 UTC (AR13614)
```

The C8.3 flare peaked just before the range but ended inside it (at 00:02),
so it's listed too. Each flare is also in `structured_content["result"]`,
ready for the next call:

```json
{
  "start_time": "2024-03-23T00:58:00",
  "peak_time": "2024-03-23T01:33:00",
  "end_time": "2024-03-23T02:21:00",
  "goes_class": "X1.1",
  "noaa_ar": 13614
}
```

### predict_flux

```text
predict_flux(timestamp="2024-03-23T01:33:00")
```

The text gives the prediction, GOES, and the strongest regions:

```text
2024-03-23T01:33:00 UTC, uncertainty: predicted 1.17e-04 W/m² (X1.1); GOES measured 1.10e-04 W/m² (X1.0)
  HARP 10973 (AR13614): 6.43e-05 W/m² (M6.4), 55.05% of the disk
  HARP 10976 (AR13615/AR13623): 4.88e-05 W/m² (M4.8), 41.71% of the disk
  HARP 10952 (AR13607/AR13613/AR13618): 1.99e-07 W/m² (B1.9), 0.17% of the disk
  HARP 10990 (AR13619/AR13625): 1.31e-07 W/m² (B1.3), 0.11% of the disk
  HARP 10987 (AR13617): 7.88e-08 W/m² (A7.8), 0.07% of the disk
```

`structured_content["result"]` has every number (trimmed here to the first
region):

```json
{
  "timestamp": "2024-03-23T01:33:00",
  "model": "uncertainty",
  "total_flux": 0.00011689269740600139,
  "goes_class": "X1.1",
  "prediction_intervals": {
    "68": [
      9.345361468149349e-05,
      0.00014620996080338955
    ],
    "95": [
      7.538586214650422e-05,
      0.00018124991038348526
    ]
  },
  "flux_std": 2.716186281759292e-05,
  "ground_truth": 0.00010974776887451299,
  "ground_truth_goes_class": "X1.0",
  "top_region": "HARP 10973 (AR13614)",
  "harp_regions": [
    {
      "harpnum": 10973,
      "noaa_ars": [
        13614
      ],
      "label": "HARP 10973 (AR13614)",
      "provisional": false,
      "total_flux": 6.434923125198111e-05,
      "flux_std": 1.519794325882063e-05,
      "goes_class": "M6.4",
      "share_of_total_pct": 55.05,
      "top_pct": 21.94,
      "left_pct": 31.13,
      "width_pct": 27.61,
      "height_pct": 16.31
    }
  ]
}
```

and `_meta` says how far to trust it:

```json
{
  "status": "success",
  "validation_status": "validated",
  "attribution_reference": "HARP 10973 (AR13614)",
  "warnings": [
    "The prediction intervals and flux_std values are model-derived and not calibrated: treat them as indicative."
  ]
}
```

### plot_flux_map

```text
plot_flux_map(timestamp="2024-03-23T01:33:00")
```

The model behind your assistant may not see images, so the flux map also
comes back as text: the 64×64 patch map with north up, denser characters for
more flux, `o` on the solar limb, and the strongest regions outlined by letter,
with a key. The two flaring regions, A and B, are the `@` cores:

```text
Per-patch flux, 2024-03-23T01:33:00 UTC, 64x64 patches (log scale, north up, denser characters = higher values; 'o' marks the solar limb; letters outline active regions)
................................................................
......................oooooooooooooooooooo......................
.................oooooooooo...:....:.oooooooooo.................
..............ooooooo.......:::-:---::.....ooooooo..............
............ooooo::........:::==::-+++=+*+.::::ooooo:...........
......:::.oooo:::::........:::.-+==*+-=*##*-----==oooo:.........
...:.:.:oooo:-::--:.....-=*@@*:=%**#++*+*+*==+**+--=oooo........
.:.::.oooo:+*#===#*AAAAAAAAAAAAAAAAAAA=+=**---:=**:-==oooo:.....
:.:-+DDDDDDDDDDD+#+A#=--=#@@@@@-:-=*=A##*-::::-::::::=:oooo.....
=+++oDoo*#*#***D**#A*+-*++#@@@@%#+-=-A:::+FFFFF..:::::.:oooo::.-
#%#ooDo##%***#+D==+A*+==++*##%#%%%#-:A::-+FFFFF...:::...:oooo=:.
%@@ooDDDDDDDDDDD:-=A-:::-+*=+*++#+*#*A:::..........:::::..ooo+--
=*ooo*+=+=*--::::::AAAAAAAAAAAAAAAAAAA++-=..........:::::::GGGGG
-=ooo:-:=++-=:::::::=*+==--:-::-:-:-*##:.................::GGGGG
=oooo:::-+---:::.:::+*+#*#*+==:=:-=-:.:..................::oooo=
:oooo-::-:+=+::--=BBBBBBBBBBBBBBB::::....................::oooo=
-oooo-=EEEEEEEEE=-B#*%##%%@%%=+-B.:...................:::::oooo=
HHHHHH=E**#****E*+B*+*@@@@@@##*-B:...................::::::oooo=
HHHHHH+E+*#*#++E-=B+++@@@@@@#*+=B.................:.-=-:::-ooo*-
-=ooo++EEEEEEEEE+=B-:=*##%%%***=B................:..:--::CCCCCC=
.::ooo--:===++=-=-B:-+**+**==+-:B................:..:::::Cooo*C+
:..oooo---:---:==-BBBBBBBBBBBBBBB...................:::::CCCCCC=
...:oooo::----:::....:.::.............................::oooo*+=:
..:..oooo:::-::....:.........................::..:.....oooo=+-..
......oooo=:.:......................................:.oooo:.-...
......::oooo.:...............................::.....oooo........
.........:oooo....................................oooo..........
...........:ooooo::.:.....................:....ooooo............
..............ooooooo:...........:.........ooooooo..............
.................oooooooooo.......:..oooooooooo.................
......................oooooooooooooooooooo......................
................................................................

A  HARP 10973 (AR13614): 6.43e-05 W/m² ± 1.5e-05 (M6.4), 55.05% of the disk
B  HARP 10976 (AR13615/AR13623): 4.88e-05 W/m² ± 2.2e-05 (M4.8), 41.71% of the disk
C  HARP 10952 (AR13607/AR13613/AR13618): 1.99e-07 W/m² ± 9.2e-08 (B1.9), 0.17% of the disk
D  HARP 10990 (AR13619/AR13625): 1.31e-07 W/m² ± 3.9e-08 (B1.3), 0.11% of the disk
E  HARP 10987 (AR13617): 7.88e-08 W/m² ± 1.4e-08 (A7.8), 0.07% of the disk
F  HARP 10991 (AR13621): 4.79e-08 W/m² ± 2.4e-08 (A4.7), 0.04% of the disk
G  HARP 10975 (AR13608): 3.08e-08 W/m² ± 9.9e-09 (A3.0), 0.03% of the disk
H  HARP 10995 (AR13620): 8.68e-09 W/m² ± 1.8e-08 (A0.8), 0.01% of the disk
   ...and 3 weaker regions (see predict_flux)
```

The last line is the link to the picture:

```text
http://localhost:8123/api/flux_map.png?timestamp=2024-03-23T01%3A33%3A00&model=uncertainty
```

With `aia_wavelength=131`, the link draws the flux map over the AIA 131 Å
image instead; the text map is the same:

```{image} _static/mcp/plot_flux_map_aia131.png
:alt: The flux map over the AIA 131 Å image, from plot_flux_map
```

### plot_light_curve

```text
plot_light_curve(start="2024-03-23T00:45:00", end="2024-03-23T02:45:00", cadence_seconds=300)
```

The text is the link, and `_meta` says what was drawn: 25 times, 12 regions,
and the snapshot at the predicted peak.

```json
{
  "start": "2024-03-23T00:45:00",
  "end": "2024-03-23T02:45:00",
  "cadence_seconds": 300,
  "point_count": 25,
  "requested_point_count": 25,
  "region_count": 12,
  "model": "uncertainty",
  "snapshot_time": "2024-03-23T01:35:00"
}
```

```{image} _static/mcp/plot_light_curve.png
:alt: Light curves of each region, with the flux map over AIA 193 Å at the peak, from plot_light_curve
```

### save_results

```text
save_results(start="2024-03-23T01:33:00")
```

```text
Saved 7 files to /Users/you/Desktop/FOXES/foxes_20240323T013300_uncertainty:
  about.json
  flux_map.csv
  flux_map.png
  flux_map_aia193.png
  flux_std_map.csv
  prediction.json
  regions.csv
```

## Saving Results

`save_results` writes a new folder under `~/Desktop/FOXES` (or
`FOXES_SAVE_DIR`, or the `directory` it's given) on the machine running the
server, and never overwrites. For one time: `prediction.json`, `regions.csv`,
`flux_map.csv` and `flux_std_map.csv` (64x64, row 0 at the south),
`flux_map.png` and `flux_map_aia193.png`. For a range: `light_curve.csv`
(`full_disk_light_curve()`), `region_light_curves.csv` (`harp_light_curves()`,
one row per region per time), `predictions.json` and `light_curve.png`. Each
folder has an `about.json` with the model, checkpoint, `helio_foxes` version
and settings.

## Image Links

The plot tools return a link (`image_url`) rather than the PNG, which would
be far too large for an LLM's context. The server draws the PNG when the link
is opened, at `/api/flux_map.png` or `/api/light_curve.png`. `/ping` answers
`ok` when the server is up.

Links start with `FOXES_MCP_BASE_URL`, which defaults to
`http://localhost:<port>`. If people open links from other machines (for
example on a workshop VM), set `FOXES_PUBLIC_BASE_URL` to the address they
can reach, such as `http://203.0.113.7:8123`. The plot tools then also return
a `browser_url`.

## Progress and Errors

The server fetches with the package's own
{py:class}`~helio_foxes.ObservationFetcher`, so progress, retries and saving
work exactly as they do in a notebook.

Slow calls send progress notifications with a message, which clients show
while the tool runs (Claude Code does; with the `fastmcp` client, pass a
`progress_handler`). They're the fetcher's `on_progress` messages:
`predict_flux` and `plot_flux_map` report each step of a new time
(downloading and processing the seven AIA channels, fetching HARP regions and
GOES), then loading and running the model. `plot_light_curve` says how many
times need downloading, then reports each time as already saved, downloaded,
or skipped. The model only sees the final result.

Downloads that can't reach JSOC (a timeout, a refused or reset connection) are
retried twice, after 5 and then 15 seconds (the fetcher's `retries`); a light
curve picks up at the time it stopped. If every try fails, the tool returns
"Couldn't reach JSOC (...) after 3 tries; it may be down or busy" with
`error_type` `upstream_unavailable` (image links answer 503). Other errors,
such as no AIA data near the requested time, aren't retried.

To go easier on JSOC, lower `FOXES_JSOC_WORKERS` (parallel downloads per time).

## Caching

Each tool call needs a fetched observation, and each image link is a separate
request, so the server keeps what it fetches. Every fetch uses
`save_dir=$HELIO_FOXES_CACHE/mcp/observations` (default
`~/.cache/helio_foxes/mcp/observations`), so observations are saved and
reused there exactly as `fetch(save_dir=...)` and `fetch_range(save_dir=...)`
do in a notebook. To fetch a time again, for example once GOES has published
it, delete its file. Predictions and the last few light curves are kept in
memory.

The first light curve over a range can take minutes, since every uncached
time is a full AIA download. Curves sample at most 200 times. Without a
cadence they use the shortest round one (12 s, 1 min, 2 min, 5 min, ... 1 day)
that gives at most 48 times, so repeated calls reuse the same cached times.

## Settings

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `JSOC_EMAIL` (or `FOXES_JSOC_EMAIL`) | none | Registered JSOC email. Without it, the server asks the user for one the first time a tool needs to download data, checks it with JSOC, and keeps it until it stops. This needs a client that speaks MCP 2026-07-28 and supports elicitation; with other clients, only cached times work |
| `FOXES_MODEL` | `uncertainty` | Default model |
| `FOXES_MODELS` | none | Extra models, as `name=/path/model.ckpt,other=/path/other.ckpt` |
| `FOXES_HARP_BBOX_EXPANSION` | `0` | `harp_bbox_expansion` for the fetcher |
| `FOXES_HARP_LIMB_HEIGHT` | `0.1` | `harp_limb_height` for the fetcher: how far, in solar radii, HARP boxes reach outward toward the limb; the default reaches the image edge at the limb |
| `FOXES_JSOC_WORKERS` | `4` | Parallel AIA downloads per time (the fetcher's `n_workers`) |
| `HELIO_FOXES_CACHE` | `~/.cache/helio_foxes` | Cache root, shared with the checkpoints |
| `FOXES_SAVE_DIR` | `~/Desktop/FOXES` | Where `save_results` writes by default |
| `FOXES_MCP_BASE_URL` | `http://localhost:<port>` | Start of image links |
| `FOXES_PUBLIC_BASE_URL` | none | Start of `browser_url` links |
