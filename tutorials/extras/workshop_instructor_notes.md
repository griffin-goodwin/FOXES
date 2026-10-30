# FOXES workshop preparation

[FOXES_Workshop.ipynb](../FOXES_Workshop.ipynb), draft **v0.1.0**, is the single
90-minute workshop notebook. Its order is **package functionality and API recipes
→ original MCP tool-listing step → Alison's original agent chapter → Alison's
illustrated website chapter → science questions**. Her full explanations,
questions, saved replies, returned images, and nine UI screenshots are included.
The version is recorded in the notebook title and metadata.

## Session plan

I would run this as one investigation of one event, followed by short interface
exercises. Compare the original FOXES checkpoint and the two experimental Gaussian variants on one observation, then use one selected
model for the full series. Participants leave with a model comparison, regional
fluxes, one-minute curves, exported files, and a concrete science question.

| Minutes | Lead with | Participant action |
|---|---|---|
| 0–8 | Paper motivation and inputs | Explain full-disk versus regional information; load the observation and seven AIA channels |
| 8–23 | Experimental model and alternatives | Lead with Complex Gaussian, emphasize its experimental status, and show how to select deterministic FOXES |
| 23–35 | Spatial attribution | Identify a leading region, compare AIA and flux views, inspect variance attribution |
| 35–50 | Evolution through the event | Run all 121 one-minute observations with the selected model; change regions and display settings |
| 50–60 | Use the results in your own work | Save/reload an observation, export tables/plots, load a processed array and NPY file |
| 60–65 | Live processing | Instructor demonstrates one timestamp or the short streaming range; explain source switches and resumable saving |
| 65–67 | MCP introduction | List the available tools; explain the current package/UI/MCP disconnect and ongoing integration |
| 67–75 | Agents | Choose provider; run a search and follow-up; inspect answers and choose another prompt |
| 75–80 | UI | Fetch one timestamp, switch channel/select a region, inspect a prepared range |
| 80–90 | Science questions | Discuss workflow fit, requested additions, and validation, including DEMs |

### How I would teach it

- Start by asking participants to name one workflow they might use FOXES in.
  Return to that use case at the end.
- Run sections 1–4 in order. Stop at the visible outputs rather than narrating
  every keyword. Ask pairs to explain one model difference and one regional
  curve; a single event is not a model-quality ranking.
- Open with the short, cited paper background and distinguish the paper's
  deterministic model from the newer package examples. The main demonstration
  uses `MODEL_NAME = "Complex Gaussian (experimental)"` for maps, uncertainty,
  and the full one-minute series. Emphasize that its prediction quality, spatial
  maps, and uncertainty calibration remain under evaluation.
- For deterministic output, change the single setting to
  `MODEL_NAME = "FOXES (paper)"` and rerun the model/analysis cells. The uncertainty
  example then skips cleanly, and the series has no Gaussian bands.
- Use the scalar comparison to explain model selection and uncertainty fields.
  The local/global attention ablation checkpoints and five-way map grid were
  removed. Spatial attribution uses the selected model. The paper's reported
  evaluation score must not be presented as validation of the Gaussian variants.
- Use the live cells as instructor demonstrations. With a slow network, show
  the code and continue with the saved results; do not use class time installing
  packages or waiting for every laptop to download the same frames.
- Keep live agent work to the original search, its follow-up, and one participant
  choice. Alison's complete agent chapter and saved examples stay in the notebook
  for exploration; the original 20-minute estimate describes the full chapter.
  Let participants choose Gemini or Claude with the client already configured.
  Use the original Check-yourself prompts to inspect agent answers against tool
  traces rather than presenting recorded answers as verified conclusions.
- Spend five minutes presenting the UI: open the Demo page, fetch a prepared
  timestamp, select a region, and change its display settings. Alison's complete
  panel descriptions and nine screenshots remain available for participants.
  The original 30-minute estimate describes that full guided tour.
- All API recipes are in the opening package portion, next to the relevant
  examples: custom regions beside attribution, prediction reuse/plot controls
  beside curves, FITS beside local inputs, and independent fetchers beside live
  downloading. Give each pair a relevant recipe without narrating every keyword.
- After the package, show only MCP tool discovery from the original setup
  notebook. Jump directly to agents, then the website. The original MCP science
  exercises are already covered by the package portion.
- Prioritize the first three science questions. Collect the remaining workflow,
  validation, and feature requests in writing if the discussion runs long.

The notebook's default saved-data path includes the model comparison, Gaussian
uncertainty, the full one-minute series, file round trips, and the offline custom
region/window recipes. Network/FITS/agent switches are off. All code is visible;
optional paths remain executable in this same notebook. When working offline,
run the package portion and read the retained source outputs in the later
chapters. Running disabled live cells clears their displayed historical outputs
in Jupyter; keep an unexecuted copy if relying on the recorded responses.

## Package setup

Installation, asset downloads, server startup, and API-key configuration happen
before the 90 minutes. The notebook now starts with the Conda environment,
editable install, Git LFS download, kernel registration, and Jupyter launch
commands, followed by optional MCP/agent dependencies. Follow the CORE checkout's
[environment setup](../../docs/workflows.md#2-create-an-environment), then restart
the notebook kernel. Check the printed import path and model selector.

Fetch these three existing checkpoint files with Git LFS:

| Notebook name | Path under `forecasting/trained_weights_and_normalization/` |
|---|---|
| Complex Gaussian (experimental) — default | `updated_architecture_checkpoints/ComplexModel.ckpt` |
| FOXES (paper) — deterministic alternative | `inverted-attention-mask.ckpt` |
| Lighter Gaussian (experimental) | `updated_architecture_checkpoints/SlightlyLighterModel.ckpt` |

Reuse these files; no copies are needed in the demo directory. The notebook
keeps only the selected predictor plus one comparison model loaded at a time.
Its `predictions` dictionary retains returned maps and metadata, not three models.

The 121 observation archives in `tutorials/extras/heliofoxes_demo/saved_observations/`
cover March 23, 2024, 00:45–02:45 UTC at one-minute cadence. All are used, without
subsampling. Rehearse the full selected-model series on a representative laptop.
`DEVICE` can select `auto`, `cpu`, `cuda`, or `mps`.

The main saved observation and retained snapshot are **March 23, 2024,
01:15:00 UTC**. The optional live range is 01:14–01:16 UTC around that same time.

The newer Gaussian checkpoints are not yet validated for prediction quality,
spatial maps, or uncertainty calibration. Model intervals and patch/regional
variance attribution are demonstrations of available outputs, not established
calibrated local error bars. Do not treat differences between the five example
predictions as evidence that one model is generally superior.

### Data and live modes

- `Observation.load` / `load_observations` use prepared data without network access.
- `RUN_LIVE_SINGLE` calls `fetch_observation` for one timestamp.
- `RUN_LIVE_DEMO` streams three one-minute observations directly into prediction.
  `save_dir=None` ensures a fresh download. AIA uses a bulk range query; HARP
  and GOES enrichment are per timestamp. This is live processing of published
  data, without a promise of zero publication lag or a fixed processing latency.
- The save/resume example uses `save_dir=SAVED_DIR`, `overwrite=False`. The full
  supplied range must be present: it reads the first cached observation without
  a data query. Missing times in a partially saved range would be downloaded.
  To demonstrate saving new downloads, use a separate output directory; never
  overwrite the supplied observation assets during class.
- `RUN_FITS_DEMO` requires seven participant-supplied FITS files and matching
  observation time. An extra AIA normalization artifact is applied only if
  required by the selected checkpoint, once in the processor or predictor.
- `RUN_COMPONENT_DEMO` demonstrates independent AIA/HARP/GOES fetching and a
  supplementary-only observation. It requires live access and a JSOC email.

Set `JSOC_EMAIL` or the `FOXES_JSOC_EMAIL` environment variable for live JSOC work.
Use a short prepared range before changing to a recent published time.

Exports go to the ignored `foxes_outputs/workshop/` directory: a complete
observation NPZ, a processed NPY array, model/full-disk/HARP CSVs, and a PNG.
Rerunning the export cells replaces these named demonstration outputs.

## MCP and dashboard setup

The server and dashboard live in the separate `2026-HL-FOXES-UI` checkout, under
`foxes-reflex/`. Follow that checkout's setup instructions. Run those services in
their own environment; participants only need a client connection. The package
workshop does not require combining the CORE and UI environments.

Section 6 includes the original imports, step-1 explanation, tool-listing
cell and output, and source tool overview from `00_setup_and_connect.ipynb`.
`RUN_MCP_DISCOVERY=True` executes those calls against `MCP_URL` using the original
`foxes_tutorial.list_tools` helper. No model-provider API key is needed.
The later setup warm-up and image checks are outside the selected step.

Section 7 includes every nonempty cell from Alison's original
`04_ask_in_plain_english.ipynb`: explanations, search/follow-up examples, all
additional prompts, 42 saved outputs, complete agent replies, returned images,
and Check-yourself questions. The saved responses are records of past agent
runs and may contain mistakes. Verify claims against the visible tool traces.

`RUN_AGENT_DEMO=False` leaves live questions off. The original question code is
preserved inside a conditional guard. A thin import adapter supplies the selected
provider and direct-call helpers; it does not replace the agent implementation.
To run live, install the dependencies in the notebook's environment:

```bash
python -m pip install google-adk fastmcp python-dotenv tqdm litellm
```

Set `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` in the notebook process's environment
or this CORE checkout's `.env`. The helper auto-selects Gemini when both are set;
`ask(..., provider="claude")` explicitly selects Claude. Live questions use the
selected provider's API. Configure an available model through `GEMINI_MODEL` or
`CLAUDE_MODEL` if the helper's defaults are unsuitable for your account.

Set `AGENT_PROVIDER` to `gemini`, `claude`, or `None` for automatic key detection.
`AGENT_MODEL` optionally overrides the chosen provider's model. Choose an explicit
provider when overriding the model. `AGENT_MCP_URL` reuses the discovery section's
`MCP_URL` by default. Enable `RUN_AGENT_DEMO` when ready.
Restart the kernel after changing provider model settings so the helper reloads
them. Changing provider within a running session requires `new_conversation()`
before the next `ask(..., provider=...)` call.

The section imports the existing `tutorials/extras/foxes_agent.py` helper, including
when the notebook is launched from the repository root. The original `ask()`
question cells are retained; an import adapter supplies `AGENT_PROVIDER`. Restart the kernel
before changing the server URL after the helper has already been imported.

Run the first search and follow-up in order; the follow-up uses the existing
conversation. Later source examples use `new_conversation()` where specified.
Rehearse the questions you select and prepare their timestamps, including
HARP/GOES enrichment:

- `2024-06-10T11:08:00` for the first two examples.
- `2024-05-10T06:54:00` for the third example and dashboard exercise.
- `2026-02-02T00:00:00`–`2026-02-02T20:00:00`, every two hours, if demonstrating
  the region-curve prompt.

Check which tools the actual workshop deployment exposes before class. Alison's
original example list covers event search, prediction, raw heatmaps, overlays,
attribution, HARP availability, regional curves, and cached queries. Recorded
availability and coverage answers are historical examples, not current-state
claims. The full chapter includes additional dates: prepare any you plan to run,
rather than executing every historical example during the short presentation.

A cached prediction can still trigger supplementary lookups if enrichment is
incomplete. The [setup tutorial](00_setup_and_connect.ipynb) covers direct Python
tool calls; the combined notebook keeps that client setup out of the main flow.

Set the dashboard URL in the notebook or in the environment that starts Jupyter:

```bash
export FOXES_TUTORIAL_WEB_URL=http://<server-host>:3000
```

For MCP image links, the server's `FOXES_WEB_BASE_URL` must point to its reachable
dashboard backend (normally port 8000). The browser frontend normally uses port
3000. Section 8 retains every nonempty cell from the original website notebook,
including its full panel guide and nine embedded screenshots. `RUN_UI_DEMO=True`
runs the original connection check, adapted to `FOXES_TUTORIAL_WEB_URL`. Its
recorded link remains visible when the notebook is first opened. The original
screenshots and examples show their historical timestamps and server results.

Use a shared, prepared server for the room if available. Provide a cached
timestamp and a short cached range for UI exploration, and rehearse the dashboard
exercise on that deployment. Avoid launching a roomful of uncached time-range
predictions during the short demonstration.

The existing [agent notebook](04_ask_in_plain_english.ipynb) remains the reference
for setting up its in-notebook agent.

## Work in progress note

The notebook places this note immediately before the MCP and dashboard sections:

> **Integration in progress:** The package and UI/MCP currently use separate
> backends. We are merging them; model outputs and available features can differ.

Backend migration is deferred. The workshop does not claim numerical parity
between a package checkpoint and the separate server implementation. Use the
package section to teach the data products and the final sections to demonstrate
tool access and interactive exploration.

## Which source sections are combined

| Source | Role in the combined notebook |
|---|---|
| Package demo (`heliofoxes_demo/heliofoxes.ipynb`) | Opening functionality walkthrough, original model plus two experimental Gaussian variants, and complete API workflows |
| MCP section 0, step 1 (`00_setup_and_connect.ipynb`) | Section 6: list the server's tools and explain that package integration is in progress |
| Agent section 4 (`04_ask_in_plain_english.ipynb`) | Section 7: all 20 nonempty original cells, with original questions, complete saved replies/tool traces/images, plus live controls |
| Website section 5 (`05_explore_the_website.ipynb`) | Section 8: all 13 nonempty original cells and nine screenshots; use the short presenter route during the session |
| MCP science sections 1–3 | Kept as references; their prediction/map/curve exercises are not repeated after the package demo |

Section 9 contains the science questions. There is no API appendix after the
website: all package functionality and recipes come first.

## API coverage

This map follows the current `helio_foxes.__all__` exports and public methods in
[`helio_foxes/api.py`](../../helio_foxes/api.py). Constructors and returned data types
are included. The main route demonstrates complete offline workflows; recipes
cover paths requiring user data or live sources.

| Export | Where it is shown |
|---|---|
| `Observation` | Load an archive; `from_array`, `from_npy`, `save`, `load`; explicit construction in the custom-geometry recipe |
| `ObservationMetadata` | Timestamp/channel/crop metadata; explicit construction in the custom-geometry recipe |
| `ObservationProcessor` | Configured sources and geometry; `fetch_observation`, `iter_observations`, per-call switches, saving/resuming |
| `AIAProcessor` | `process_files` in the local-FITS recipe; `fetch_date` in the independent-source recipe |
| `HARPProcessor` | Independent `fetch_date`, crop projection, and box expansion in the independent-source recipe |
| `SXRProcessor` | Independent `fetch_date`, tolerance, and satellite selection in the independent-source recipe |
| `Predictor` | Selected reusable predictor; `predict`, `predict_series`; direct constructor with normalization in the local-FITS recipe |
| `Prediction` | Flux, map, intervals, patch/regional variance attribution, metadata, and GOES; new box sums from existing map in the prediction-reuse recipe |
| `PredictionSeries` | Full series, `to_dataframe`, `harp_light_curves`, `plot`, retained snapshot; construction from existing predictions in the prediction-reuse recipe |
| `load_model` | Original model plus two experimental checkpoint alternatives; device choice |
| `predict` | Convenience function for an observation; predictor method also shown for arrays/observations |
| `load_observations` | Full one-minute archive replay |
| `parse_timestamp` | Practical string/NumPy formats, offsets, UTC interpretation, and a rejected ambiguous date |
| `plot_flux_map` | Selected-model flux contributions (Complex Gaussian by default), HARP boxes, AIA background, explicit regions and label/color controls |
| `plot_uncertainty_map` | Gaussian patch variance attribution |

The notebook's `RUN_API_HELP` cell opens complete signatures/docstrings for any
API item. The [usage guide](../../docs/python_api.md) contains the detailed behavior
of source toggles, timestamps, crop geometry, normalization, missing values,
uncertainty, snapshots, custom axes, plot thresholds, and labels.

## Draft validation

On October 30, 2026, all 21 package code cells ran successfully with Complex
Gaussian as the default. The series used all 121 observations with verified
one-minute spacing; the four figures were inspected. The full package run took
about 93 seconds on this machine's CPU. The deterministic selection's uncertainty
branch was also checked: it skips Gaussian output without switching models.
The attention-ablation grid remains removed. These execution checks do not
establish scientific prediction quality or uncertainty calibration.

Alison's original tool-listing, agent, and website chapters and recorded outputs
are unchanged. Live downloads, FITS preprocessing, providers, and the website
need rehearsal on the actual deployment. Software execution checks do not
establish scientific prediction quality or uncertainty calibration.
