# FOXES workshop guide

This guide accompanies the combined [FOXES workshop](../FOXES_Workshop.ipynb)
and the numbered MCP tutorials (`00_setup_and_connect.ipynb` through
`05_explore_the_website.ipynb`). It includes science questions for discussion
and suggested prompts participants can bring to their own AI assistant.

## Science goals

### Operational learning goals (optional)

- Walk through the capabilities of the FOXES (`helio-foxes`) Python
  package and repository. What are the data products that FOXES
  provides, and how can they be used in your work? Discuss the
  structure of the FOXES repo and what each Python file does and how
  they can be run. Each of notebooks 0 to 4 ends with an optional
  section that calls `helio_foxes` v2 directly (`FOXESModel.predict`,
  `Prediction.plot_flux_map`, `Prediction.plot_uncertainty_map`) on a saved
  observation of the 2024-03-23 X1.1 flare. The MCP/UI backend is separate,
  so package and server results can differ.
  [`FOXES_Workshop.ipynb`](../FOXES_Workshop.ipynb) is the full package tour.
- Drive FOXES through its MCP tools from an LLM agent client. This
  covers:
  - Find events with `find_flare_events`.
  - Predict with `predict_with_envelope`, then `query_predictions`.
  - Look at the maps with `get_flux_map_overlay`,
    `get_patch_flux_heatmap`.
  - Look at the regions with `check_harp_availability`, then
    `get_active_region_flux`, then `get_active_region_flux_curve` at a
    specific cadence.
  - Participants also learn what the response envelope's fields mean
    (e.g., `validation_status`, `error_type`, etc.).
- Find and record points of failure in the FOXES outputs, method
  calls, etc.

### Science questions

Start with the first three; use the others if time allows.

1. **Workflow:** How would FOXES fit into your current workflow, and which
   outputs or methods would you use?
2. **What is missing?** What would you like added: data products, analysis
   methods, integrations, or interface features?
3. **Validation:** How should we validate the full-disk flux and regional maps?
   Could differential emission measure (DEM) reconstructions help?
4. **Independent checks:** If DEMs use the same AIA inputs, what independent
   observations could strengthen that validation?
5. **Challenging cases:** Which situations should we test most carefully:
   limb events, overlapping regions, weak emission, or strong flares?
6. **Trust:** What accuracy, uncertainty, and failure information would you
   need before using FOXES in your research?
7. **First application:** What science case would you try first, and what
   would a useful result look like?

## Suggested prompts, by module

These are written for a general-purpose AI assistant sitting alongside
the notebooks (Claude Code or Claude Desktop, Google Gemini for example), not for
Part 4's in-notebook `ask()` agent specifically (that one talks to the
FOXES MCP tools directly; these prompts are for getting unstuck,
building intuition, or going one level deeper on what a notebook just
showed). Without any extra setup, the assistant answers from the
notebook's own text and whatever it can read in the repo. If it also
has the FOXES MCP server connected as a tool, it can check these
against live data instead. Claude Code connects automatically when you
start it inside this repository (its `.mcp.json` points at the server on
port 8123), and it saves any images it fetches to
`tutorials/foxes_images/`. For other apps, see section 7.2 of
`FOXES_Workshop.ipynb`.

Each module's prompts below are taken directly from that notebook's own
"Try it" / "Check yourself" / "Troubleshooting" / "your turn" sections,
just addressed to an assistant instead of left as standalone questions.

### Module 1: Your first prediction

From the "Try it", "Step 4: your turn", and "Check yourself" sections.
Notebook 1 has also been run end to end, so most of these have a real,
computed answer below, pulled straight from its saved cell output:

1. *"Which workshop flare is the biggest? Help me find it with code
   rather than by eye."*

   Answer: filtering `find_flare_events`'s results to class X over
   2024-05-10 to 2024-05-12 turns up three X-class flares; the biggest
   is **X5.8 at 2024-05-11T01:23:00** (NOAA AR13664), not the X3.9 the
   rest of the tutorials usually reference.

2. *"Run the same predicted-vs-GOES comparison for every workshop
   flare, like Step 4 asks."*

   Answer: the real ratios (FOXES predicted flux / GOES actual flux)
   are X3.9 = 1.02 (FOXES predicted X4.0), X8.8 = 0.55 (X4.8),
   M1.8 = 0.50 (C9.3) and C8.1 = 1.09 (C8.9).

3. *"In one sentence: what goes into FOXES, and what comes out?"*

   Answer: FOXES takes multi-wavelength Extreme Ultraviolet (EUV) solar images from SDO/AIA as input and outputs full-disk soft X-ray (SXR) flux predictions, GOES flare classifications, and spatial flux attributions across individual active regions.

4. *"Which workshop flare was predicted best, and which worst?"*

   Answer: using the ratios above, **best is X3.9** (ratio 1.02, an
   almost exact match), **worst is M1.8** (ratio 0.50: FOXES predicted
   C9.3, a class too low), with X8.8 close behind (0.55).

5. *"A ratio of 0.5 and a ratio of 2.0 are equally far off, in opposite
   directions. Why is a ratio a better way to compare than a difference
   in W/m² here?"*

   Answer: reasoning question, not a computed one; see the notebook's
   own framing right before it for the expected direction of the
   answer (symmetry: a ratio treats "half" and "double" as equally
   wrong, a raw W/m² difference doesn't, since the flux scale spans
   several orders of magnitude between classes).

### Module 2: Where on the Sun do the X-rays come from?

From the "Try it" sections and "Check yourself". Two of these needed a
live tool call to answer precisely (the notebook's own worked example
uses a different timestamp than the Check-yourself question asks
about):

1. *"Which channels show the flaring region brightest? Do they match
   the hottest temperatures in this notebook's channel table?"*

   Answer: The EUV channels that show flaring regions brightest are 131 Angstrom, 94 Angstrom, and 193 Angstrom. Yes, they match directly. Flares produce hot plasma at 6 MK to over 20 MK. The channels where the flare shines brightest (131 Angstrom at ~10 MK, 94 Angstrom at ~6.3 MK, and 193 Angstrom's Fe XXIV line at ~20 MK) correspond to the highest temperature peaks in SDO/AIA's temperature response table.

2. *"In which composites does the flaring region look white (bright at
   every temperature shown), and in which does it take one color?"*

   Answer: AIA 211–193–171 Å Composite because all three channels target high-temperature flare plasma (6.3 MK, 10 MK, and 20 MK), causing strong emission across Red, Green, and Blue simultaneously.
   211 Å / 193 Å / 171 Å (Standard Corona): High flare brightness saturates and strongly responds across all three coronal channels. The Agent may also list other options with explanations.



3. *"Which region produced the X3.9 flare at 06:54 on 2024-05-10? How
   sure does the model seem, based on its share of the total?"*

   Answer: **HARP 11149 (AR13664/AR13668), at 99.4% of the total
   predicted flux** (goes_class X3.9 for that region alone), a near
   certain attribution. The notebook's `FLARE` is this same timestamp,
   so Step 4's table already shows it.

4. *"At 12:00 on 2026-02-01, which region dominates? Is it a clear
   winner, or is the flux spread across several regions?"*

   Answer: **AR14366, at 90.42%** of total flux, a clear winner; the
   next-largest contributor is only 3.24%.

5. *"Does the leading region stay the same all day, in Step 6's flux
   curve?"*

   Answer: the notebook's saved output for this step is the rendered
   chart image itself (21 regions tracked, 7 sample points), with no
   separate text summary; this one needs a look at the actual plot,
   not just the saved metadata.

### Module 3: How accurate is FOXES, and how far can we trust the region split?

From "What to look for" and the group "Discussion" questions, using
the notebook's real 32,163-row accuracy table:

1. *"Is the median ratio close to 1 for every flare class in this
   notebook's accuracy table?"*

   Answer: close, but not uniform. Real medians: **B = 1.00, C = 0.98,
   M = 1.10, X = 0.91** (sample sizes 9,626 / 21,632 / 376 / 29
   respectively).

2. *"The X3.9 flare in notebook 1 had a ratio of 1.02. Is that typical
   for X flares here, or an outlier?"*

   Answer: typical. The X-class median here is 0.91 (n=29), and 1.02 is
   only a little above it, well within normal X-class scatter. With
   only 29 X flares, though, the median itself is uncertain.

3. *"Two HARP boxes can overlap. What happens to the flux in the
   overlap?"*

   Answer: discussion question (Part B, item 1); the notebook gives a
   hint, not a computed answer: shares can add up to slightly more than
   100% when this happens.

4. *"On the C8.1 day, most flux is outside every region box. What could
   that flux be?"*

   Answer: the real number is **21.4%** of total flux falls inside any
   tracked region box on that C8.1 day (vs. 99.9% for X3.9, 100.0% for
   X8.8, 95.5% for M1.8; checked 2026-11-14 against `workshop.db`);
   what the remaining ~79% represents is the
   open discussion question, not something the notebook answers
   directly.

### Module 4 (optional): ask FOXES in plain English

The notebook has actually been run end to end, so most prompts below
have a real response attached: what tools the agent called, the key
numbers it came back with, and the token cost. These are Gemini's real
answers, not a preview of what should happen; a Claude run could
differ. They were recorded on 2026-10-30, before helio-foxes 2.0.3's
retrained default model, so today's numbers differ: the X3.9 flare,
for example, now comes out as X3.4 rather than X2.2, and the `complex`
model mentioned below is no longer offered.

The "Some ideas" prompts from Step 3 are meant to be typed straight
into `ask()`, not asked of a separate assistant:

1. *"Compare the FOXES prediction with GOES for every workshop flare."*

   Answer: Called `predict_with_envelope` on all four workshop flares
   (8 s, about 29,000 tokens). Returned a table matching FOXES against
   GOES for each: X2.2/X3.9, X8.9/X8.8, M1.6/M1.8, C8.5/C8.1.

2. *"Which region produced the flux at 2024-05-11T06:54:00?"* (typed
   with a typo in the notebook as `2024-05T11T06:54:00`)

   Answer: The agent read the malformed timestamp as
   `2024-05-10T06:54:00` (the cached X3.9 flare) and called
   `get_active_region_flux`: HARP 11149 (AR13664/AR13668) at 97.47% of
   total flux (8 s, about 15,000 tokens).

3. *"Plot the per-region flux curve for 2026-02-02 from 00:00 to 21:00
   UTC."* (run with ", in 2 hour cadence" appended and
   `image_width=1000`)

   Answer: Plotted 11 points across 17 tracked regions (15 s, about
   11,000 tokens).

The notebook's own "Example Prompts to try with the Agent" list, one
per MCP tool plus two harder multi-step ones, also meant for `ask()`.
Some of the ten have been run so far:

1. *"What was the largest flare on 2024-10-03, and which NOAA active
   region produced it?"*

   Answer: Called `find_flare_events`, then `predict_with_envelope`
   and `get_active_region_flux` (17 s, about 29,000 tokens). Reported
   NOAA AR 13842, X8.9 predicted vs. X8.8 actual, HARP 11930 at 90.31%
   of flux. It called the flare "X9.0" (NOAA's listed class) and
   explained that GOES-18 measured X8.8, so the two numbers no longer
   look contradictory.

2. *"Predict the soft X-ray flux at 2024-05-10T06:54:00 and tell me how
   confident FOXES is in that prediction."*

   Answer: Called `list_models`, then `predict_with_envelope` with the
   default model and with `complex` (43 s, about 212,000 tokens).
   Reported X2.2 (default, no interval) and X2.4 (`complex`) vs. X3.9
   actual, with `complex`'s 68% interval 1.89e-4 to 3.12e-4 W/m² and
   95% interval 1.48e-4 to 3.97e-4 W/m², noted GOES falls inside the
   95% interval, and passed on the warning that the uncertainty is not
   yet calibrated.

3. *"Show me the predicted flux heatmap for that same timestamp."*

   Answer: not yet run as its own prompt.

4. *"Now overlay that prediction on the 131 Angstrom AIA image."*

   Answer: not yet run as its own prompt.

5. *"Is HARP region data available for 2026-02-01T12:00:00?"*

   Answer: Yes, HARP region data is fully available for 2026-02-01T12:00:00 (JSOC's published sweep extends through 2026-09-25T00:00:00). At this timestamp, 18 HARP active regions were tracked on the solar disk.

6. *"Which active region produced most of the flux during the M1.8
   event on 2026-02-01 at noon, and what share of the total did it
   account for?"*

   Answer: Active region NOAA AR 14366 (HARP 14355) produced almost all of the SXR flux during the flare event on 2026-02-01 at noon, accounting for 90.42% of the total predicted full-disk SXR flux (direct `get_active_region_flux` result, as in notebook 2, Step 5).

7. *"Plot the per-region flux curve for every tracked region between
   2023-08-05 and 2023-08-06, using a 3-hour cadence.".*

   Answer: The agent used the requested 3-hour cadence (10,800 s):
   9 sample points across 16 tracked regions (113 s, about 12,000
   tokens).

8. *"How many predictions are cached for August 5th, 2023, and what's
   the median ratio of predicted to actual flux for C-class flares?"*

   Answer: **This one is the important result to know about.** It took
   three `query_predictions` calls (500 + 500 + 175 rows) to page
   through the day, and cost **about 736,000 tokens and 69 seconds**
   (547 cached predictions, 474 of them C-class, median ratio 0.98).
   That's roughly 25 to 70 times the "roughly 10,000 to 30,000 tokens"
   the README and this notebook's own intro quote for a typical
   question. Querying a dense day's worth of raw rows and asking the
   model to compute a median from them directly is expensive in a way
   a single prediction or region lookup isn't; worth a real callout at
   the workshop, not just a documented default.

9. *"What's the biggest X-class flare you have on record, and how far
   off was the prediction at its peak?"*

   Answer: One `predict_with_envelope` call (6 s, about 15,000
   tokens). Answered X8.8 on 2024-10-03 (predicted X8.9), over by only
   1.4%.

10. *"Find a 5-day window with continuous prediction coverage that
    includes at least one X-class flare, and tell me the date range."*

    Answer: the agent proposed May 8 to 13, 2024, which contains many X-class flares. **Check its claim, though:** it said the window has "continuous prediction coverage", but its own `query_predictions` call found only 4 cached predictions in May 2024. A good example of an agent answer to verify with a direct call.

    | Date & Peak Time (UTC) | GOES Class | Active Region |
    |---|---|---|
    | 2024-05-08 01:41 | X1.0 | NOAA 13663 |
    | 2024-05-08 05:09 | X1.0 | NOAA 13664 |
    | 2024-05-08 21:40 | X9.0 | Unassigned |
    | 2024-05-09 09:13 | X2.2 | NOAA 13664 |
    | 2024-05-09 17:44 | X1.1 | NOAA 13664 |
    | 2024-05-10 06:54 | X3.9 | NOAA 13664 |
    | 2024-05-11 01:23 | X5.8 | NOAA 13664 |
    | 2024-05-11 11:44 | X1.5 | NOAA 13664 |
    | 2024-05-12 16:26 | X1.0 | NOAA 13664 |

And from "Check yourself", for a separate assistant reviewing what the
agent did:

1. *"For this question, which tools did the agent call? Are they the
   ones I would have chosen in Parts 1 to 3?"*

   Answer: Read the `->` lines `ask()` prints: each one is a tool call,
   with its arguments, in the order the agent made them. Compare them
   with the by-hand route: `predict_with_envelope` for a prediction
   (Part 1), `get_active_region_flux` for which region (Part 2), and
   `find_flare_events` first, then its peak time, for a flare search
   (Part 1). For example 9 above ("the biggest X-class flare on
   record"), the agent made one `predict_with_envelope` call. That is
   the right tool, but it skipped `find_flare_events`: it went straight
   to the cached X8.8 flare listed in its own instructions, so it never
   actually searched the record.

2. *"Can you check this agent answer against a direct
   `predict_with_envelope` call and tell me if it matches?"*

   Answer: For example 9, run
   `data(await call("predict_with_envelope", timestamp="2024-10-03T12:18:00"))`.
   It matches: FOXES 8.9327e-4 W/m^2 (X8.9) against GOES 8.8060e-4 W/m^2
   (X8.8), so the prediction is 1.4% above GOES. The agent's "over by
   only 1.4%" is right.

### Module 5 (optional): explore the FOXES website

From "Check yourself":

1. *"Starting from the flare list, can I reach a flare's region
   attribution table without typing a timestamp? Walk me through it."*

   Answer: Yes. The flare list is on by default and lists the flares in
   whatever window the chart is showing. Click a flare's row to open
   its action panel, then click **Run Exact-Time Prediction** (the
   peak minute; may trigger a live download) or **Inspect Nearest
   Frame** (the closest flux map already loaded; instant). The page
   moves to that time, and the Active-Region Flux Attribution table
   updates by itself, because it always follows the page's current
   time. One catch: Inspect Nearest Frame only works if a map near
   that flare is already loaded; otherwise it says "No cached or local
   flux map near this flare." Use Run Exact-Time Prediction, or click
   **Load Flux Maps in View** first.

2. *"If the Sun image looked wrong, which panel would I check first:
   Display Settings, or the query toolbar? Why?"*

   Answer: It depends on how it looks wrong. First check whether the
   timestamp chip on the image matches the time selected on the chart.
   If the moment is right but the look is wrong (odd colours, no
   heatmap or region boxes, a faint image), check **Display Settings**:
   it controls the AIA channel, colour scheme, the Flux Heatmap switch,
   Region boxes and the two opacity sliders, and is the usual cause. If
   it shows the wrong moment, check the **query toolbar**: every panel
   shows the toolbar's time, so the image can only be as right as the
   time chosen there.

3. *"Does the dashboard remember my light/dark theme choice after a
   reload?"*

   Answer: Partly. Reloading in the same tab remembers it fully. In a
   new tab or window, the page colours keep your choice, but the theme
   toggle highlights **Dark** again and the dark-mode-only topology
   background comes back on. The page colours are saved in the
   browser, while the toggle state, the chart theme and the background
   follow the dashboard's per-session server state, which starts as
   dark in every new session. This is a known bug, not intended
behavior.
