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
  they can be run.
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
has the FOXES MCP server connected as a tool (not yet set up in this
repo as of this writing; see `docs/manual-mcp-testing.md §1` for the
manual Claude Desktop config, or ask about adding a project-level
`.mcp.json` for Claude Code), it can check these against live data
instead.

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
   are X3.9 = 0.49, X8.8 = 1.00, M1.8 = 0.96, C8.1 = 1.13 (FOXES
   predicted C9.2 for that one).

3. *"In one sentence: what goes into FOXES, and what comes out?"*

   Answer: FOXES takes multi-wavelength Extreme Ultraviolet (EUV) solar images from SDO/AIA as input and outputs full-disk soft X-ray (SXR) flux predictions, GOES flare classifications, and spatial flux attributions across individual active regions.

4. *"Which workshop flare was predicted best, and which worst?"*

   Answer: using the ratios above, **best is X8.8** (ratio 1.00, an
   almost exact match), **worst is X3.9** (ratio 0.49, the most
   underpredicted of the four).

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

   Answer: **HARP 11149 (AR13664/AR13668), at 96.1% of the total
   predicted flux** (goes_class X1.8 for that region alone). Note the
   notebook's own worked `FLARE` example earlier in this notebook
   actually uses `2024-05-10T08:54:00`, not `06:54:00` (where the same
   region is 78.44%), so this Check-yourself question genuinely needs
   a fresh call, not just reading back Step 1's output.

4. *"At 12:00 on 2026-02-01, which region dominates? Is it a clear
   winner, or is the flux spread across several regions?"*

   Answer: **AR14366, at 91.93%** of total flux, a clear winner; the
   next-largest contributor is only 1.05%.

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
   M = 1.10, X = 0.91** (sample sizes 9,738 / 21,963 / 406 / 24
   respectively).

2. *"The X3.9 flare in notebook 1 had a ratio of 0.49. Is that typical
   for X flares here, or an outlier?"*

   Answer: the X-class median here is 0.91 (n=24), so 0.49 sits well
   below even that already-underpredicting class median; it's an
   outlier within an already-biased class, not just typical X-class
   noise.

3. *"Two HARP boxes can overlap. What happens to the flux in the
   overlap?"*

   Answer: discussion question (Part B, item 1); the notebook gives a
   hint, not a computed answer: shares can add up to slightly more than
   100% when this happens.

4. *"On the C8.1 day, most flux is outside every region box. What could
   that flux be?"*

   Answer: the real number is **18.3%** of total flux falls inside any
   tracked region box on that C8.1 day (vs. 96.9% for X3.9, 82.3% for
   X8.8, 94.0% for M1.8); what the remaining ~82% represents is the
   open discussion question, not something the notebook answers
   directly.

### Module 4 (optional): ask FOXES in plain English

The notebook has actually been run end to end, so most prompts below
have a real response attached: what tools the agent called, the key
numbers it came back with, and the token cost. These are Gemini's real
answers, not a preview of what should happen; a Claude run could
differ.

The "Some ideas" prompts from Step 3 are meant to be typed straight
into `ask()`, not asked of a separate assistant:

1. *"Compare the FOXES prediction with GOES for every workshop flare."*

   Answer: Called `predict_with_envelope` on all four workshop flares
   (20 s, about 27,000 tokens). Returned a table matching FOXES against
   GOES for each: X1.9/X3.9, X8.8/X8.8, M1.8/M1.8, C9.2/C8.1, and
   correctly noted no warnings were reported.

2. *"Which region produced the flux at 2024-05-11T06:54:00?"* (typed
   with a typo in the notebook as `2024-05T11T06:54:00`)

   Answer: The agent parsed the malformed timestamp correctly anyway.
   It found no tracked HARP regions at that exact time, suggested
   `check_harp_availability`, then on its own initiative also answered
   for the nearby cached flare (`2024-05-10T06:54:00`): HARP 11149
   (AR13664/AR13668) at 96.1% of total flux (32 s, about 41,000
   tokens).

3. *"Plot the per-region flux curve for 2026-02-02 from 00:00 to 21:00
   UTC."* (run with ", in 2 hour cadence" appended and
   `image_width=1000`)

   Answer: Plotted 11 points across 17 tracked regions (21 s, about
   10,000 tokens).

The notebook's own "Example Prompts to try with the Agent" list, one
per MCP tool plus two harder multi-step ones, also meant for `ask()`.
Some of the ten have been run so far:

1. *"What was the largest flare on 2024-10-03, and which NOAA active
   region produced it?"*

   Answer: Called `find_flare_events`, then `predict_with_envelope`,
   then `get_active_region_flux` (23 s, about 176,000 tokens). Reported
   NOAA AR 13842, X8.8 predicted vs. X8.8 actual, HARP 11930 at 82.17%
   of flux. One inconsistency worth flagging: its own opening sentence
   called this an "X9.0" flare, which doesn't match the X8.8/X8.8 table
   two lines below in the same answer.

2. *"Predict the soft X-ray flux at 2024-05-10T06:54:00 and tell me how
   confident FOXES is in that prediction."*

   Answer: One `predict_with_envelope` call (8 s, about 104,000
   tokens). Correctly reported X1.9 predicted vs. X3.9 actual, and that
   FOXES has no confidence-interval field to report
   (`uncertainty_metadata.status: unavailable`).

3. *"Show me the predicted flux heatmap for that same timestamp."*

   Answer: not yet run as its own prompt.

4. *"Now overlay that prediction on the 131 Angstrom AIA image."*

   Answer: not yet run as its own prompt.

5. *"Is HARP region data available for 2026-02-01T12:00:00?"*

   Answer: Yes, HARP region data is fully available for 2026-02-01T12:00:00 (JSOC's published sweep extends through 2026-09-23T00:00:00). At this timestamp, 18 HARP active regions were tracked on the solar disk.

6. *"Which active region produced most of the flux during the M1.8
   event on 2026-02-01 at noon, and what share of the total did it
   account for?"*

   Answer: Active region NOAA AR 14366 (HARP 14355) produced almost all of the SXR flux during the flare event on 2026-02-01 at noon, accounting for 94.56% of the total predicted full-disk SXR flux (with an attributed regional flux of 3.53e-5 W/m^2, M3.5 equivalent).

7. *"Plot the per-region flux curve for every tracked region between
   2023-08-05 and 2023-08-06, using a 3-hour cadence.".*

   Answer: The agent ignored the literal cadence either way and chose
   21,600 s (6 hours) on its own, following its own instruction to aim
   for about 8 sample points over the range rather than the number in
   the question (37 s, about 183,000 tokens). Worth trying again with
   the 3-hour cadence actually in the prompt, to see if that changes
   anything.

8. *"How many predictions are cached for August 5th, 2023, and what's
   the median ratio of predicted to actual flux for C-class flares?"*

   Answer: **This one is the important result to know about.** It took
   three `query_predictions` calls (500 + 500 + 175 rows) to page
   through the day, and cost **about 727,000 tokens and 48 seconds**
   (714 cached predictions, 638 of them C-class, median ratio 0.97).
   That's roughly 25 to 70 times the "roughly 10,000 to 30,000 tokens"
   the README and this notebook's own intro quote for a typical
   question. Querying a dense day's worth of raw rows and asking the
   model to compute a median from them directly is expensive in a way
   a single prediction or region lookup isn't; worth a real callout at
   the workshop, not just a documented default.

9. *"What's the biggest X-class flare you have on record, and how far
   off was the prediction at its peak?"*

   Answer: One `predict_with_envelope` call (8 s, about 114,000
   tokens). Answered X8.8 on 2024-10-03, off by only 0.11%.

10. *"Find a 5-day window with continuous prediction coverage that
    includes at least one X-class flare, and tell me the date range."*

    Answer: example given by the agent. A 5-day window containing continuous flare coverage and multiple X-class solar flares is May 8, 2024 – May 12, 2024.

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
   It matches: FOXES 8.8157e-4 W/m^2 against GOES 8.8060e-4 W/m^2,
   both X8.8, so the prediction is 0.11% above GOES. The agent's "off by
   only 0.11%" is right; the direct call adds that it was slightly over,
   not under.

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
