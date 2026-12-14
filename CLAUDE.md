# FOXES workshop

## Images from FOXES tools

Three FOXES tools return a link to a PNG instead of the image itself.
The person you're helping can't see images in this terminal, so save
every one to `tutorials/foxes_images/`, where they can
open it from Jupyter's file browser.
This overrides any instruction to put files in your scratchpad or a
temporary folder: never save FOXES images there.

| Tool | Link looks like | File name |
|---|---|---|
| `get_flux_map_overlay` | `http://localhost:8000/api/aia/overlay.png?timestamp=...&wavelength=...` | `overlay_<wavelength>A_<timestamp>.png` |
| `get_patch_flux_heatmap` | `http://localhost:8000/api/aia/heatmap.png?timestamp=...` | `heatmap_<layer>_<timestamp>.png` (layer is `flux` unless the link says otherwise) |
| `get_active_region_flux_curve` | `http://localhost:8000/api/aia/flux_curve.png?start=...&end=...` | `flux_curve_<start>_to_<end>.png` |

In file names, write timestamps with `-` instead of `:`, for example
`2024-06-10T11-08-00`.

On a workshop VM, the result may also include a line
`Open in a browser: http://<VM address>:8000/...` (`browser_url`). That
is the link for the person to click on their own laptop. Always
download with the `localhost` link (`image_url`), never the browser
link.

1. Check that the dashboard backend, which serves these links, is
   running:

   ```bash
   curl -sS -o /dev/null -w '%{http_code}\n' http://localhost:8000/ping
   ```

   `200` means it's up. `Couldn't connect to server` means it isn't: ask
   the person to start it (`uv run reflex run` in the UI repository's
   `foxes-reflex` folder; on a workshop VM, ask the instructor), and
   stop here.

2. Make the folder:

   ```bash
   mkdir -p "$(git rev-parse --show-toplevel)/tutorials/foxes_images"
   ```

3. Download the image, using the exact `localhost` link the tool
   returned, in quotes (it contains `&`):

   ```bash
   curl -fsS -o "$(git rev-parse --show-toplevel)/tutorials/foxes_images/overlay_171A_2026-10-10T00-00-00.png" \
     "http://localhost:8000/api/aia/overlay.png?timestamp=2026-10-10T00%3A00%3A00&wavelength=171"
   ```

   A flux curve can take several minutes to render, so don't add a
   timeout. If curl reports an HTTP error (for example `400`), nothing
   is saved: tell the person what failed instead of describing an
   image.

4. Check the file is a PNG:

   ```bash
   file "$(git rev-parse --show-toplevel)/tutorials/foxes_images/overlay_171A_2026-10-10T00-00-00.png"
   ```

   It should say `PNG image data`.

5. Look at the saved file yourself if you need to describe it. Then
   give the person the saved path
   (`tutorials/foxes_images/<name>.png`) and a link to
   open: the `Open in a browser` link if the tool returned one,
   otherwise the `localhost` link.

## Changelog

When you change the `helio_foxes` package in a way someone using it would
notice (a new feature or option, a changed default or behaviour, something
renamed or removed, a bug fix), add an entry to `CHANGELOG.md` under
`## Unreleased`, in the section that fits: Added, Changed, Removed or Fixed.
Create the section if it isn't there yet.

- Write for someone using the package: what they can do now, or what they
  have to change in their code. Name the method or option.
- Start the entry with **Breaking:** if code written for the last release
  would stop working.
- Skip changes nobody using the package would see: internal refactors,
  tests, and documentation-only edits.
- If you change something that already has an Unreleased entry, update that
  entry instead of adding another.
- Leave the heading as `## Unreleased`. The person renames it to the version
  and date when they release.
