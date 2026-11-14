# FOXES workshop

Start with [FOXES_Workshop.ipynb](FOXES_Workshop.ipynb), the combined 90-minute hands-on workshop. Installation instructions are at the top. To open it, set up the `helio-foxes-dev` environment as in its section 0, then start JupyterLab from the repository root:

```bash
conda activate helio-foxes-dev
pip install jupyterlab
jupyter lab
```

Open `tutorials/FOXES_Workshop.ipynb` and select the "Python (helio-foxes-dev)" kernel. In VS Code, open the notebook directly and select the same kernel.

Sections 6–8 also need the FOXES MCP server and dashboard running on your machine, from the [2026-HL-FOXES-UI](https://github.com/FrontierDevelopmentLab/2026-HL-FOXES-UI) repository: see section 6.0 of the notebook, and section 7.2 to connect them to your own AI app. On a workshop VM, both are already set up and running: open the VM's address in your browser and start from the notebook.

Claude Code started in this repository (type `claude` in a terminal here) connects to the MCP server through the committed `.mcp.json`, and saves any FOXES images it fetches to `tutorials/foxes_images/` so you can open them from Jupyter's file browser (see `CLAUDE.md`).

The notebook covers the v2 package API first, then MCP tool discovery, AI agents, the UI, and science discussion. It uses the current uncertainty model and a legacy deterministic comparison from `model_assets/`. Package and MCP/UI integration is in progress, so their outputs can differ.

Choose a data route in the workshop:

- **Sections 1–4: already processed data.** Use the 121 prepared [observation archives](saved_observations/README.md) in `tutorials/saved_observations/`. After fetching the repository assets, no JSOC registration or data queries are needed.
- **Section 5: optional downloads.** Register a JSOC email, choose your own timestamp or range, and enable the example you want. Processed downloads are saved separately in `foxes_outputs/workshop/my_observations/` and can be reloaded later.

Supporting material is in [`extras/`](extras/README.md):

- [Original MCP and agent tutorials](extras/README.md)
- [Instructor notes and session plan](extras/workshop_instructor_notes.md)
- [Discussion guide](extras/guide.md)

The MCP notebooks retain their server outputs and screenshots. Package examples use the v2 API; their old model outputs were cleared. Restart the notebook kernel after updating the editable installation, then rerun from the setup cell. Shared helpers, images, and saved observations are kept alongside them.
