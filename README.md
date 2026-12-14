---
license: mit
task_categories:
  - image-to-image
  - time-series-forecasting
tags:
  - solar
  - heliophysics
  - astronomy
  - AIA
  - SDO
  - EUV
  - SXR
  - GOES
  - flare
  - space-weather
pretty_name: "FOXES: Framework for Operational X-ray Emission Synthesis"
size_categories:
  - 100K<n<1M
language:
  - en
datasets:
  - griffingoodwin04/FOXES-Data
---

# FOXES: Framework for Operational X-ray Emission Synthesis

<p align="center">
  <img src="https://media.githubusercontent.com/media/griffin-goodwin/FOXES/main/foxes_logo.png" alt="FOXES Logo" width="300"/>
</p>

FOXES predicts full-disk solar soft X-ray flux and spatial patch contributions
from seven-channel SDO/AIA images. This repository includes the Python package,
data tools, training code, and evaluation workflows.

**[Read the Sphinx documentation](https://griffin-goodwin.github.io/FOXES/)**
for getting started, checkpoint downloads, examples, results, and the API reference.

[Current model results](https://griffin-goodwin.github.io/FOXES/results.html) ·
[Uncertainty calculation](https://griffin-goodwin.github.io/FOXES/uncertainties.html) ·
[Changelog](CHANGELOG.md)

## Install

Use a native CPython 3.11–3.14 interpreter in a fresh environment. For Intel
Macs, use Python 3.11 or 3.12. See the
[platform and architecture notes](https://griffin-goodwin.github.io/FOXES/python_api.html#install)
for platform-specific wheel availability.

```bash
python -m pip install helio-foxes
```

Import the package as `helio_foxes`. Model checkpoints are downloaded separately;
follow the [getting started guide](https://griffin-goodwin.github.io/FOXES/python_api.html)
for your first prediction.

[CORE workshop](tutorials/FOXES_Workshop.ipynb) ·
[Model demo](https://huggingface.co/spaces/griffingoodwin04/FOXES-model) ·
[Dataset](https://huggingface.co/datasets/griffingoodwin04/FOXES-Data)

## MCP server

FOXES also runs as a [Model Context Protocol](https://modelcontextprotocol.io)
server, so an AI assistant can make predictions, attribute flux to active
regions, and draw flux maps and light curves. Every number comes from the
`helio_foxes` API.

To install and start it with one command, with no Python needed (macOS and
Linux):

```bash
curl -LsSf https://raw.githubusercontent.com/griffin-goodwin/FOXES/main/scripts/run_foxes_mcp.sh | bash
```

It installs `helio-foxes` in a conda environment you name (offering to
install conda if you don't have it), or with [uv](https://docs.astral.sh/uv/)
if you'd rather not use conda. It then adds the server to the MCP clients you
have (Claude Code, Codex, Gemini CLI, Cursor, VS Code), and serves
`http://127.0.0.1:8123/mcp/`. If `helio-foxes` is already installed:

```bash
export JSOC_EMAIL=you@example.com
helio-foxes-mcp            # serves http://127.0.0.1:8123/mcp/
```

See the [MCP server guide](https://griffin-goodwin.github.io/FOXES/mcp.html).

## Citation

If you use this code or data in your work, please cite:

```bibtex
@software{FOXES,
    title           = {{FOXES: A Framework For Operational X-ray Emission Synthesis}},
    institution     = {Frontier Development Lab (FDL)},
    repository-code = {https://github.com/griffin-goodwin/FOXES},
    version         = {v2.0.5},
    year            = {2026}
}
```

## Acknowledgement

This work is a research product of Heliolab (heliolab.ai), an initiative of the Frontier Development Lab (FDL.ai). FDL is a public–private partnership between NASA, Trillium Technologies (trillium.tech), and commercial AI partners including Google Cloud and NVIDIA.
Heliolab was designed, delivered, and managed by Trillium Technologies Inc., a research and development company focused on intelligent systems and collaborative communities for Heliophysics, planetary stewardship and space exploration.
We gratefully acknowledge Google Cloud for extensive computational resources and NVIDIA Corporation.
This material is based upon work supported by NASA under award number No. 80GSFC23CA040. Any opinions, findings, conclusions or recommendations expressed are those of the authors and do not necessarily reflect the views of the National Aeronautics and Space Administration.

Large language models were used as brainstorming tools to discuss possible training strategies and methodological considerations. The authors retained full responsibility for all research decisions, interpretations, and conclusions presented in this work.
