# Saved workshop observations

These 121 processed observation archives support the
[FOXES workshop](../FOXES_Workshop.ipynb). They cover March 23, 2024,
00:45–02:45 UTC at one-minute cadence, including the AIA inputs, HARP regions,
and measured GOES data used by the workshop.

The archives in this folder use Git LFS. Run `git lfs pull` from the
repository root to download their contents. Keep them here: the workshop and
shared tutorial helpers read this directory directly.

The package walkthrough is in the workshop notebook. Model checkpoints are
read from [model_assets](../../model_assets/).

Workshop sections 1–4 load these prepared files directly, without JSOC queries or
preprocessing. To download another event, use the optional examples in section 5;
they save your processed data in `foxes_outputs/workshop/my_observations/`.
