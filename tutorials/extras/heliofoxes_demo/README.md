# helio_foxes notebook demo

Open [heliofoxes.ipynb](heliofoxes.ipynb) using an editable installation of this
checkout. See the [development setup](../../../docs/workflows.md#2-create-an-environment).

Run the notebook from this folder. The setup cell reads checkpoints directly from
[forecasting/trained_weights_and_normalization](../../../forecasting/trained_weights_and_normalization/):

- `updated_architecture_checkpoints/ComplexModel.ckpt`
- `updated_architecture_checkpoints/SlightlyLighterModel.ckpt`
- `inverted-attention-mask.ckpt`

No duplicate checkpoint files are needed here. Checkpoints and the NumPy archives
in `saved_observations/` use Git LFS. After cloning, run `git lfs pull` from the
repository root to download their contents.

Set your registered JSOC email in the setup cell. Sections 7 and 8 demonstrate
saving observations and reloading them without downloading or preprocessing again.
Restart the notebook kernel after changing imported package code.
