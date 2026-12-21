# JAX inner loop

Complex-synapse alignment against a 200-image mean gradient:

```powershell
.\.venv\Scripts\python.exe code/main.py --method dsef --bp-batch-size 200 --episodes 20
.\.venv\Scripts\python.exe code/alignment_angle_bp.py
```

All five layers and their chemicals keep updating throughout each episode.
Each sampled complex-synapse update is compared with the negative gradient of
mean cross-entropy on the first 200 training images, evaluated at the same
current weights before the update. Reference images stay fixed within an episode;
weights and gradients change during learning. This uses a mini-batch gradient,
not the full dataset gradient. Results and histograms go to
`results_4/inner_loop_batch200/70`. Regenerate diagnostics before plotting:
new runs save the actual sample indices alongside the updates.
`--bp-batch-size` controls this reference; `--batch-size` controls Adam only.

## Backpropagation with Adam (added alternative)

```powershell
python code/main.py --method adam --learning-rate 0.001 --episodes 20 --batch-size 1
python code/main.py --method adam --alignment-reference stochastic --episodes 20
python code/main.py --method adam --alignment-reference batch --bp-batch-size 200 --episodes 20
python code/alignment_angle_adam.py
```

This trains the selected forward layers using cross-entropy and Adam, without
chemicals or a complex-synapse checkpoint. Added Adam code is marked in
`code/metalearners/jax_adam_runner.py` and `code/main.py`.
By default, all five layers train. Pass one-based layer numbers to
`--freeze-layers` to freeze any subset for either method. For example, to train
layers 1 and 5 while freezing layers 2, 3, and 4:

```powershell
python code/main.py --method adam --freeze-layers 2 3 4
```

The same selection works for DSEF:

```powershell
python code/main.py --method dsef --freeze-layers 2 3 4
```
Each episode samples five classes with 70 training and 20 query images per
class, retaining the existing 47 output labels. Weights and Adam state restart
each episode: these are independent tasks, not cumulative epochs.
The seed controls task selection, image order, and model initialization.
Batch size 1 matches the existing per-image update protocol.

Results go to `results_4/adam/70`: settings, query loss and accuracy, an accuracy
plot, the final episode's `forward_model.eqx`, actual Adam updates, and matching
gradient-reference updates sampled every three optimizer steps in per-layer
`.npz` arrays. `--alignment-reference stochastic` compares with the current
training mini-batch gradient; `batch` compares with the mean gradient on the
first `--bp-batch-size` training images, fixed within each episode. Both
gradients are evaluated at the pre-update weights. `code/alignment_angle_adam.py`
creates per-layer cosine histograms from the saved arrays. Re-running overwrites
the same result filenames.

Use `python code/main.py --method dsef` for complex synapses. With no arguments,
`main.py` runs DSEF.
`--learning-rate`, `--batch-size`, and `--seed` apply to `--method adam`.
`--episodes` applies to both methods.

Run from the repository root:

```powershell
python code/main.py
```

The DSEF runner loads `results_4/meta_learner_model.eqx`, uses EMNIST images in `data/emnist`, and writes run output under `results_4/inner_loop_batch200/70`.

Install the Python dependencies first (for example, in a virtual environment):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe code/main.py
```

Use the project interpreter shown above to avoid missing dependencies in another
project's Python environment. Alternatively, activate `.venv` before using
`python code/main.py`. The model and EMNIST data paths are resolved relative to
the repository, so the command also works when launched from another working directory.

To save the sampled complex and backpropagation weight updates needed by
`code/alignment_angle_bp.py`, enable the diagnostics while running training:

```powershell
$env:CBNN_SAVE_WEIGHT_DIAGNOSTICS = "1"
python code/main.py
```

This writes `weight_changes_episode_XXXX.npy` and `bp_weight_changes_episode_XXXX.npy`
plus layer-shape metadata under `results_4/inner_loop_batch200/70`. These snapshot files
are large. Then run `python code/alignment_angle_bp.py` to create the alignment
plot for the episode and layer selected near the top of that script.

