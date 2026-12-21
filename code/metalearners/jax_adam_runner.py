"""ADDED: ordinary backpropagation with Adam, independent of complex synapses.

Each episode starts a fresh five-layer model and fresh Adam moments. Only the
support images train the model; query images are held out for evaluation.
"""

import json
import random
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from misc.jax_data import DataProcess, EmnistDataset, emnist_batches
from nn.jax_chemical_nn import JAXFeedforwardNN, beta_softplus
from options.jax_rnn_meat_learner_options import JaxActivationNonLinearEnum


# ADDED: optimize a single canonical tuple, excluding feedback and duplicate
# model.layers/forwardN entries. This is the same forward architecture as DSEF.
def predict(layers, images):
    def single_image(x):
        for layer in layers[:-1]:
            x = beta_softplus(layer(x))
        return layers[-1](x)

    return jax.vmap(single_image)(images)


def loss_fn(layers, images, labels):
    return optax.softmax_cross_entropy_with_integer_labels(
        predict(layers, images), labels
    ).mean()


def make_train_step(optimizer):
    # ADDED: autodiff supplies true backpropagation gradients for all five layers.
    @eqx.filter_jit
    def train_step(layers, state, images, labels):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(layers, images, labels)
        updates, state = optimizer.update(grads, state, layers)
        return eqx.apply_updates(layers, updates), state, loss

    return train_step


def with_forward_layers(model, layers):
    # ADDED: keep both representations consistent when saving an Adam model.
    return eqx.tree_at(
        lambda m: (m.layers, m.forward1, m.forward2, m.forward3, m.forward4, m.forward5),
        model,
        (layers, *layers),
    )


def run_adam(learning_rate=0.001, episodes=20, batch_size=1, seed=42, freeze_layers=(),
             alignment_reference="stochastic", bp_batch_size=200):
    """ADDED: episodic Adam baseline; no chemicals or meta-checkpoint required."""
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if episodes <= 0 or batch_size <= 0 or bp_batch_size <= 0:
        raise ValueError("episodes and batch_size must be positive")
    if alignment_reference not in ("stochastic", "batch"):
        raise ValueError("alignment_reference must be 'stochastic' or 'batch'")
    freeze_layers = tuple(sorted(set(freeze_layers)))
    if any(layer < 1 or layer > 5 for layer in freeze_layers):
        raise ValueError("freeze_layers must contain layer numbers from 1 to 5")
    random.seed(seed)
    np.random.seed(seed)
    key = jax.random.PRNGKey(seed)
    dataset = EmnistDataset(70, 70, 20, 28)
    process = DataProcess(70, 70, 20, 28, iid=True)
    result_dir = Path(__file__).resolve().parents[2] / "results_4" / "adam" / "70"
    result_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(method="adam", learning_rate=learning_rate, episodes=episodes,
                    batch_size=batch_size, seed=seed, classes_per_episode=5,
                    training_per_class=30, query_per_class=20, output_size=47,
                    reset_each_episode=True, weight_sample_blocksize=3,
                    freeze_layers=list(freeze_layers), alignment_reference=alignment_reference,
                    bp_batch_size=bp_batch_size)
    (result_dir / "arguments.json").write_text(json.dumps(settings, indent=2))
    optimizer = optax.adam(learning_rate)
    train_step = make_train_step(optimizer)
    accuracies = []
    with (result_dir / "accuracy_by_episode.txt").open("w") as metrics:
        metrics.write("episode\taccuracy\tquery_loss\n")
        for episode, data in enumerate(emnist_batches(dataset, episodes, 5, 5), 1):
            x, y, x_query, y_query, _, _ = process(data, 5)
            x, x_query = x.reshape(-1, 784), x_query.reshape(-1, 784)
            y, y_query = y.reshape(-1), y_query.reshape(-1)
            key, model_key = jax.random.split(key)
            model = JAXFeedforwardNN(47, model_key,
                                    activation=JaxActivationNonLinearEnum.softplus)
            layers = model.layers
            state = optimizer.init(eqx.filter(layers, eqx.is_inexact_array))
            trainable = tuple(i not in freeze_layers for i in range(1, 6))
            # ADDED: save actual Adam updates, in (input, output) orientation.
            # These are Adam steps, not the hypothetical SGD diagnostic in DSEF.
            history = [[] for _ in layers]
            reference_history = [[] for _ in layers]
            # Fixed reference batch, as in DSEF; each reference gradient is
            # recomputed at the current pre-update weights.
            if alignment_reference == "batch" and len(x) < bp_batch_size:
                raise ValueError("Episode has fewer images than bp_batch_size")
            for step, start in enumerate(range(0, len(x), batch_size)):
                old_layers = layers
                if step % 3 == 0:
                    ref_start = start
                    if alignment_reference == "batch":
                        ref_x, ref_y = x[:bp_batch_size], y[:bp_batch_size]
                    else:
                        ref_x, ref_y = x[ref_start:ref_start + batch_size], y[ref_start:ref_start + batch_size]
                    _, ref_grads = eqx.filter_value_and_grad(loss_fn)(old_layers, ref_x, ref_y)
                    reference_history_item = tuple(-g.weight.T for g in ref_grads)
                layers, state, _ = train_step(
                    layers, state, x[start:start + batch_size], y[start:start + batch_size]
                )
                # Frozen layers retain their parameters and do not accumulate Adam moments.
                layers = tuple(new if is_trainable else old
                               for old, new, is_trainable in zip(old_layers, layers, trainable))
                if step % 3 == 0:
                    for values, refs, old, new, ref in zip(history, reference_history, old_layers, layers, reference_history_item):
                        values.append(np.asarray((new.weight - old.weight).T))
                        refs.append(np.asarray(ref))
            np.savez_compressed(
                result_dir / f"adam_weight_changes_episode_{episode:04d}.npz",
                **{f"layer_{i + 1}": np.stack(values) for i, values in enumerate(history)},
            )
            np.savez_compressed(
                result_dir / f"adam_reference_changes_episode_{episode:04d}.npz",
                **{f"layer_{i + 1}": np.stack(values) for i, values in enumerate(reference_history)},
            )
            logits = predict(layers, x_query)
            query_loss = float(loss_fn(layers, x_query, y_query))
            accuracy = float(jnp.mean(jnp.argmax(logits, axis=-1) == y_query))
            metrics.write(f"{episode}\t{accuracy:.6f}\t{query_loss:.6f}\n")
            metrics.flush()
            accuracies.append(accuracy)
            eqx.tree_serialise_leaves(
                result_dir / "forward_model.eqx", with_forward_layers(model, layers)
            )
            print(f"Adam episode: {episode}\tLoss: {query_loss:.6f}\tAccuracy: {accuracy:.3f}",
                  flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(range(1, episodes + 1), accuracies, marker="o")
    ax.set(xlabel="Episode", ylabel="Query accuracy", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(result_dir / "accuracy_by_episode.png")
    plt.close(fig)
