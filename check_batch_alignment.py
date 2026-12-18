import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from metalearners.jax_rnn_runner import JaxMetaLearnerRNN, compute_av_bp_delta_w, compute_bp_delta_w
from nn.jax_chemical_nn import JAXFeedforwardNN
from options.jax_rnn_meat_learner_options import JaxActivationNonLinearEnum, JaxErrorTypeEnum
from options.fast_rnn_options import fastRnnOptions
from synapses.jax_fast_rnn import JAXFastRnn

model = JAXFeedforwardNN(3, jax.random.PRNGKey(1), gradient=True,
    activation=JaxActivationNonLinearEnum.softplus, error_type=JaxErrorTypeEnum.DSEF)
x = jax.random.uniform(jax.random.PRNGKey(2), (2, 784))
y = jnp.array([0, 1])
batch_x = jnp.tile(x, (100, 1))
batch_y = jnp.tile(y, 100)
batch = compute_av_bp_delta_w(model, batch_x, batch_y)
a = compute_bp_delta_w(model, x[0], y[0])
b = compute_bp_delta_w(model, x[1], y[1])
for actual, first, second in zip(batch, a, b):
    np.testing.assert_allclose(actual, (first + second) / 2, rtol=2e-4, atol=1e-7)
print('200-image mean gradient agrees with mean individual gradients')
runner = JaxMetaLearnerRNN.__new__(JaxMetaLearnerRNN)
runner.jaxMetaLearnerOptions = SimpleNamespace(number_of_time_steps=1, input_size=784, output_size=3)
runner.freeze_after_step = None
runner.bp_batch_size = 200
runner.bp_learning_rate = 0.01
runner.weight_sample_blocksize = 201
runner.tracked_layer = 2
runner.tracked_neuron = 1
runner.tracked_input_synapse = 1
optimizer = JAXFastRnn(1, fastRnnOptions(nonLinear=JaxActivationNonLinearEnum.tanh, update_rules=[0]))
chemicals = tuple(layer.weight.T[None] for layer in model.layers)
# Run 201 steps, including a sampled update well beyond the old freeze threshold.
inputs = jnp.concatenate((batch_x, x[:1]))
labels = jnp.concatenate((batch_y, y[:1]))
carry, history = runner.full_inner_loop((chemicals, model.layers, model, optimizer), (inputs, labels))
for old, new in zip(model.layers, carry[1]):
    assert np.linalg.norm(np.asarray(new.weight - old.weight)) > 0
# Inspect a late step directly to verify all layers still update.
runner.weight_sample_indices = jnp.array([201])
late, late_history = runner.inner_loop_per_image(
    (chemicals, model.layers, model, None, optimizer, jnp.array(201), jnp.array(0), batch_x, batch_y),
    (x[0], y[0]))
for update in late_history[4]:
    assert np.linalg.norm(np.asarray(update)) > 0
print('201-step scan passed; every layer still updates after step 200')

