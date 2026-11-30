"""Independent circuit, classical-control and species-pooling checks."""
import unittest
from functools import reduce

import numpy as np
import torch

from qmlpipe.dense_statevector import PauliReupload
from qmlpipe.fresh_hybrid import build_hybrid_model, train_hybrid_from_features, weed_logits


def reference(x, weights, entangle):
    """Build the state and observables independently from Pauli operators."""
    x_gate = np.array([[0, 1], [1, 0]])
    y_gate = np.array([[0, -1j], [1j, 0]])
    z_gate = np.diag([1., -1.])
    identity = np.eye(2)
    q = weights.shape[1]

    def rotation(pauli, angle):
        return np.cos(angle / 2) * identity - 1j * np.sin(angle / 2) * pauli

    theta, phi = (np.pi * np.tanh(x)).reshape(q, 2).T
    state = reduce(np.kron, [(rotation(z_gate, p) @ rotation(y_gate, t))[:, 0]
                             for t, p in zip(theta, phi)])
    cz = np.diag([1, 1, 1, -1])
    for layer, block in enumerate(weights):
        if layer:
            state = reduce(np.kron, [rotation(z_gate, t) for t in theta]) @ state
        gates = [rotation(z_gate, c) @ rotation(y_gate, b) @ rotation(z_gate, a)
                 for a, b, c in block]
        state = reduce(np.kron, gates) @ state
        if entangle:
            for i in range(layer % 2, q - 1, 2):
                full_cz = np.kron(np.kron(np.eye(2 ** i), cz), np.eye(2 ** (q - i - 2)))
                state = full_cz @ state

    def expectation(ops):
        return np.vdot(state, reduce(np.kron, ops) @ state).real

    result = [expectation([gate if i == k else identity for i in range(q)])
              for gate in (x_gate, y_gate, z_gate) for k in range(q)]
    return np.array(result + [expectation([z_gate if i in (k, (k + 1) % q) else identity
                                           for i in range(q)]) for k in range(q)])


class PauliTests(unittest.TestCase):
    def test_two_simulator_paths_match_reference(self):
        for q in (5, 7):
            torch.manual_seed(q)
            module = PauliReupload(q, 2).double()
            x = torch.randn(1, 2 * q, dtype=torch.float64)
            observed = module(x).detach().numpy()[0]
            np.testing.assert_allclose(observed, reference(x[0].numpy(), module.weights.detach().numpy(), True),
                                       atol=2e-12)

    def test_phase_and_input_gradients(self):
        torch.manual_seed(5)
        module = PauliReupload(3, 2).double()
        x = torch.randn(1, 6, dtype=torch.float64, requires_grad=True)
        coefficients = torch.arange(1., 13., dtype=torch.float64)
        (module(x) @ coefficients).backward()
        row, weights = x.detach().numpy()[0], module.weights.detach().numpy()
        step = 1e-5
        for value, index, gradient in [(row, 1, x.grad[0, 1].item()),
                                      (weights, (1, 0, 2), module.weights.grad[1, 0, 2].item())]:
            up, down = value.copy(), value.copy()
            up[index] += step
            down[index] -= step
            a, b = ((reference(up, weights, True), reference(down, weights, True))
                    if value is row else (reference(row, up, True), reference(row, down, True)))
            self.assertAlmostEqual(gradient, ((a - b) @ coefficients.numpy()) / (2 * step), places=7)
            self.assertGreater(abs(gradient), 1e-6)

    def test_product_control_and_budget(self):
        torch.manual_seed(8)
        module = PauliReupload(5, 2, entangle=False)
        obs = module(torch.randn(4, 10))
        z = obs[:, 10:15]
        torch.testing.assert_close(obs[:, 15:], z * z.roll(-1, 1))
        counts = []
        for arm in ("hybrid", "product", "replacement"):
            model = build_hybrid_model(dict(arm=arm, embedding="pauli_reupload", qubits=5, layers=2), 512, 9)
            counts.append(model.trainable_parameter_counts()["total"])
        self.assertEqual(counts, [38757] * 3)

    def test_species_decision_sums_eight_probabilities(self):
        logits = torch.tensor([[1.] + [0.] * 8], requires_grad=True)
        collapsed = weed_logits(logits).softmax(1)
        source = logits.softmax(1)
        torch.testing.assert_close(collapsed[:, 1], source[:, 1:].sum(1))
        self.assertEqual(logits.argmax().item(), 0)
        self.assertEqual(collapsed.argmax().item(), 1)
        collapsed[:, 1].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_regularized_species_fit_is_reproducible(self):
        cfg = dict(embedding="pauli_reupload", qubits=5, layers=2, n_classes=9,
                   select_binary_weed=True, class_weight="none", feature_dropout=0.15,
                   feature_mixup=0.3, validation_patience=2, epochs=2, batch_size=9)
        data = np.random.default_rng(3).normal(size=(27, 12)).astype("float32")
        labels = np.arange(len(data)) % 9
        runs = [train_hybrid_from_features(data[:18], labels[:18], data[18:], labels[18:], cfg, 4)
                for _ in range(2)]
        a, b = [m.eval()(torch.from_numpy(data[18:])).detach() for m, _ in runs]
        torch.testing.assert_close(a, b)
        self.assertGreater(runs[0][1]["circuit_grad_norm"], 0)
        loss = torch.nn.functional.cross_entropy(weed_logits(a), torch.from_numpy((labels[18:] > 0).astype(int)).long())
        self.assertAlmostEqual(float(loss), runs[0][1]["selected_val_loss"], places=6)
