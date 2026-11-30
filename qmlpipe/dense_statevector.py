"""Differentiable dense-angle circuit using PyTorch on CPU or CUDA.

Wire zero is the most significant bit. The rotations and ring of CNOTs
match PennyLane's StronglyEntanglingLayers default range for each layer.
"""
import torch
from torch import nn


def _rotate(state, wire, qubits, matrix):
    # Move the selected two-level axis last and apply the same 2x2 gate
    # to every pair of amplitudes across the whole batch.
    shaped = state.reshape(state.shape[0], *([2] * qubits))
    pairs = shaped.movedim(wire + 1, -1)
    return (pairs @ matrix.T).movedim(-1, wire + 1).reshape_as(state)


def _product_state(local):
    state = local[:, 0]
    for wire in range(1, local.shape[1]):
        state = (state.unsqueeze(-1) * local[:, wire, None, :]).flatten(1)
    return state


def _dense_input(theta, phi):
    zero = torch.cos(theta / 2) * torch.exp(-0.5j * phi)
    one = torch.sin(theta / 2) * torch.exp(0.5j * phi)
    return _product_state(torch.stack((zero, one), dim=-1))


def _rot_matrix(alpha, beta, gamma):
    c, s = torch.cos(beta / 2), torch.sin(beta / 2)
    a = c * torch.exp(-0.5j * (alpha + gamma))
    b = -s * torch.exp(0.5j * (alpha - gamma))
    return torch.stack((a, b, -b.conj(), a.conj()), dim=-1).reshape(*a.shape, 2, 2)


class DenseStatevector(nn.Module):
    def __init__(self, qubits, layers):
        super().__init__()
        if not 2 <= qubits <= 20 or layers < 1:
            raise ValueError("Expected 2–20 wires and at least one entangling layer")
        self.qubits = qubits
        self.input_dim = 2 * qubits
        self.weights = nn.Parameter(torch.empty(layers, qubits, 3))
        nn.init.uniform_(self.weights, -0.3, 0.3)
        for layer in range(layers):
            # Compose the inverse CNOT permutation once, outside training.
            indices = torch.arange(1 << qubits)
            distance = 1 + layer % (qubits - 1)
            for control in reversed(range(qubits)):
                target = (control + distance) % qubits
                bit = (indices >> (qubits - 1 - control)) & 1
                indices = indices ^ (bit << (qubits - 1 - target))
            self.register_buffer(f"permutation_{layer}", indices, persistent=False)

    def forward(self, features):
        angles = (torch.pi * torch.tanh(features)).reshape(-1, self.qubits, 2)
        theta, phi = angles.unbind(-1)
        # RZ(phi) RY(theta) |0>, including both phase factors.
        state = _dense_input(theta, phi)
        for layer, params in enumerate(self.weights):
            for wire, (alpha, beta, gamma) in enumerate(params.unbind()):
                # Rot = RZ(gamma) RY(beta) RZ(alpha).
                matrix = _rot_matrix(alpha, beta, gamma)
                state = _rotate(state, wire, self.qubits, matrix)
            state = state.index_select(1, getattr(self, f"permutation_{layer}"))
        probabilities = state.abs().square()
        readings = []
        for wire in range(self.qubits):
            marginal = probabilities.reshape(len(state), 2 ** wire, 2, -1).sum((1, 3))
            readings.append(marginal[:, 0] - marginal[:, 1])
        return torch.stack(readings, dim=1)


class PauliReupload(nn.Module):
    """Dense-angle input, trainable local rotations and alternate CZ bonds.

    The product control executes the identical circuit with its CZ gates removed.
    Outputs are X, Y, Z and nearest-neighbour ZZ expectations, grouped by axis.
    """
    def __init__(self, qubits, layers, entangle=True):
        super().__init__()
        if not 2 <= qubits <= 20 or layers < 1:
            raise ValueError("Expected 2–20 wires and at least one layer")
        self.qubits = qubits
        self.entangle = entangle
        self.weights = nn.Parameter(torch.empty(layers, qubits, 3))
        nn.init.uniform_(self.weights, -0.3, 0.3)
        basis = torch.arange(1 << qubits)
        for parity in range(2):
            sign = torch.ones_like(basis, dtype=torch.int8)
            for wire in range(parity, qubits - 1, 2):
                both = ((basis >> (qubits - wire - 2)) & 3) == 3
                sign[both] *= -1
            self.register_buffer(f"bonds_{parity}", sign, persistent=False)

    def forward(self, features):
        angles = (torch.pi * features.tanh()).reshape(-1, self.qubits, 2)
        theta, phi = angles.unbind(-1)
        state = _dense_input(theta, phi)
        # A repeated upload of RZ(theta). Drop its unobservable global phase.
        phase = torch.exp(1j * theta)
        phase = _product_state(torch.stack((torch.ones_like(phase), phase), dim=-1))
        for index, layer in enumerate(self.weights):
            if index:
                state = state * phase
            matrices = _rot_matrix(*layer.unbind(-1))
            if self.qubits <= 6:
                # Applying a small shared matrix is fast for a batch; never
                # construct a 2**q by 2**q operator at large widths.
                unitary = matrices[0]
                for gate in matrices[1:]:
                    unitary = torch.kron(unitary, gate)
                state = state @ unitary.T
            else:
                for wire, gate in enumerate(matrices):
                    state = _rotate(state, wire, self.qubits, gate)
            if self.entangle:
                state = state * getattr(self, f"bonds_{index % 2}")

        probability = state.abs().square()
        xs, ys, zs, zzs = [], [], [], []
        for wire in range(self.qubits):
            halves = state.reshape(len(state), 1 << wire, 2, -1)
            coherence = (halves[:, :, 0].conj() * halves[:, :, 1]).sum((1, 2))
            xs.append(2 * coherence.real)
            ys.append(2 * coherence.imag)
            z = probability.reshape(len(state), 1 << wire, 2, -1)
            zs.append((z[:, :, 0] - z[:, :, 1]).sum((1, 2)))
            if wire < self.qubits - 1:
                pair = probability.reshape(len(state), 1 << wire, 4, -1).sum((1, 3))
            else:
                pair = probability.reshape(len(state), 2, -1, 2).sum(2).reshape(-1, 4)
            zzs.append(pair[:, 0] - pair[:, 1] - pair[:, 2] + pair[:, 3])
        return torch.stack(xs + ys + zs + zzs, dim=1)
