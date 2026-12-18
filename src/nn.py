"""A small, dependency-free neural-network core.

Only NumPy is used.  The module implements the pieces the day is about:

* dense (fully connected) layers and their forward pass,
* activations with their analytic derivatives,
* losses paired with the task type,
* backpropagation through a stack of layers,
* an Adam optimiser that performs the actual weight updates.

Shapes are asserted locally so a silent broadcasting mistake fails loudly
instead of producing a plausible-looking wrong number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .rng import Rng

Array = np.ndarray


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------
def relu(z: Array) -> Array:
    """Elementwise ``max(0, z)``."""
    return np.maximum(z, 0.0)


def relu_backward(d_a: Array, z: Array) -> Array:
    """Gradient of ReLU: passes ``d_a`` where ``z > 0`` and blocks it elsewhere."""
    return d_a * (z > 0.0).astype(d_a.dtype)


def sigmoid(z: Array) -> Array:
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_backward(d_a: Array, a: Array) -> Array:
    """Gradient of sigmoid given its *output* ``a = sigmoid(z)``."""
    return d_a * a * (1.0 - a)


def softmax(z: Array) -> Array:
    """Row-wise softmax with the max-shift trick for stability."""
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def softmax_backward(d_a: Array, a: Array) -> Array:
    """Jacobian-vector product of the row-wise softmax."""
    return a * (d_a - np.sum(d_a * a, axis=1, keepdims=True))


def tanh(z: Array) -> Array:
    return np.tanh(z)


def tanh_backward(d_a: Array, a: Array) -> Array:
    """Gradient of tanh given its output ``a = tanh(z)``."""
    return d_a * (1.0 - a**2)


ACTIVATIONS = {
    "relu": (relu, relu_backward),
    "sigmoid": (sigmoid, sigmoid_backward),
    "softmax": (softmax, softmax_backward),
    "tanh": (tanh, tanh_backward),
    "linear": (lambda z: z, lambda d_a, z: d_a),
}

#: Activations whose backward pass is expressed in terms of their output.
OUTPUT_BASED_ACTIVATIONS = {"sigmoid", "softmax", "tanh"}


# ---------------------------------------------------------------------------
# Losses.  Each function takes LOGITS (not probabilities) for stability and
# returns (scalar loss, gradient w.r.t. the logits).
# ---------------------------------------------------------------------------
def binary_cross_entropy_with_logits(logits: Array, targets: Array) -> Tuple[float, Array]:
    """Binary cross-entropy from logits.

    ``loss = mean( max(z,0) - z*y + log(1 + exp(-|z|)) )``

    The ``max(z,0) + log1p(exp(-|z|))`` form equals ``log(1+exp(z))`` without
    overflowing for large ``|z|``, which is why the logit is never squashed
    before the loss is computed.
    """
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    if logits.shape != targets.shape:
        raise ValueError(f"logits {logits.shape} != targets {targets.shape}")

    n = logits.size
    per_row = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    loss = float(np.sum(per_row) / n)
    d_logits = (sigmoid(logits) - targets) / n
    return loss, d_logits.reshape(-1, 1)


def mean_squared_error(predictions: Array, targets: Array) -> Tuple[float, Array]:
    """MSE on probabilities - kept as the regression reference point."""
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    diff = predictions - targets
    return float(np.mean(diff**2)), (2.0 * diff / diff.size)


def softmax_cross_entropy_with_logits(logits: Array, class_index: Array) -> Tuple[float, Array]:
    """Categorical cross-entropy from logits (multi-class counterpart)."""
    logits = np.asarray(logits, dtype=np.float64)
    class_index = np.asarray(class_index, dtype=np.int64).reshape(-1)
    n = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_normaliser = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_normaliser
    loss = float(-np.mean(log_probs[np.arange(n), class_index]))
    d_logits = np.exp(log_probs)
    d_logits[np.arange(n), class_index] -= 1.0
    return loss, d_logits / n


#: Which loss belongs to which task, plus the output layer it pairs with.
#: This is the "loss matches the task" evidence in one place.
LOSS_SELECTION = {
    "binary_classification": {
        "output_activation": "sigmoid",
        "loss": "binary_cross_entropy_with_logits",
        "targets": "one 0/1 column",
        "predict": "probability of the positive class",
    },
    "multi_class_classification": {
        "output_activation": "softmax",
        "loss": "softmax_cross_entropy_with_logits",
        "targets": "one integer class index per row",
        "predict": "probability vector over classes",
    },
    "regression": {
        "output_activation": "linear",
        "loss": "mean_squared_error",
        "targets": "one real-valued column",
        "predict": "the real value",
    },
}


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------
@dataclass
class Dense:
    """``out = activation(X @ W + b)`` with the cache needed for backprop."""

    n_in: int
    n_out: int
    activation: str = "relu"
    W: Array = field(default=None, repr=False)  # type: ignore[assignment]
    b: Array = field(default=None, repr=False)  # type: ignore[assignment]
    z: Optional[Array] = field(default=None, repr=False)
    a_prev: Optional[Array] = field(default=None, repr=False)
    a: Optional[Array] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.W is None:
            raise ValueError("Dense.W must be supplied by the model initialiser")
        if self.b is None:
            raise ValueError("Dense.b must be supplied by the model initialiser")
        if self.W.shape != (self.n_in, self.n_out):
            raise ValueError(f"W shape {self.W.shape} != {(self.n_in, self.n_out)}")
        if self.b.shape != (self.n_out,):
            raise ValueError(f"b shape {self.b.shape} != {(self.n_out,)}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {self.activation!r}")

    # -- forward / backward -------------------------------------------------
    def forward(self, X: Array) -> Array:
        if X.ndim != 2 or X.shape[1] != self.n_in:
            raise ValueError(f"expected X of shape (batch, {self.n_in}), got {X.shape}")
        self.a_prev = X
        self.z = X @ self.W + self.b
        forward_fn = ACTIVATIONS[self.activation][0]
        self.a = forward_fn(self.z)
        return self.a

    def backward(self, d_a: Array, from_logits: bool = False) -> Tuple[Array, Array, Array]:
        """Return ``(dX, dW, db)`` for the upstream gradient ``d_a``.

        ``from_logits=True`` means ``d_a`` is already dLoss/dZ (the losses here
        differentiate through their own output activation), so the activation
        derivative must not be applied a second time.
        """
        if self.z is None:
            raise RuntimeError("forward must be called before backward")
        if from_logits:
            d_z = d_a
        else:
            backward_fn = ACTIVATIONS[self.activation][1]
            d_z = backward_fn(
                d_a, self.a if self.activation in OUTPUT_BASED_ACTIVATIONS else self.z
            )
        d_w = self.a_prev.T @ d_z
        d_b = d_z.sum(axis=0)
        d_x = d_z @ self.W.T
        return d_x, d_w, d_b


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MLP:
    """A stack of :class:`Dense` layers exposed as logits.

    ``forward`` returns the raw output (logits).  Losses accept logits, so the
    output activation is applied only when probabilities are wanted
    (``predict_proba``), which keeps the binary loss numerically stable.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        hidden_activation: str = "relu",
        output_activation: str = "sigmoid",
        seed: int = 0,
        initialisation: str = "he_normal",
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("need at least an input and an output layer")
        if any(size <= 0 for size in layer_sizes):
            raise ValueError("layer sizes must be positive")

        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.initialisation = initialisation
        self.seed = seed

        rng = Rng(seed)
        self.layers: List[Dense] = []
        for index, (n_in, n_out) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:])):
            is_output = index == len(self.layer_sizes) - 2
            # The output layer is kept LINEAR: ``forward`` must return logits,
            # because the losses own the output activation (log-sum-exp /
            # log-sigmoid). ``predict_proba`` applies it once, for inference.
            activation = "linear" if is_output else hidden_activation
            W, b = self._initialise(rng, n_in, n_out, is_output)
            self.layers.append(Dense(n_in, n_out, activation, W=W, b=b))

    def _initialise(
        self, rng: Rng, n_in: int, n_out: int, is_output: bool
    ) -> Tuple[Array, Array]:
        if self.initialisation == "he_normal":
            scale = np.sqrt(2.0 / n_in) if not is_output else np.sqrt(1.0 / n_in)
            W = np.array(
                [[rng.normal(0.0, scale) for _ in range(n_out)] for _ in range(n_in)],
                dtype=np.float64,
            )
        elif self.initialisation == "xavier":
            limit = np.sqrt(6.0 / (n_in + n_out))
            W = np.array(
                [[rng.uniform(-limit, limit) for _ in range(n_out)] for _ in range(n_in)],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"unknown initialisation {self.initialisation!r}")
        b = np.zeros(n_out, dtype=np.float64)
        return W, b

    # -- introspection ------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return int(sum(layer.W.size + layer.b.size for layer in self.layers))

    def shape_trace(self, batch_size: int) -> List[Dict[str, object]]:
        """Dimension trace of a forward pass, used by the README and tests."""
        rows: List[Dict[str, object]] = []
        width = self.layer_sizes[0]
        for index, layer in enumerate(self.layers, start=1):
            is_output = layer is self.layers[-1]
            rows.append(
                {
                    "layer": index,
                    "name": f"dense_{index}",
                    "activation": self.output_activation if is_output else layer.activation,
                    "linear_z": layer.activation == "linear",
                    "input_shape": (batch_size, layer.n_in),
                    "weight_shape": layer.W.shape,
                    "bias_shape": layer.b.shape,
                    "output_shape": (batch_size, layer.n_out),
                    "parameters": int(layer.W.size + layer.b.size),
                }
            )
            width = layer.n_out
        if width != self.layer_sizes[-1]:
            raise AssertionError("shape trace does not terminate at the output width")
        return rows

    # -- forward / backward -------------------------------------------------
    def forward(self, X: Array) -> Array:
        out = np.asarray(X, dtype=np.float64)
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, d_logits: Array) -> List[Tuple[Array, Array]]:
        """Backpropagate dLoss/dLogits and return per-layer ``(dW, db)``."""
        grads: List[Tuple[Array, Array]] = []
        d_a = d_logits
        n_layers = len(self.layers)
        for position in range(n_layers - 1, -1, -1):
            layer = self.layers[position]
            d_a, d_w, d_b = layer.backward(d_a, from_logits=position == n_layers - 1)
            grads.append((d_w, d_b))
        grads.reverse()
        return grads

    def predict_logits(self, X: Array) -> Array:
        return self.forward(X)

    def predict_proba(self, X: Array) -> Array:
        logits = self.forward(X)
        if self.output_activation == "sigmoid":
            return sigmoid(logits).reshape(-1)
        if self.output_activation == "softmax":
            return softmax(logits)
        return logits.reshape(-1)

    def predict(self, X: Array, threshold: float = 0.5) -> Array:
        if self.output_activation == "sigmoid":
            return (self.predict_proba(X) >= threshold).astype(np.int64)
        return np.argmax(self.predict_proba(X), axis=1)

    def input_gradient_wrt_logits(self, X: Array) -> Array:
        """d(output logit)/d(input) for each row, used for local explanations.

        The output activation is skipped on purpose: the attribution describes
        how the *log-odds* move, which is additive across features.
        """
        activations: List[Tuple[Dense, Array]] = []
        out = np.asarray(X, dtype=np.float64)
        for layer in self.layers:
            out = layer.forward(out)
            activations.append((layer, out))

        grad = np.ones_like(out)
        for position in range(len(activations) - 1, -1, -1):
            layer, a = activations[position]
            if position != len(activations) - 1:
                grad = ACTIVATIONS[layer.activation][1](grad, a)
            grad = grad @ layer.W.T
        return grad

    # -- flat parameter view (for gradient checking and serialisation) ------
    def get_params(self) -> Array:
        return np.concatenate([np.concatenate([layer.W.ravel(), layer.b.ravel()]) for layer in self.layers])

    def set_params(self, flat: Array) -> None:
        flat = np.asarray(flat, dtype=np.float64)
        if flat.size != self.n_parameters:
            raise ValueError(f"expected {self.n_parameters} parameters, got {flat.size}")
        offset = 0
        for layer in self.layers:
            n_w = layer.W.size
            layer.W = flat[offset : offset + n_w].reshape(layer.W.shape).copy()
            offset += n_w
            n_b = layer.b.size
            layer.b = flat[offset : offset + n_b].reshape(layer.b.shape).copy()
            offset += n_b

    def copy(self) -> "MLP":
        clone = MLP(
            self.layer_sizes,
            hidden_activation=self.hidden_activation,
            output_activation=self.output_activation,
            seed=self.seed,
            initialisation=self.initialisation,
        )
        clone.set_params(self.get_params())
        return clone

    # -- persistence --------------------------------------------------------
    def save(self, path) -> None:
        arrays = {}
        for index, layer in enumerate(self.layers):
            arrays[f"W{index}"] = layer.W
            arrays[f"b{index}"] = layer.b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path, layer_sizes: Sequence[int], **kwargs) -> "MLP":
        model = cls(layer_sizes, **kwargs)
        with np.load(path) as arrays:
            for index, layer in enumerate(model.layers):
                layer.W = arrays[f"W{index}"].copy()
                layer.b = arrays[f"b{index}"].copy()
        return model


# ---------------------------------------------------------------------------
# Gradient check
# ---------------------------------------------------------------------------
def numerical_gradient(
    loss_fn, model: MLP, X: Array, y: Array, epsilon: float = 1e-6
) -> Array:
    """Central-difference gradient of ``loss_fn`` over all parameters."""
    flat = model.get_params().copy()
    grad = np.zeros_like(flat)
    for index in range(flat.size):
        original = flat[index]

        flat[index] = original + epsilon
        model.set_params(flat)
        loss_plus = loss_fn(model, X, y)

        flat[index] = original - epsilon
        model.set_params(flat)
        loss_minus = loss_fn(model, X, y)

        grad[index] = (loss_plus - loss_minus) / (2.0 * epsilon)
        flat[index] = original

    model.set_params(flat)
    return grad


def analytic_gradient(loss_fn_and_grad, model: MLP, X: Array, y: Array, l2: float = 0.0) -> Array:
    """Flatten the gradients produced by one forward/backward pass."""
    logits = model.forward(X)
    _, d_logits = loss_fn_and_grad(logits, y)
    grads = model.backward(d_logits)
    flat = []
    for layer, (d_w, d_b) in zip(model.layers, grads):
        if l2:
            d_w = d_w + l2 * layer.W
        flat.append(d_w.ravel())
        flat.append(d_b.ravel())
    return np.concatenate(flat)


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------
class Adam:
    """Adam update rule: ``w -= lr * m_hat / (sqrt(v_hat) + eps)``.

    ``m`` is the running mean of the gradient, ``v`` the running mean of the
    squared gradient.  The bias correction divides by ``1 - beta**t`` because
    both moving averages start at zero and are therefore biased low early on.
    """

    def __init__(
        self,
        model: MLP,
        learning_rate: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        l2: float = 0.0,
    ) -> None:
        self.model = model
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.l2 = float(l2)
        self.m_w = [np.zeros_like(layer.W) for layer in model.layers]
        self.m_b = [np.zeros_like(layer.b) for layer in model.layers]
        self.v_w = [np.zeros_like(layer.W) for layer in model.layers]
        self.v_b = [np.zeros_like(layer.b) for layer in model.layers]
        self.t = 0

    def step(self, grads: List[Tuple[Array, Array]]) -> None:
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for index, (layer, (d_w, d_b)) in enumerate(zip(self.model.layers, grads)):
            if self.l2:
                d_w = d_w + self.l2 * layer.W
            self.m_w[index] = self.beta1 * self.m_w[index] + (1.0 - self.beta1) * d_w
            self.v_w[index] = self.beta2 * self.v_w[index] + (1.0 - self.beta2) * d_w**2
            self.m_b[index] = self.beta1 * self.m_b[index] + (1.0 - self.beta1) * d_b
            self.v_b[index] = self.beta2 * self.v_b[index] + (1.0 - self.beta2) * d_b**2

            m_w_hat = self.m_w[index] / bias1
            v_w_hat = self.v_w[index] / bias2
            m_b_hat = self.m_b[index] / bias1
            v_b_hat = self.v_b[index] / bias2

            layer.W -= self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)
            layer.b -= self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)
