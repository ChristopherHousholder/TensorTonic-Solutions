import torch
import torch.nn as nn

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    X = inputs
    Y = targets
    W = [w.clone() for w in weights]
    b = [bias.clone() for bias in biases]

    loss_history = []
    num_layers = len(W)

    for _ in range(steps):
        activations = [X]
        H = X
        for l in range(num_layers):
            H = torch.tanh(H @ W[l].T + b[l])
            activations.append(H)

        preds = H.squeeze(-1)

        loss = torch.sum((preds - Y) ** 2)
        loss_history.append(loss)

        dH = (2.0 * (preds - Y)).unsqueeze(-1)

        grad_W = [None] * num_layers
        grad_b = [None] * num_layers

        for l in reversed(range(num_layers)):
            H_curr = activations[l + 1]
            H_prev = activations[l]
            dZ = dH * (1.0 - H_curr ** 2)

            grad_W[l] = dZ.T @ H_prev
            grad_b[l] = torch.sum(dZ, dim=0)
            dH = dZ @ W[l]

        for l in range(num_layers):
            W[l] = W[l] - learning_rate * grad_W[l]
            b[l] = b[l] - learning_rate * grad_b[l]

    H = X
    for l in range(num_layers):
        H = torch.tanh(H @ W[l].T + b[l])
    final_preds = H.squeeze(-1)
    final_loss = torch.sum((final_preds - Y) ** 2)

    return final_preds, final_loss, W, b, loss_history
    pass
