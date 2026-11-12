"""Muon: momentum SGD whose update is orthogonalized with a Newton-Schulz iteration.

For 2D hidden weight matrices only; embeddings and gains go to AdamW. Following
Keller Jordan's reference implementation (github.com/KellerJordan/Muon).
"""

import torch


def zeropower_newtonschulz5(G, steps=5):
    """Approximately map G to the nearest semi-orthogonal matrix (U V^T of its SVD)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    # bf16 is fine (and fast) on Ampere+; older GPUs lack fast bf16 matmuls, so use fp32 there.
    dtype = torch.bfloat16 if G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8 else torch.float32
    X = G.to(dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return (X.T if transposed else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(g)
                buf = state["momentum"]
                buf.mul_(group["momentum"]).add_(g)
                g = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                update = zeropower_newtonschulz5(g, group["ns_steps"])
                # Scale so the update's RMS is roughly independent of the matrix shape.
                update *= max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
