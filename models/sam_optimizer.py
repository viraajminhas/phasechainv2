"""Sharpness-Aware Minimization (SAM) optimizer wrapper.

Adapted from davda54/sam (the canonical PyTorch implementation, MIT licensed).
SAM (Foret et al. ICLR 2021) finds flatter minima by:
  step 1: perturb weights toward the local worst-case direction (within radius rho)
  step 2: compute the loss at the perturbed weights, then descend from there

Use in Lightning with manual optimization (automatic_optimization = False):

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        # First forward + backward + ascent to perturbed weights
        loss = self._compute_loss(batch)
        self.manual_backward(loss)
        opt.first_step(zero_grad=True)
        # Second forward + backward at perturbed weights
        loss2 = self._compute_loss(batch)
        self.manual_backward(loss2)
        opt.second_step(zero_grad=True)
        return loss

Cost: 2x the per-step compute of vanilla AdamW.
Memory: same as base optimizer.

Standard rho values: 0.05 for vision, 0.05 for audio (Atakanisik 2025).
"""

from __future__ import annotations
from typing import Iterable, Optional

import torch


class SAM(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        base_optimizer_cls: type,
        rho: float = 0.05,
        adaptive: bool = False,
        **base_kwargs,
    ):
        assert rho >= 0.0, f'rho must be non-negative, got {rho}'
        defaults = dict(rho=rho, adaptive=adaptive, **base_kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **base_kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group['rho'] / (grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is None:
                    continue
                # Perturbation: e_w = scale * grad (adaptive scales by |w|)
                e_w = (
                    (torch.pow(p, 2) if group['adaptive'] else 1.0)
                    * p.grad
                    * scale.to(p)
                )
                p.add_(e_w)
                self.state[p]['e_w'] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None or 'e_w' not in self.state[p]:
                    continue
                # Restore weights
                p.sub_(self.state[p]['e_w'])
        # Descent at restored weights with the perturbed gradient
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        # Convenience: do both SAM steps via closure (closure must do fwd+bwd)
        assert closure is not None, 'SAM.step() requires a closure'
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        # Norm of the per-parameter gradient vector concatenated
        device = self.param_groups[0]['params'][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group['adaptive'] else 1.0) * p.grad).norm(p=2).to(device)
                for group in self.param_groups
                for p in group['params']
                if p.grad is not None
            ]),
            p=2,
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
