"""Adaptive-step gradient ascent matching the C++ DME reference.

The optimizer mirrors `LocalizationDriftEstimator::Step` in
`DriftEstimation.cu:175-211`:

    if (iteration == 0 || score > last_score):
        save state, last_score = score, step *= 1.2, reject_count = 0
        # caller computes a fresh gradient
    else:
        if step < min_step or reject_count == max_rejects: stop
        # rollback to previous state, reuse previous gradient direction
        param <- prev_state
        step *= 0.5
        reject_count += 1
    param += step * grad   # gradient ASCENT (score is to be maximized)

The optimizer is a small state machine; the caller still owns the score and
gradient computation. This keeps `optim.py` independent of DME so it can be
unit-tested against trivial objectives.
"""
from __future__ import annotations

import torch
from torch import Tensor


class AdaptiveStepGD:
    """Adaptive-step gradient *ascent* for a single tensor parameter.

    Modifies `param` in place. Caller workflow per iteration:

        score = forward()                        # compute score (scalar float)
        compute_grad = optim.accept_or_reject(score)
        if optim.stopped:
            break
        if compute_grad:
            grad = backward(score)               # fresh gradient at current param
            optim.apply_step(grad)
        else:
            optim.apply_step()                   # rollback already happened; reuse stored grad
    """

    def __init__(
        self,
        param: Tensor,
        step_init: float = 1e-6,
        *,
        max_rejects: int = 10,
        min_step: float = 1e-16,
    ):
        self.param = param
        self.step = float(step_init)
        self.iteration = 0
        self.last_score: float | None = None
        self.reject_count = 0
        self.max_rejects = int(max_rejects)
        self.min_step = float(min_step)
        self.stop_reason: str | None = None

        self._prev_state = param.detach().clone()
        self._prev_grad = torch.zeros_like(param)

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None

    def accept_or_reject(self, score: float) -> bool:
        """Update internal state given the score at the current `param`.

        Returns True if the caller should now compute a fresh gradient and
        pass it to `apply_step(grad)`. Returns False on rejection — the
        caller should call `apply_step()` (no argument) to step using the
        previously stored gradient. Sets `self.stopped` if a stopping
        condition is hit.
        """
        improved = self.iteration == 0 or (self.last_score is not None and self.last_score < score)
        if improved:
            self._prev_state.copy_(self.param.detach())
            self.step *= 1.2
            self.last_score = score
            self.reject_count = 0
            return True

        # rejected
        if self.step < self.min_step:
            self.stop_reason = "min_step"
            return False
        if self.reject_count == self.max_rejects:
            self.stop_reason = "max_rejects"
            return False
        # rollback to the last accepted state and shrink
        self.param.data.copy_(self._prev_state)
        self.step *= 0.5
        self.reject_count += 1
        return False

    def apply_step(self, grad: Tensor | None = None) -> None:
        """Apply `param += step * grad`. Pass a fresh gradient on accept;
        omit (or pass `None`) on reject — the previous gradient is reused."""
        if grad is None:
            grad = self._prev_grad
        else:
            self._prev_grad.copy_(grad.detach())
        self.param.data.add_(grad, alpha=self.step)
        self.iteration += 1
