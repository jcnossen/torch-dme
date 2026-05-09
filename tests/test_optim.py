"""Tests for the adaptive-step gradient-ascent optimizer.

We use a trivial objective (concave quadratic) so we can reason about every
accept/reject step independently of DME.
"""
from __future__ import annotations

import torch

from torch_dme.optim import AdaptiveStepGD


def _quadratic_score(x: torch.Tensor) -> torch.Tensor:
    """Concave: maximum at x=target."""
    target = torch.tensor([1.0, -2.0, 0.5])
    return -((x - target) ** 2).sum()


def _run(x: torch.Tensor, n_iters: int, step_init: float) -> AdaptiveStepGD:
    optim = AdaptiveStepGD(x, step_init=step_init)
    for _ in range(n_iters):
        if optim.stopped:
            break
        # forward
        x_eval = x.detach().clone().requires_grad_(True)
        score = _quadratic_score(x_eval)
        compute_grad = optim.accept_or_reject(score.item())
        if optim.stopped:
            break
        if compute_grad:
            score.backward()
            optim.apply_step(x_eval.grad)
        else:
            optim.apply_step()
    return optim


def test_converges_to_optimum():
    x = torch.tensor([5.0, 5.0, 5.0])
    optim = _run(x, n_iters=200, step_init=0.01)
    target = torch.tensor([1.0, -2.0, 0.5])
    assert torch.allclose(x, target, atol=1e-4)


def test_step_grows_on_success():
    x = torch.tensor([0.0, 0.0, 0.0])
    optim = AdaptiveStepGD(x, step_init=0.01)

    # First call: iteration 0 always accepts.
    x_eval = x.detach().clone().requires_grad_(True)
    score = _quadratic_score(x_eval)
    assert optim.accept_or_reject(score.item()) is True
    assert optim.step == pytest_approx(0.012)  # 0.01 * 1.2
    score.backward()
    optim.apply_step(x_eval.grad)

    # Second call: should also be an improvement (we moved toward the optimum).
    x_eval = x.detach().clone().requires_grad_(True)
    score = _quadratic_score(x_eval)
    assert optim.accept_or_reject(score.item()) is True
    assert optim.step == pytest_approx(0.012 * 1.2)


def test_step_shrinks_on_rejection_and_rolls_back():
    x = torch.tensor([1.0, -2.0, 0.5])  # already at the optimum
    optim = AdaptiveStepGD(x, step_init=1.0)

    # Iter 0: accepted unconditionally.
    x_eval = x.detach().clone().requires_grad_(True)
    score0 = _quadratic_score(x_eval)
    assert optim.accept_or_reject(score0.item()) is True
    score0.backward()
    optim.apply_step(x_eval.grad)
    # gradient at the optimum is zero, so x is unchanged
    assert torch.allclose(x, torch.tensor([1.0, -2.0, 0.5]))

    # Manually perturb x to a worse score
    x.data.add_(torch.tensor([2.0, 0.0, 0.0]))  # x = (3, -2, 0.5), score is now lower
    x_eval = x.detach().clone().requires_grad_(True)
    bad_score = _quadratic_score(x_eval)
    assert bad_score.item() < score0.item()

    accepted = optim.accept_or_reject(bad_score.item())
    assert accepted is False  # rejection
    assert optim.step == pytest_approx(1.2 * 0.5)  # grew to 1.2, then halved
    # rollback: x should be back to the optimum
    assert torch.allclose(x, torch.tensor([1.0, -2.0, 0.5]))
    assert optim.reject_count == 1


def test_stops_after_max_rejects():
    x = torch.tensor([1.0])  # not at optimum (target is 1.0 for component 0; equal here)
    optim = AdaptiveStepGD(x, step_init=1.0, max_rejects=3)

    # Iter 0 accept (score = 0)
    optim.accept_or_reject(0.0)
    optim.apply_step(torch.tensor([0.0]))

    # Now reject repeatedly with worse scores
    for k in range(3):
        accepted = optim.accept_or_reject(-1.0 - k)
        assert accepted is False
        if k < 2:
            assert not optim.stopped
            optim.apply_step()
        else:
            # On the 3rd rejection (reject_count was 2, now would become 3 == max_rejects)
            # Actually let's trace: reject_count starts at 0. After first reject it becomes 1.
            # After second, 2. The third call sees reject_count == 2, which is < 3, so it
            # increments to 3. But our condition is `reject_count == max_rejects` BEFORE incrementing,
            # so the 4th rejection would trigger stop.
            optim.apply_step()

    # Fourth rejection -> reject_count == 3 == max_rejects -> stop
    assert optim.accept_or_reject(-100.0) is False
    assert optim.stopped
    assert optim.stop_reason == "max_rejects"


def test_stops_when_step_below_min():
    x = torch.tensor([0.0])
    optim = AdaptiveStepGD(x, step_init=1e-15, min_step=1e-14)

    # Iter 0 accept
    optim.accept_or_reject(0.0)
    optim.apply_step(torch.tensor([0.0]))

    # Now reject -> step *= 0.5, becomes 6e-16 < 1e-14? Wait initial step grew to 1.2e-15.
    # On reject, step *= 0.5 -> 6e-16, which is below 1e-14? Actually 6e-16 < 1e-14 yes.
    # But the check happens BEFORE the rejection actually shrinks: if step < min_step.
    # step is currently 1.2e-15 < 1e-14 -> stop immediately.
    assert optim.accept_or_reject(-1.0) is False
    assert optim.stopped
    assert optim.stop_reason == "min_step"


# minimal pytest-approx replacement so the test file is self-contained
def pytest_approx(value, abs_tol=1e-9):
    class A:
        def __eq__(self, other):
            return abs(other - value) < abs_tol

    return A()
