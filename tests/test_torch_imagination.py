"""Check rollout survival and replay resets on the PyTorch world-model path."""

import pytest


torch = pytest.importorskip("torch")

from supermimic_research.learning.torch_imagination import ObservationDynamics, imagined_loss


def test_sequence_loss_ignores_transitions_after_done():
    torch.manual_seed(8)
    model = ObservationDynamics(2, 1, 6)
    obs = torch.randn(3, 2, 2)
    action = torch.randn(3, 2, 1)
    successor = torch.randn(3, 2, 2)
    reward = torch.randn(3, 2)
    done = torch.tensor([[True, False], [False, False], [False, True]])
    terminated = torch.tensor([[True, False], [False, False], [False, False]])
    initial = model.sequence_loss(obs, action, successor, reward, terminated, done)
    successor[1:, 0] += 100
    reward[1:, 0] -= 100
    torch.testing.assert_close(model.sequence_loss(obs, action, successor, reward, terminated, done),
                               initial, rtol=0, atol=0)


def test_terminal_transition_reward_and_critic_tail_remain_differentiable():
    parameter = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    start = torch.ones((1, 1), dtype=torch.float64)

    def dynamics(state, action):
        return state + action, action[:, 0], torch.zeros((1, 2), dtype=state.dtype)

    def policy(state):
        return parameter.expand_as(state)

    def critic(state, action):
        return (state + action)[:, 0]

    result = imagined_loss(dynamics, start, policy, critic, steps=2, discount=.9, denominator=2.)
    survival = .9 / 4
    expected = -(.1 * (1 + survival) + survival**2 * 1.6)
    assert result.item() == pytest.approx(expected)
    result.backward()
    assert parameter.grad.item() == pytest.approx(-(.5 * (1 + survival) + 3 * survival**2))
