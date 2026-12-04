from types import SimpleNamespace

import pytest


def test_parallel_ppo_normalization_counts_shared_history_once(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("rsl_rl")
    import torch.distributed as dist
    from rsl_rl.modules.normalization import EmpiricalNormalization

    from ego2hand_rl.rl.algorithms.distributed import ObservationMoments

    baseline = torch.tensor([[1.0, -1.0], [3.0, 2.0]])
    local = torch.tensor([[3.0, 6.0], [3.0, 9.0]])
    remote = torch.tensor([[7.0, -2.0], [9.0, 3.0]])

    def normalizer():
        norm = EmpiricalNormalization(2)
        norm.update(baseline)
        return norm

    actor, critic, peer = normalizer(), normalizer(), normalizer()
    runner = SimpleNamespace(actor=SimpleNamespace(obs_normalizer=actor),
                             critic=SimpleNamespace(obs_normalizer=critic))
    moments = ObservationMoments(runner)
    initial = moments._moments(peer)
    actor.update(local)
    critic.update(local)
    peer.update(remote)
    monkeypatch.setattr(dist, "all_reduce", lambda delta: delta.add_(moments._moments(peer) - initial))
    moments.synchronize()

    expected = normalizer()
    expected.update(torch.cat((local, remote)))
    for norm in (actor, critic):
        assert norm.count.item() == 6
        torch.testing.assert_close(norm.mean, expected.mean)
        torch.testing.assert_close(norm.std, expected.std)
