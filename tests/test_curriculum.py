import pytest

torch = pytest.importorskip("torch")

from ego2hand_rl.envs.curriculum import CurriculumCfg, ResetCurriculum, ResetStage


def test_promotion_checks_support_and_ignores_episodes_from_an_older_stage():
    cfg = CurriculumCfg((
        ResetStage(0., min_episodes=1, success_rate=1., min_airborne_support_fraction=.5),
        ResetStage(1., (.5, .8), min_episodes=1, success_rate=1.),
        ResetStage(1.),
    ))
    course = ResetCurriculum(cfg, 2, "cpu")
    rng = torch.Generator().manual_seed(42)
    ids = torch.arange(2)
    lengths = torch.tensor([10, 10])
    assert course.sample_frames(ids, lengths, rng).tolist() == [0, 0]

    first_done = torch.tensor([True, False])
    other_done = ~first_done
    no_failure = torch.zeros(2, dtype=torch.bool)
    # An early episode whose source has no qualifying airborne interval cannot pass a support gate.
    assert course.complete(first_done, no_failure)["Curriculum/success_rate"] == 0.
    assert course.stage == 0
    course.sample_frames(ids[:1], lengths[:1], rng)
    course.record_support((first_done, first_done))
    assert course.complete(first_done, no_failure)["Curriculum/success_rate"] == 1.
    assert course.stage == 1
    frame = int(course.sample_frames(ids[:1], lengths[:1], rng)[0])
    assert 5 <= frame < 8

    restored = ResetCurriculum(cfg, 2, "cpu")
    restored.load_state_dict(course.state_dict())
    assert restored.complete(other_done, no_failure) == {}
    assert restored.progress() == dict(stage=1, episodes=0, successes=0)
    restored.complete(first_done, no_failure)
    assert restored.stage == 2
