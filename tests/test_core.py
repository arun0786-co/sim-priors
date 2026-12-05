import numpy as np

from simpriors.creature import ALTERED, DIM, HI, LO, NATURAL, build_xml, simulate
from simpriors.llm import LLMArm, base_prompt, drive, hill_prompt, parse
from simpriors.sampler import FakeSampler
from simpriors.search import run_cma, run_random
from simpriors.task import counterfactual_view, make_task, natural_view


def test_sim_deterministic():
    x = (LO + HI) / 2
    a, ok = simulate(x, NATURAL)
    b, _ = simulate(x, NATURAL)
    assert ok and a == b


def test_zero_amplitude_barely_moves():
    x = (LO + HI) / 2
    x[8] = x[9] = 0.0  # hip and knee amplitude
    f, ok = simulate(x, NATURAL)
    assert ok and abs(f) < 0.05


def test_physics_changes_outcome():
    x = (LO + HI) / 2
    assert simulate(x, NATURAL)[0] != simulate(x, ALTERED)[0]
    assert "gravity=\"0 0 -1.6200\"" in build_xml(x, ALTERED)


def test_views_roundtrip():
    rng = np.random.default_rng(0)
    for v in (natural_view(), counterfactual_view()):
        x = rng.uniform(LO, HI)
        assert np.allclose(v.to_physical(v.to_shown(x)), x)
        s = rng.uniform(v.lo, v.hi)
        assert np.allclose(v.to_shown(v.to_physical(s)), s)


def test_counterfactual_hides_names_and_is_fixed():
    a, b = counterfactual_view(), counterfactual_view()
    assert a.keys == [f"p{i + 1}" for i in range(DIM)]
    assert np.array_equal(a.order, b.order) and np.array_equal(a.flip, b.flip)
    assert sorted(a.order.tolist()) == list(range(DIM))
    text = base_prompt(a)[1]["content"]
    assert "gait_frequency" not in text and "torso" not in text


def test_shown_center_maps_to_physical_center():
    # cma starts at the shown center, so both versions start at the same design
    for v in (natural_view(), counterfactual_view()):
        assert np.allclose(v.to_physical((v.lo + v.hi) / 2), (LO + HI) / 2)


def test_parse():
    v = natural_view()
    s = (v.lo + v.hi) / 2
    import json

    good = "here: " + json.dumps(dict(zip(v.keys, map(float, s))))
    assert np.allclose(parse(good, v), s)
    assert parse("no json", v) is None
    assert parse('{"torso_length": 0.3}', v) is None
    big = json.dumps(dict(zip(v.keys, [1e6] * DIM)))
    assert np.allclose(parse(big, v), v.hi)


def test_random_and_cma_budget():
    for fn in (run_random, run_cma):
        t = make_task("natural")
        tr = fn(t, 20, seed=0)
        assert len(tr.f) == 20 and t.calls == 20
        assert tr.best == list(np.maximum.accumulate(tr.f))


def test_llm_arms_with_fake_sampler():
    for mode in ("iid", "hill", "shuffled"):
        t = make_task("counterfactual")
        arm = LLMArm(t, mode, budget=12, seed=0, batch=4)
        drive([arm], FakeSampler(t.view, seed=1, bad_every=5))
        assert len(arm.trace.f) == 12 and t.calls == 12
        assert arm.parse_fail > 0 and arm.tokens == 100 * arm.attempts
        assert arm.trace.tokens == sorted(arm.trace.tokens)
        if mode == "shuffled":
            assert sorted(arm.reported) == sorted(arm.true)
        else:
            assert arm.reported == arm.true


def test_shuffled_permutation_is_mixed():
    t = make_task("natural")
    arm = LLMArm(t, "shuffled", budget=40, seed=3, batch=8)
    drive([arm], FakeSampler(t.view, seed=2))
    assert sorted(arm.reported) == sorted(arm.true)
    assert arm.reported != arm.true


def test_hill_prompt_shows_best_first():
    v = natural_view()
    hist = [(v.lo, 0.1), (v.hi, 0.9), ((v.lo + v.hi) / 2, 0.5)]
    text = hill_prompt(v, hist, k=2)[1]["content"]
    assert text.index("score 0.900") < text.index("score 0.500")
    assert "score 0.100" not in text


def test_local_path_passthrough(tmp_path):
    from simpriors.sampler import local_path

    assert local_path("nobody/no-such-model") == "nobody/no-such-model"
    assert local_path(str(tmp_path)) == str(tmp_path)
