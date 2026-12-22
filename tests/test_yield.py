import numpy as np
import pytest

from oqe.yield_model import (ChipModel, CollisionRules, TrimModel, collisions,
                             optimize_frequencies, sample_frequencies, simulate_yield)


def chain(freqs, alpha=-300.0):
    return ChipModel(edges=[(i, i + 1) for i in range(len(freqs) - 1)], freqs_GHz=freqs, anharm_MHz=alpha)


def test_zero_spread_reproduces_targets():
    chip = chain([5.0, 5.1])
    f = sample_frequencies(chip, 0.0, 10)
    assert np.allclose(f, [[5.0, 5.1]] * 10)


def test_sigma_f_matches_half_sigma_R():
    chip = chain([5.0])
    f = sample_frequencies(chip, 0.02, 200000, np.random.default_rng(0))
    # f + Ec ~ (EJ)^1/2 -> relative spread of (f+Ec) is sigma_R/2
    assert np.std(f + 0.3) / 5.3 == pytest.approx(0.01, rel=0.02)


def test_degenerate_pair_always_collides():
    chip = chain([5.0, 5.005])
    flags = collisions(chip, chip.freqs_GHz[None, :])
    assert flags["degenerate"][0]


def test_well_designed_pair_is_clean_without_spread():
    chip = chain([5.15, 5.0])            # 150 MHz apart, inside straddling (|a|=300)
    res = simulate_yield(chip, 0.0, 100)
    assert res.yield_fraction == 1.0


def test_outside_straddling_fails():
    chip = chain([5.5, 5.0])             # 500 MHz apart > |alpha|
    assert simulate_yield(chip, 0.0, 10).failures_by_rule["straddling"] == 1.0


def test_yield_decreases_with_spread():
    chip = chain([4.8, 5.0, 5.2, 5.4], -285)
    ys = [simulate_yield(chip, s, 5000).yield_fraction for s in (0.005, 0.02, 0.05)]
    assert ys[0] > ys[1] > ys[2]


def test_trimming_never_raises_frequency_and_helps_yield():
    chip = chain([4.8, 5.0, 5.2, 5.4], -285)
    rng = np.random.default_rng(3)
    f = sample_frequencies(chip, 0.02, 2000, rng)
    ft = TrimModel(5.0).apply(chip, f, rng)
    assert np.all(ft <= np.maximum(f, chip.freqs_GHz + 0.05))
    assert simulate_yield(chip, 0.02, 5000, trim=TrimModel(5.0)).yield_fraction > \
        simulate_yield(chip, 0.02, 5000).yield_fraction


def test_optimizer_does_not_reduce_yield():
    chip = chain([4.8, 5.0, 5.2, 5.4], -285)
    best, trace = optimize_frequencies(chip, 0.02, n_samples=1000, passes=2, step_MHz=20)
    assert trace[-1] >= trace[0]
    assert all(b >= a - 1e-12 for a, b in zip(trace, trace[1:]))
