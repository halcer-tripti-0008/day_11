"""The seeded generator: determinism, plausible distributions, and the leak columns."""

from __future__ import annotations

import pytest

from src import config
from src.rng import Rng


def test_same_seed_reproduces_the_stream():
    a, b = Rng(42), Rng(42)
    assert [a.random() for _ in range(20)] == [b.random() for _ in range(20)]


def test_different_seeds_differ():
    a, b = Rng(1), Rng(2)
    assert [a.random() for _ in range(10)] != [b.random() for _ in range(10)]


def test_random_stays_inside_the_unit_interval():
    rng = Rng(0)
    draws = [rng.random() for _ in range(2000)]
    assert all(0.0 <= value < 1.0 for value in draws)
    assert 0.4 < sum(draws) / len(draws) < 0.6


def test_normal_has_the_requested_moments():
    rng = Rng(11)
    draws = [rng.normal(5.0, 2.0) for _ in range(4000)]
    mean = sum(draws) / len(draws)
    variance = sum((value - mean) ** 2 for value in draws) / len(draws)
    assert abs(mean - 5.0) < 0.1
    assert abs(variance**0.5 - 2.0) < 0.15


def test_poisson_mean_matches_lambda():
    rng = Rng(3)
    draws = [rng.poisson(2.5) for _ in range(4000)]
    assert all(value >= 0 for value in draws)
    assert abs(sum(draws) / len(draws) - 2.5) < 0.12


def test_poisson_zero_lambda_and_validation():
    assert Rng(1).poisson(0.0) == 0
    with pytest.raises(ValueError):
        Rng(1).poisson(-1.0)


def test_randint_is_inclusive_and_bounded():
    rng = Rng(5)
    draws = [rng.randint(1, 6) for _ in range(600)]
    assert set(draws) == {1, 2, 3, 4, 5, 6}
    with pytest.raises(ValueError):
        rng.uniform(2.0, 1.0)


def test_choice_respects_weights():
    rng = Rng(9)
    draws = [rng.choice(["a", "b"], [0.9, 0.1]) for _ in range(1000)]
    share_a = draws.count("a") / len(draws)
    assert 0.86 < share_a < 0.94
    with pytest.raises(ValueError):
        rng.choice([])


def test_shuffle_is_a_permutation():
    rng = Rng(4)
    values = list(range(50))
    shuffled = values.copy()
    rng.shuffle(shuffled)
    assert sorted(shuffled) == values
    assert shuffled != values  # 50! possibilities; a fixed order would be a bug


def test_permutation_returns_every_index_once():
    permutation = Rng(8).permutation(25)
    assert sorted(permutation) == list(range(25))


def test_binomial_is_bounded():
    rng = Rng(2)
    draws = [rng.binomial(10, 0.3) for _ in range(200)]
    assert all(0 <= value <= 10 for value in draws)
    assert 2.0 < sum(draws) / len(draws) < 4.0
    with pytest.raises(ValueError):
        rng.binomial(10, 1.5)


def test_dataset_generation_uses_a_separate_stream():
    """The dataset seed is independent of the experiment seed by design."""
    assert config.DATASET_SEED != config.SEED
