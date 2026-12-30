import json

import numpy as np
import pandas as pd
import pytest

from ingest import ROOT, load_lca, load_uscis
from sponsor_score import (
    WEIGHTS,
    adjusted_rate,
    fit_prior,
    looks_cap_exempt,
    momentum,
    role_fit,
    score_employers,
    small_sample_check,
    weight_check,
)


@pytest.fixture(scope="module")
def scored(sample):
    return score_employers(load_uscis(sample / "uscis"), load_lca(sample / "lca"))


def test_the_prior_finds_the_real_spread_despite_the_noise():
    rng = np.random.default_rng(5)
    decided = rng.integers(10, 80, 20_000)
    approved = rng.binomial(decided, rng.beta(18, 2, 20_000))
    a, b = fit_prior(approved, decided)
    assert a == pytest.approx(18, rel=0.1)
    assert b == pytest.approx(2, rel=0.1)


def test_one_approval_is_not_a_perfect_record():
    prior = (18.0, 2.0)
    one_of_one, many = adjusted_rate(1, 1, prior), adjusted_rate(495, 500, prior)
    assert one_of_one == pytest.approx(19 / 21)  # close to the 90% average, not 100%
    assert many > one_of_one


def test_momentum_reads_direction():
    trend = momentum(pd.DataFrame([[5, 5, 5], [2, 6, 20], [20, 6, 2]], index=["flat", "up", "down"]))
    assert trend["flat"] == pytest.approx(0.5)
    assert trend["up"] > 0.8 and trend["down"] < 0.2


def test_fifty_filings_beat_one_perfect_match():
    jobs = ["15-2051"] * 50 + ["15-1252"] * 50 + ["15-2051"]
    fit = role_fit(pd.DataFrame({"employer": ["BIG"] * 100 + ["TINY"], "job_code": jobs, "yearly_wage": 1.0}))
    assert fit.loc["BIG", "role_fit"] > fit.loc["TINY", "role_fit"]


def test_the_cap_exempt_guess_uses_the_name_only():
    assert looks_cap_exempt("EXAMPLE STATE UNIVERSITY")
    assert looks_cap_exempt("SAMPLE MEDICAL CENTER")
    assert not looks_cap_exempt("DEMO SOFTWARE")


def test_scores_are_the_weighted_parts(scored):
    parts = 100 * sum(scored[name] * weight for name, weight in WEIGHTS.items())
    np.testing.assert_allclose(scored["score"], parts)
    assert sum(WEIGHTS.values()) == pytest.approx(1)
    assert scored["score"].between(0, 100).all()
    assert scored["score"].is_monotonic_decreasing
    assert (scored["recent_approvals"] > 0).all()


def test_the_readme_numbers_still_hold(scored):
    saved = json.loads((ROOT / "reports" / "demo.json").read_text(encoding="utf-8"))
    assert small_sample_check(scored) == saved["small_samples"]
    assert weight_check(scored) == saved["weights"]
    small, weights = saved["small_samples"], saved["weights"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quoted = [
        f"{saved['spellings_in_files']:,} spellings",
        f"{saved['employers_after_matching_names']:,} employers",
        f"{small['employers_with_a_perfect_raw_rate']} employers had a perfect approval rate",
        f"{small['of_those_with_under_5_decisions']} had fewer than five decisions",
        f"The sample has {saved['postings_compared']} postings",
        f"reads only the best {saved['postings_sent_to_the_model']}",
        f"at least {small['fewest_decisions_in_top_100_after_adjusting']} decisions",
        f"{weights['average_kept_when_each_weight_moves_up_to_half']:.0f} of the top 25 stay",
        f"only {weights['kept_without_the_cap_exempt_part']} stay",
    ]
    assert [text for text in quoted if text not in readme] == []
    assert small["top_100_after_adjusting_with_under_5_decisions"] == 0
    assert weights["cap_exempt_in_top"] == 25
