"""Score employers on how likely they look to sponsor an H-1B for your kind of job.

    score = 100 x (0.30 x reliability + 0.20 x momentum + 0.30 x cap-exempt + 0.20 x role fit)

Every part runs from 0 to 1, and the weights are a judgment call. They aren't
learned from data. `weight_check` shows how much the ranking depends on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHTS = {"reliability": 0.30, "momentum": 0.20, "cap_exempt": 0.30, "role_fit": 0.20}

# Job codes from the federal occupation list. Change these for another field.
TARGET_JOBS = {
    "15-2051": "Data Scientists",
    "15-2041": "Statisticians",
    "15-2031": "Operations Research Analysts",
    "13-1111": "Management Analysts",
    "15-1211": "Computer Systems Analysts",
}

CAP_EXEMPT_WORDS = (
    "UNIVERSITY",
    "COLLEGE",
    "INSTITUTE OF TECHNOLOGY",
    "RESEARCH INSTITUTE",
    "NATIONAL LABORATORY",
    "SCHOOL OF MEDICINE",
    "MEDICAL CENTER",
    "HEALTH SYSTEM",
    "HOSPITAL",
)

MIN_DECISIONS_FOR_PRIOR = 10


def fit_prior(approved: np.ndarray, decided: np.ndarray) -> tuple[float, float]:
    """Learn the spread of approval rates across employers, as a Beta(a, b).

    Employers' raw rates differ for two reasons: some really are better, and
    small counts are noisy. This takes the noise out of the spread first, so the
    prior reflects real differences. Only employers with at least 10 decisions
    are used.
    """
    enough = decided >= MIN_DECISIONS_FOR_PRIOR
    if enough.sum() < 2:
        raise ValueError(f"Need at least 2 employers with {MIN_DECISIONS_FOR_PRIOR} or more decisions")
    rate = approved[enough] / decided[enough]
    mean, spread = rate.mean(), rate.var(ddof=1)
    noise = (1.0 / decided[enough]).mean()
    real_spread = (spread - mean * (1 - mean) * noise) / (1 - noise)
    real_spread = np.clip(real_spread, 1e-6, 0.99 * mean * (1 - mean))
    strength = mean * (1 - mean) / real_spread - 1
    return float(mean * strength), float((1 - mean) * strength)


def adjusted_rate(approved, decided, prior: tuple[float, float]):
    """Approval rate pulled toward the overall average, most for small counts."""
    a, b = prior
    return (approved + a) / (decided + a + b)


def momentum(yearly_approvals: pd.DataFrame) -> pd.Series:
    """0.5 means flat, above it means growing. One column per year, in order.

    The slope is taken on log(1 + approvals), so growing from 5 to 10 counts
    about the same as growing from 200 to 400.
    """
    logs = np.log1p(yearly_approvals.to_numpy(dtype=float))
    years = np.arange(logs.shape[1]) - (logs.shape[1] - 1) / 2
    slope = logs @ years / (years @ years)
    return pd.Series(1 / (1 + np.exp(-2 * slope)), index=yearly_approvals.index)


def looks_cap_exempt(employer: str) -> bool:
    """A guess from the employer's name. It will be wrong sometimes.

    Many hospitals and some colleges aren't exempt, and exempt nonprofits often
    have names that give no hint. Always check before relying on this.
    """
    return any(word in employer for word in CAP_EXEMPT_WORDS)


def role_fit(filings: pd.DataFrame, target_jobs=TARGET_JOBS) -> pd.DataFrame:
    """How much of an employer's hiring is in the target jobs.

    Half is the share of its filings and half is the number, on a log scale. An
    employer with one perfect filing shouldn't beat one with fifty.
    """
    wanted = filings["job_code"].isin(list(target_jobs))
    table = pd.DataFrame(
        {
            "filings": filings.groupby("employer").size(),
            "target_filings": wanted.groupby(filings["employer"]).sum(),
            "target_wage": filings[wanted].groupby("employer")["yearly_wage"].median(),
        }
    )
    share = table["target_filings"] / table["filings"]
    most = np.log1p(table["target_filings"].max())
    volume = np.log1p(table["target_filings"]) / most if most > 0 else 0.0
    return table.assign(role_fit=0.5 * share + 0.5 * volume)


def combine(parts: pd.DataFrame, weights=WEIGHTS) -> pd.Series:
    total = sum(weights.values())
    return 100 * sum(parts[name] * weight / total for name, weight in weights.items())


def _reason(row) -> str:
    trend = "growing" if row.momentum > 0.55 else "shrinking" if row.momentum < 0.45 else "steady"
    facts = [
        "name suggests it may be cap-exempt" if row.cap_exempt else "",
        f"{row.reliability:.1%} adjusted approval rate from {row.decided:,} decisions",
        f"{trend} approvals",
        f"{row.recent_approvals:,} approved in the latest year",
        f"{row.target_filings:,} of {row.filings:,} filings in your job group" if row.filings else "no filings to judge fit",
    ]
    return "; ".join(f for f in facts if f)


def score_employers(uscis: pd.DataFrame, filings: pd.DataFrame, weights=WEIGHTS, target_jobs=TARGET_JOBS) -> pd.DataFrame:
    """One row per employer with at least one approval in the latest year, best first."""
    uscis = uscis.assign(
        approved=uscis["initial_approvals"] + uscis["continuing_approvals"],
        denied=uscis["initial_denials"] + uscis["continuing_denials"],
    )
    latest = uscis["fiscal_year"].max()
    table = uscis.groupby("employer").agg(
        name=("name", "first"), state=("state", "first"), approved=("approved", "sum"), denied=("denied", "sum")
    )
    table["decided"] = table["approved"] + table["denied"]
    table["raw_rate"] = table["approved"] / table["decided"]
    prior = fit_prior(table["approved"].to_numpy(), table["decided"].to_numpy())

    years = range(int(uscis["fiscal_year"].min()), int(latest) + 1)
    yearly = uscis.pivot_table(index="employer", columns="fiscal_year", values="initial_approvals", aggfunc="sum")
    yearly = yearly.reindex(columns=years).fillna(0)
    recent = uscis[uscis["fiscal_year"] == latest].set_index("employer")["approved"]

    table["reliability"] = adjusted_rate(table["approved"], table["decided"], prior)
    table["momentum"] = momentum(yearly)
    table["cap_exempt"] = [float(looks_cap_exempt(e)) for e in table.index]
    table = table.join(role_fit(filings, target_jobs))
    table["recent_approvals"] = recent.reindex(table.index).fillna(0).astype(int)
    for column in ("role_fit", "filings", "target_filings"):
        table[column] = table[column].fillna(0)
    table = table.astype({"filings": int, "target_filings": int})

    table["score"] = combine(table, weights)
    table["reason"] = [_reason(row) for row in table.itertuples()]
    table.attrs["prior"] = prior
    ranked = table[table["recent_approvals"] > 0].sort_values(["score", "decided"], ascending=False)
    ranked.attrs["prior"] = prior
    return ranked


def small_sample_check(scored: pd.DataFrame, few: int = 5, top: int = 100) -> dict:
    """What the adjustment does to employers with only a handful of decisions."""
    perfect = scored[scored["raw_rate"] == 1.0]
    best = scored.nlargest(top, "reliability")
    return {
        "employers_with_a_perfect_raw_rate": len(perfect),
        f"of_those_with_under_{few}_decisions": int((perfect["decided"] < few).sum()),
        f"top_{top}_after_adjusting_with_under_{few}_decisions": int((best["decided"] < few).sum()),
        f"fewest_decisions_in_top_{top}_after_adjusting": int(best["decided"].min()),
    }


def weight_check(scored: pd.DataFrame, top: int = 25, tries: int = 1_000, seed: int = 0) -> dict:
    """How many of the top employers stay there when the weights change."""
    rng = np.random.default_rng(seed)
    baseline = set(scored.nlargest(top, "score").index)

    def kept(weights) -> int:
        return len(baseline & set(combine(scored, weights).nlargest(top).index))

    nudged = [kept({k: v * rng.uniform(0.5, 1.5) for k, v in WEIGHTS.items()}) for _ in range(tries)]
    return {
        "top": top,
        "average_kept_when_each_weight_moves_up_to_half": round(float(np.mean(nudged)), 1),
        "kept_without_the_cap_exempt_part": kept({**WEIGHTS, "cap_exempt": 0.0}),
        "cap_exempt_in_top": int(scored.nlargest(top, "score")["cap_exempt"].sum()),
        "cap_exempt_share_of_all": round(float(scored["cap_exempt"].mean()), 4),
    }
