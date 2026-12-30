"""Run the whole thing from start to finish.

    python src/ingest.py --sample
    python src/run_demo.py              # uses the made-up sample
    python src/run_demo.py --data raw   # uses the real files, if you downloaded them

It saves the ranking to data/top_sponsors.csv and the numbers quoted in the
README to reports/demo.json.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from ingest import RAW, ROOT, SAMPLE, load_lca, load_uscis
from match import claude_reviewer, rank_postings, review_top
from sponsor_score import score_employers, small_sample_check, weight_check

REVIEWED = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=["sample", "raw"], default="sample")
    source = parser.parse_args().data
    folder = SAMPLE if source == "sample" else RAW

    uscis, filings = load_uscis(folder / "uscis"), load_lca(folder / "lca")
    scored = score_employers(uscis, filings)
    label = "made-up employers" if source == "sample" else "employers"
    print(f"Scored {len(scored):,} {label} with an approval in {uscis['fiscal_year'].max()}\n")

    columns = ["score", "reliability", "momentum", "cap_exempt", "role_fit", "recent_approvals", "state"]
    with pd.option_context("display.width", 140, "display.max_columns", None):
        print(scored.head(10)[columns].round(2).to_string())
    best = scored.iloc[0]
    print(f"\nWhy {best.name} is first: {best['reason']}.")

    small, stable = small_sample_check(scored), weight_check(scored)
    print(f"\nSmall samples: {small}")
    print(f"Weights:       {stable}")

    suffix = "" if source == "sample" else "_real"
    keep = ["name", "state", "score", "reliability", "momentum", "cap_exempt", "role_fit", "raw_rate",
            "decided", "recent_approvals", "target_filings", "filings", "target_wage", "reason"]  # fmt: skip
    scored.head(100)[keep].round(4).to_csv(ROOT / "data" / f"top_sponsors{suffix}.csv", lineterminator="\n")

    if source == "raw":
        return

    # Matching uses the made-up candidate and postings that come with the sample.
    postings = json.loads((SAMPLE / "postings.json").read_text(encoding="utf-8"))
    candidate = json.loads((SAMPLE / "candidate.json").read_text(encoding="utf-8"))
    ranked = rank_postings(candidate, postings)
    print(f"\nStep 1 compared {len(ranked)} postings with {candidate['name']}. Best five:")
    for row in ranked.head(5).itertuples():
        print(f"  {row.similarity:.2f}  {row.title}, missing: {', '.join(row.missing_skills) or 'nothing'}")

    if os.environ.get("ANTHROPIC_API_KEY"):
        reviewed = review_top(candidate, ranked, claude_reviewer(), REVIEWED)
        print(f"\nStep 2 reviewed the top {REVIEWED}. Best five:")
        for row in reviewed.head(5).itertuples():
            print(f"  {row.fit}  {row.title}: {row.why or row.problem}")
    else:
        print(f"\nStep 2 skipped: set ANTHROPIC_API_KEY to have a language model review the top {REVIEWED}.")

    a, b = scored.attrs["prior"]
    report = {
        "data": "made-up sample",
        "spellings_in_files": int(pd.concat([pd.read_csv(p) for p in (SAMPLE / "uscis").glob("*.csv")])["Employer"].nunique()),
        "employers_after_matching_names": int(uscis["employer"].nunique()),
        "employers_scored": len(scored),
        "average_approval_rate": round(a / (a + b), 4),
        "small_samples": small,
        "weights": stable,
        "postings_compared": len(ranked),
        "postings_sent_to_the_model": REVIEWED,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "demo.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
