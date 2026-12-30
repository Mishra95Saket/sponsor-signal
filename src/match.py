"""Match job postings to a candidate in two steps.

Step 1 compares the text of every posting with the candidate. It's fast, free
and runs on your own computer. Step 2 sends only the best few to a large language
model for a closer read. Step 2 is optional and needs an Anthropic API key.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SKILLS = (
    "SQL", "Python", "R", "SAS", "Excel", "Tableau", "Power BI", "Snowflake", "AWS", "Spark", "ETL",
    "Statistics", "Machine learning", "Forecasting", "Survival analysis", "Data validation", "Claims data",
    "HIPAA", "Java", "JavaScript", "Kubernetes", "SolidWorks", "AutoCAD", "QuickBooks", "GAAP",
    "Patient care", "Electronic health records",
)  # fmt: skip


def find_skills(text: str) -> set[str]:
    """Skills named in the text, matched as whole words."""
    found = set()
    for skill in SKILLS:
        # "R" has to be a capital letter on its own, or it would match half the page.
        flags = 0 if skill == "R" else re.IGNORECASE
        if re.search(rf"(?<![\w&]){re.escape(skill)}(?![\w&])", text, flags):
            found.add(skill)
    return found


def rank_postings(candidate: dict, postings: list[dict]) -> pd.DataFrame:
    """Step 1: score every posting by how much its wording has in common."""
    profile = candidate["summary"] + " Skills: " + ", ".join(candidate["skills"])
    vectors = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True).fit_transform(
        [profile, *(p["text"] for p in postings)]
    )
    has = find_skills(profile)
    table = pd.DataFrame(postings)
    table["similarity"] = (vectors[1:] @ vectors[0].T).toarray().ravel()
    table["missing_skills"] = [sorted(find_skills(p["text"]) - has) for p in postings]
    return table.sort_values("similarity", ascending=False, ignore_index=True)


REVIEW_FORMAT = {
    "type": "object",
    "properties": {
        "fit": {"type": "integer", "description": "How well the candidate fits, from 0 to 100"},
        "why": {"type": "string", "description": "One or two sentences, using only facts from the two texts"},
        "gaps": {"type": "array", "items": {"type": "string"}, "description": "What the posting asks for and the candidate doesn't show"},
    },
    "required": ["fit", "why", "gaps"],
    "additionalProperties": False,
}


def review_prompt(candidate: dict, posting: dict) -> str:
    return (
        "Judge how well this candidate fits this job. Use only what the two texts say. "
        "Don't assume skills or experience that aren't stated.\n\n"
        f"<candidate>\n{candidate['summary']}\nSkills: {', '.join(candidate['skills'])}\n</candidate>\n\n"
        f"<posting>\n{posting['title']}\n{posting['text']}\n</posting>"
    )


class ReviewFailed(Exception):
    """The model answered with something that can't be used."""


def claude_reviewer(client=None, model: str | None = None) -> Callable[[str], dict]:
    """Step 2's reviewer, using Claude. Reads the key from ANTHROPIC_API_KEY."""
    if client is None:
        import anthropic  # only needed for step 2

        client = anthropic.Anthropic()
    model = model or os.environ.get("SPONSOR_SIGNAL_MODEL", "claude-haiku-5-5")

    def ask(prompt: str) -> dict:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": REVIEW_FORMAT}},
        )
        if response.stop_reason != "end_turn":
            raise ReviewFailed(f"stopped early: {response.stop_reason}")
        texts = [block.text for block in response.content if block.type == "text"]
        try:
            return json.loads(texts[-1])
        except (IndexError, json.JSONDecodeError) as error:
            raise ReviewFailed("the answer wasn't valid JSON") from error

    return ask


def review_top(candidate: dict, ranked: pd.DataFrame, ask: Callable[[str], dict], top: int = 20) -> pd.DataFrame:
    """Step 2: a closer read of the best `top` postings and nothing else.

    `ask` takes a prompt and returns a dict with fit, why and gaps, so any model
    can be used. One bad answer doesn't stop the rest.
    """
    chosen = ranked.head(top).copy()
    rows = []
    for posting in chosen.to_dict("records"):
        try:
            answer = ask(review_prompt(candidate, posting))
            fit = int(answer["fit"])
            if not 0 <= fit <= 100:
                raise ReviewFailed(f"fit was {fit}, outside 0 to 100")
            rows.append({"fit": fit, "why": str(answer["why"]), "gaps": list(answer["gaps"]), "problem": ""})
        except (ReviewFailed, KeyError, TypeError, ValueError) as error:
            rows.append({"fit": None, "why": "", "gaps": [], "problem": str(error)})
    reviewed = pd.concat([chosen.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return reviewed.sort_values("fit", ascending=False, na_position="last", ignore_index=True)
