"""Read the two federal data files, or create a made-up sample in the same layout.

    python src/ingest.py --sample

The sample goes to data/sample/. To use the real files, see data/README.md.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
RAW = ROOT / "data" / "raw"
SEED = 2026

# ---------------------------------------------------------------- names

_LEGAL_ENDINGS = {
    "INC", "INCORPORATED", "LLC", "CORP", "CORPORATION", "CO", "COMPANY",
    "LTD", "LIMITED", "LP", "LLP", "PLLC", "PC",
}  # fmt: skip
_SHORT_FORMS = {
    "UNIV": "UNIVERSITY",
    "CTR": "CENTER",
    "HOSP": "HOSPITAL",
    "INST": "INSTITUTE",
    "INTL": "INTERNATIONAL",
    "SVCS": "SERVICES",
}


def normalize_employer(name: str) -> str:
    """Reduce the many spellings of an employer's name to one.

    "The Ohio State University", "OHIO ST UNIV" and "Ohio State University, Inc."
    all become "OHIO STATE UNIVERSITY". This only fixes spelling. It can't tell
    that a hospital belongs to a university, or that two names share an owner.
    """
    text = re.split(r"\b(?:DBA|D/B/A)\b", str(name).upper())[0]
    words = re.sub(r"[^A-Z0-9 ]", " ", text.replace("&", " AND ").replace("'", "")).split()
    words = [_SHORT_FORMS.get(word, word) for word in words]
    # "ST" means "state" in front of "university". Elsewhere it may be "saint".
    words = [
        "STATE" if word == "ST" and words[i + 1 : i + 2] == ["UNIVERSITY"] else word
        for i, word in enumerate(words)
    ]
    if len(words) > 1 and words[-1] == "THE":
        words.pop()
    if len(words) > 1 and words[0] == "THE":
        words = words[1:]
    while len(words) > 1 and words[-1] in _LEGAL_ENDINGS:
        words.pop()
    return " ".join(words)


# ---------------------------------------------------------------- loading


def _columns(frame: pd.DataFrame, wanted: dict[str, tuple[str, ...]], source: str) -> pd.DataFrame:
    """Pick columns by name, ignoring case, spaces and punctuation.

    The government changes its headings from year to year ("Initial Approvals"
    in 2019, "Initial Approval" in 2023), so each column can have several names.
    """
    found = {re.sub(r"[^A-Z0-9]", "", str(c).upper()): c for c in frame.columns}
    picked = {}
    for name, options in wanted.items():
        match = next((found[o] for o in options if o in found), None)
        if match is None:
            raise ValueError(f"{source} has no column for {name}. It has: {', '.join(map(str, frame.columns))}")
        picked[name] = frame[match]
    return pd.DataFrame(picked)


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str)
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig", encoding_errors="replace")


def _files(folder: Path) -> list[Path]:
    files = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in {".csv", ".xlsx", ".xls"})
    if not files:
        raise FileNotFoundError(f"No data files in {folder}. Run: python src/ingest.py --sample")
    return files


def _numbers(column: pd.Series) -> pd.Series:
    return pd.to_numeric(column.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def _most_common(values: pd.Series):
    counts = values.dropna().value_counts()
    return counts.index[0] if len(counts) else ""


def load_uscis(folder: Path) -> pd.DataFrame:
    """H-1B decisions, one row per employer per fiscal year."""
    wanted = {
        "fiscal_year": ("FISCALYEAR",),
        "name": ("EMPLOYER",),
        "initial_approvals": ("INITIALAPPROVALS", "INITIALAPPROVAL"),
        "initial_denials": ("INITIALDENIALS", "INITIALDENIAL"),
        "continuing_approvals": ("CONTINUINGAPPROVALS", "CONTINUINGAPPROVAL"),
        "continuing_denials": ("CONTINUINGDENIALS", "CONTINUINGDENIAL"),
        "state": ("STATE",),
    }
    rows = pd.concat([_columns(_read(p), wanted, p.name) for p in _files(folder)], ignore_index=True)
    rows = rows.dropna(subset=["name"])
    counts = [c for c in wanted if c.endswith(("approvals", "denials"))]
    for column in counts:
        rows[column] = _numbers(rows[column]).fillna(0).astype(int)
    rows["fiscal_year"] = _numbers(rows["fiscal_year"]).astype(int)
    rows["employer"] = rows["name"].map(normalize_employer)
    totals = rows.groupby(["employer", "fiscal_year"], as_index=False)[counts].sum()
    details = rows.groupby("employer").agg(name=("name", _most_common), state=("state", _most_common))
    return totals.merge(details, left_on="employer", right_index=True)


_YEARLY = {"YEAR": 1, "MONTH": 12, "BI-WEEKLY": 26, "WEEK": 52, "HOUR": 2080}


def load_lca(folder: Path) -> pd.DataFrame:
    """Certified H-1B labor condition applications, one row each."""
    wanted = {
        "status": ("CASESTATUS",),
        "visa": ("VISACLASS",),
        "name": ("EMPLOYERNAME",),
        "job_title": ("JOBTITLE",),
        "job_code": ("SOCCODE",),
        "wage": ("WAGERATEOFPAYFROM",),
        "wage_unit": ("WAGEUNITOFPAY",),
    }
    rows = pd.concat([_columns(_read(p), wanted, p.name) for p in _files(folder)], ignore_index=True)
    # Exact match on purpose: "H-1B1 Chile" and "H-1B1 Singapore" are other visas.
    rows = rows[(rows["status"].str.strip().str.upper() == "CERTIFIED") & (rows["visa"].str.strip() == "H-1B")]
    rows = rows.dropna(subset=["name", "job_code"]).copy()
    rows["employer"] = rows["name"].map(normalize_employer)
    rows["job_code"] = rows["job_code"].str.strip().str[:7]  # 15-2051.00 -> 15-2051
    rows["yearly_wage"] = _numbers(rows["wage"]) * rows["wage_unit"].str.strip().str.upper().map(_YEARLY)
    return rows[["employer", "job_title", "job_code", "yearly_wage"]].reset_index(drop=True)


# ---------------------------------------------------------------- made-up sample

YEARS = range(2021, 2026)

# kind: share of employers, name pattern, typical petitions a year (log scale),
# approval odds (Beta), share of filings in data and analysis jobs
_KINDS = {
    "university": (0.06, ("EXAMPLE UNIVERSITY {n}", "EXAMPLE STATE UNIVERSITY {n}"), 2.6, (24, 0.8), 0.20),
    "hospital": (0.06, ("SAMPLE MEDICAL CENTER {n}", "SAMPLE HOSPITAL {n}"), 2.2, (24, 1.0), 0.22),
    "research": (0.02, ("MOCK RESEARCH INSTITUTE {n}",), 1.6, (24, 0.8), 0.30),
    "software": (0.36, ("DEMO SOFTWARE {n} INC",), 0.6, (18, 1.2), 0.25),
    "consulting": (0.22, ("TRIAL CONSULTING {n} LLC",), 1.2, (12, 1.8), 0.20),
    "factory": (0.14, ("PLACEHOLDER MANUFACTURING {n} CORP",), 0.3, (18, 1.2), 0.10),
    "insurer": (0.14, ("FICTIONAL INSURANCE {n} CO",), 0.8, (18, 1.0), 0.35),
}
_DATA_JOBS = {
    "15-2051": "Data Scientist",
    "15-2041": "Statistician",
    "15-2031": "Operations Research Analyst",
    "13-1111": "Management Analyst",
    "15-1211": "Computer Systems Analyst",
}
_OTHER_JOBS = {
    "15-1252": "Software Developer",
    "19-1042": "Medical Scientist",
    "17-2141": "Mechanical Engineer",
    "13-2011": "Accountant",
}


def _respell(name: str, rng: np.random.Generator) -> str:
    """Write a name the way a different clerk might have typed it."""
    if "UNIVERSITY" in name:
        short = name.replace("STATE UNIVERSITY", "ST UNIV").replace("UNIVERSITY", "UNIV")
        return short if rng.random() < 0.5 else "THE " + name
    head, _, ending = name.rpartition(" ")
    return f"{head}, {ending}." if ending in _LEGAL_ENDINGS else name.replace("CENTER", "CTR").replace("HOSPITAL", "HOSP")


def make_sample(folder: Path = SAMPLE, employers: int = 1_200, seed: int = SEED) -> None:
    """Create made-up employers, filings and job postings.

    None of the names belong to real organizations. Some employers are spelled
    differently in one year, as happens in the real files.
    """
    rng = np.random.default_rng(seed)
    kinds = rng.choice(list(_KINDS), size=employers, p=[k[0] for k in _KINDS.values()])
    decisions, filings = [], []
    states = ["CA", "TX", "NY", "GA", "IL", "NC", "WA", "MA", "PA", "OH"]
    for i, kind in enumerate(kinds, start=1):
        _, patterns, size, odds, data_share = _KINDS[kind]
        name = str(rng.choice(patterns)).format(n=f"{i:04d}")
        state = str(rng.choice(states))
        volume, growth = np.exp(rng.normal(size, 1.1)), rng.normal(0.02, 0.22)
        approval = rng.beta(*odds)
        data_share = rng.beta(6 * data_share, 6 * (1 - data_share))
        odd_year = rng.choice(YEARS) if rng.random() < 0.15 else None
        for t, year in enumerate(YEARS):
            level = volume * np.exp(growth * t)
            initial, continuing = rng.poisson(level), rng.poisson(1.3 * level)
            if initial + continuing == 0:
                continue
            ok_initial, ok_continuing = rng.binomial(initial, approval), rng.binomial(continuing, approval)
            spelling = _respell(name, rng) if year == odd_year else name
            decisions.append(
                (year, spelling, ok_initial, initial - ok_initial, ok_continuing, continuing - ok_continuing, state)
            )
            if year < YEARS[-1] - 1:
                continue
            for _ in range(rng.poisson(1.2 * initial)):
                jobs = _DATA_JOBS if rng.random() < data_share else _OTHER_JOBS
                code = str(rng.choice(list(jobs)))
                hourly = rng.random() < 0.15
                wage = rng.normal(112_000, 21_000)
                wage = f"{wage / 2080:.2f}" if hourly else f"{wage:.0f}"
                status = "Certified" if rng.random() < 0.95 else "Withdrawn"
                visa = "H-1B" if rng.random() < 0.97 else "E-3 Australian"
                filings.append((status, visa, jobs[code], f"{code}.00", spelling, wage, "Hour" if hourly else "Year"))

    uscis, lca = folder / "uscis", folder / "lca"
    uscis.mkdir(parents=True, exist_ok=True)
    lca.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(decisions)
    for year in YEARS:
        # The real files changed their headings, so the sample does too.
        plural = "" if year >= 2023 else "s"
        headings = ["Fiscal Year", "Employer", f"Initial Approval{plural}", f"Initial Denial{plural}",
                    f"Continuing Approval{plural}", f"Continuing Denial{plural}", "State"]  # fmt: skip
        table[table[0] == year].to_csv(uscis / f"sample_{year}.csv", index=False, header=headings)
    pd.DataFrame(
        filings,
        columns=["CASE_STATUS", "VISA_CLASS", "JOB_TITLE", "SOC_CODE", "EMPLOYER_NAME", "WAGE_RATE_OF_PAY_FROM", "WAGE_UNIT_OF_PAY"],
    ).to_csv(lca / "sample_filings.csv", index=False)
    postings = make_postings(rng, 500, sorted(set(table[1])))
    (folder / "postings.json").write_text(json.dumps(postings, indent=1), encoding="utf-8")
    (folder / "candidate.json").write_text(json.dumps(CANDIDATE, indent=1), encoding="utf-8")


CANDIDATE = {
    "name": "Sam Example (made up)",
    "summary": (
        "Data analyst with five years in health insurance. Writes SQL and Python to clean claims and "
        "membership data, builds Tableau dashboards, and uses statistics to explain cost trends and "
        "flag unusual claims for review."
    ),
    "skills": ["SQL", "Python", "Tableau", "Excel", "Statistics", "Claims data", "Data validation"],
}

_FAMILIES = {
    "Healthcare Data Analyst": (
        ["Analyze claims and membership data to explain cost trends", "Build dashboards for clinical and finance teams",
         "Check data quality across claims feeds", "Flag unusual claims for review"],
        ["SQL", "Tableau", "Claims data", "Excel", "Data validation", "HIPAA", "Power BI"]),
    "Data Scientist": (
        ["Build predictive models from customer and claims data", "Design experiments and explain the results",
         "Turn statistical findings into recommendations"],
        ["Python", "SQL", "Statistics", "Machine learning", "Forecasting", "AWS", "Spark"]),
    "Business Intelligence Developer": (
        ["Develop reporting tables and dashboards", "Work with business teams to define metrics", "Tune slow SQL queries"],
        ["SQL", "Power BI", "Tableau", "Snowflake", "ETL", "Excel"]),
    "Software Engineer": (
        ["Build and maintain web services", "Review code and improve test coverage", "Run services in production"],
        ["Java", "JavaScript", "Kubernetes", "AWS", "Python"]),
    "Mechanical Engineer": (
        ["Design machine parts and fixtures", "Run stress tests on prototypes", "Prepare drawings for suppliers"],
        ["SolidWorks", "AutoCAD", "Excel"]),
    "Registered Nurse": (
        ["Care for patients on a surgical unit", "Give medication and keep patient records", "Educate patients and families"],
        ["Patient care", "Electronic health records"]),
    "Accountant": (
        ["Prepare monthly financial statements", "Reconcile accounts and support the audit", "File tax returns"],
        ["Excel", "QuickBooks", "GAAP"]),
}  # fmt: skip


def make_postings(rng: np.random.Generator, n: int, employers: list[str]) -> list[dict]:
    postings = []
    for i in range(1, n + 1):
        title = str(rng.choice(list(_FAMILIES)))
        duties, skills = _FAMILIES[title]
        picked = rng.permutation(duties)[: rng.integers(2, len(duties) + 1)]
        needed = rng.permutation(skills)[: rng.integers(2, min(5, len(skills)) + 1)]
        postings.append(
            {
                "id": f"P{i:03d}",
                "employer": str(rng.choice(employers)),
                "title": title,
                "text": f"{title}. " + ". ".join(picked) + ". Skills: " + ", ".join(needed) + ".",
            }
        )
    return postings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="create the made-up sample in data/sample")
    if parser.parse_args().sample:
        make_sample()
        print(f"Saved a made-up sample to {SAMPLE.relative_to(ROOT)}")
    else:
        parser.print_help()
