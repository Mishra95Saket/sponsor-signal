# Sponsor Signal

> **Draft.** The code isn't in this repository yet. This page describes the design from August 2026 and will be checked against the code before it goes public.

Sponsor Signal is a prototype that ranks US employers by how likely they are to sponsor an H-1B visa, then matches job postings to a candidate's background.

**The sample run uses made-up employers.** The code is designed around two public federal datasets and uses their column names, but the sample results don't come from the real files.

## Why a simple list falls short

Most H-1B sponsor lists show a company name and a count. That hides three things:

- An employer with one petition and one approval looks like a perfect sponsor.
- An approval from 2019 counts as much as one from this year.
- Nothing shows whether the employer sponsors your kind of job.

## How the score works

```text
score = 100 x (0.30 x reliability + 0.20 x momentum + 0.30 x cap-exempt + 0.20 x role fit)
```

| Part | What it asks | How it's measured |
|---|---|---|
| Reliability | How often are this employer's petitions approved? | Empirical Bayes, which pulls employers with few petitions toward the overall average |
| Momentum | Are approvals growing or shrinking? | Slope of log approvals across fiscal years |
| Cap-exempt | Does the employer look exempt from the H-1B lottery? | Keywords in the employer's name |
| Role fit | Does it sponsor similar jobs? | Share and number of certified filings in the target job codes |

The weights are my own judgment, not learned from data. Cap-exempt employers rise toward the top partly because the score gives them 30 points for it.

## Matching job postings

1. A TF-IDF text comparison scores every posting and lists the skills that are missing. It runs locally and costs nothing.
2. An LLM reviews only the top 20 or so.

Most postings never reach the paid step. I haven't measured how much that saves.

## Data sources

| Source | What it provides |
|---|---|
| [USCIS H-1B Employer Data Hub files](https://www.uscis.gov/archive/h-1b-employer-data-hub-files) | Approvals and denials by employer and fiscal year |
| [Department of Labor disclosure data](https://www.dol.gov/agencies/eta/foreign-labor/performance) | Labor condition applications, with job titles, job codes, wages and worksites |

## Run the sample

```bash
pip install pandas numpy scikit-learn
python src/ingest.py --sample
PYTHONPATH=src python src/run_demo.py
```

## Files

| File | What it does |
|---|---|
| `src/ingest.py` | Loads the data, or creates the made-up sample |
| `src/sponsor_score.py` | Calculates the four parts of the score |
| `src/match.py` | Compares postings with a candidate's background |
| `src/run_demo.py` | Runs the whole sample from start to finish |

## Not done yet

- Load the full federal files and match employers whose names are written in different ways
- Test the ranking on a year the score hasn't seen
- Measure what the two-step matching saves

## Limits

- The cap-exempt flag is a guess based on the employer's name. Check it before relying on it.
- Federal data shows past petitions, not current openings, and past sponsorship doesn't guarantee future sponsorship.
- This isn't legal advice.
