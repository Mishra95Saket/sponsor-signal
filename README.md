# Sponsor Signal

Sponsor Signal is a prototype that ranks US employers by how likely they look to sponsor an H-1B visa for a given kind of job, then matches job postings to a candidate.

**The results on this page come from made-up employers.** The code is designed around two public federal datasets and uses their column names, but it hasn't been run on the full real files yet. Don't use the sample ranking to choose where to apply.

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

The weights are my own judgment, not learned from data. Every employer in the ranking comes with a one-line reason, so nothing is hidden behind the score.

The federal files spell the same employer in many ways, so names are cleaned up first. In the sample, 1,361 spellings turned out to be 1,195 employers.

## What the sample showed

- **Employers with very few petitions stopped ranking too high.** Before the adjustment, 329 employers had a perfect approval rate, and 31 had fewer than five decisions behind it. Afterward, every employer in the top 100 for reliability had at least 35 decisions.
- **Small changes to the weights don't change much.** When each weight moves by up to half, 22 of the top 25 stay on average.
- **The ranking leans on one guess.** All of the top 25 have names that suggest they're cap-exempt. Without that part of the score, only 9 stay. The heavy weight is deliberate, because cap-exempt employers can file outside the lottery, but the guess comes from the name alone.

![Approval rates before and after the adjustment](docs/adjustment.png)

Each dot is one made-up employer. On the left, employers with a handful of decisions sit at 100%. On the right, they move toward the average until there's enough evidence to trust them.

## Matching job postings

1. **A text comparison reads every posting.** It uses TF-IDF, lists the skills the candidate is missing, and runs on your own computer for free. The sample has 500 postings.
2. **An LLM reads only the best 20.** It scores the fit and explains why. That keeps the paid step small.

Step 2 uses Claude and is off unless you add an API key. It has been tested against a stand-in server, not the live service.

## Run it

```bash
pip install -r requirements.txt
python src/ingest.py --sample   # creates the made-up data
python src/run_demo.py          # scores the employers and matches the postings
python src/make_figures.py      # draws the chart above
python -m pytest                # runs the checks
```

To turn on step 2, run `pip install anthropic` and set `ANTHROPIC_API_KEY` before running the demo. To use the real federal files, see [data/README.md](data/README.md).

The random seeds are fixed, so you should get the same results.

## Files

| File | What it does |
|---|---|
| `src/ingest.py` | Reads the federal files, cleans up names and creates the sample |
| `src/sponsor_score.py` | Calculates the four parts of the score and checks how stable it is |
| `src/match.py` | Compares postings with a candidate, then asks the LLM about the best ones |
| `src/run_demo.py` | Runs everything from start to finish |
| `data/top_sponsors.csv` | The top 100 made-up employers, with reasons |
| `reports/demo.json` | Saved results behind the numbers above |
| `tests/` | Checks on the loading, the score, the matching and this page |

## Not done yet

- Run it on the full federal files
- Test the ranking on a year the score hasn't seen
- Check the cap-exempt guess against a list of employers known to be exempt
- Compare the LLM's reviews with a person's

## Limits

- The cap-exempt flag will be wrong sometimes. Many hospitals aren't exempt, and many exempt nonprofits have names that give no hint. Check before relying on it.
- Federal data shows past petitions, not current openings, and past sponsorship doesn't guarantee future sponsorship.
- Cleaning up names fixes spelling only. It can't tell that two names belong to the same owner.
- This isn't legal advice.

## About this version

I first built this project in August 2026, and that code is no longer available. This version was rebuilt from the original notes in December 2026. Claude, an AI assistant, wrote the code.
