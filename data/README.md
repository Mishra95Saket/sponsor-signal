# Data

`python src/ingest.py --sample` creates a made-up sample in `data/sample/`. None of its employers, job postings or people are real.

`top_sponsors.csv` is the ranking from that sample. Don't use it to choose where to apply.

## Using the real files

1. Download the yearly CSV files from the [USCIS H-1B Employer Data Hub](https://www.uscis.gov/archive/h-1b-employer-data-hub-files) and put them in `data/raw/uscis/`.
2. Download the LCA disclosure files from the [Department of Labor](https://www.dol.gov/agencies/eta/foreign-labor/performance) and put them in `data/raw/lca/`. They're large Excel files, so reading them takes a while.
3. Run `python src/run_demo.py --data raw`. The ranking is saved to `data/top_sponsors_real.csv`.

The loading code was tested with the column headings from the 2019 and 2023 USCIS files and the ones the Labor Department publishes for its 2024 file. It hasn't been run on a full real file yet, and newer files may use other headings. If a column is missing, the error message says which one.

The files in `data/raw/` stay on your computer. Git ignores that folder.
