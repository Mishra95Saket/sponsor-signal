import pandas as pd
import pytest

from ingest import load_lca, load_uscis, normalize_employer

# Headings copied from the USCIS files for fiscal years 2019 and 2023.
HEADINGS_2019 = "Fiscal Year,Employer,Initial Approvals,Initial Denials,Continuing Approvals,Continuing Denials,NAICS,Tax ID,State,City,ZIP"
HEADINGS_2023 = "Fiscal Year,Employer,Initial Approval,Initial Denial,Continuing Approval,Continuing Denial,NAICS,Tax ID,State,City,ZIP"


@pytest.mark.parametrize(
    "spelling",
    ["Example State University", "THE EXAMPLE STATE UNIVERSITY", "EXAMPLE ST UNIV", "Example State University, Inc.",
     "Example State University, The", "EXAMPLE STATE UNIVERSITY DBA SOMETHING ELSE"],
)  # fmt: skip
def test_different_spellings_become_one_name(spelling):
    assert normalize_employer(spelling) == "EXAMPLE STATE UNIVERSITY"


def test_similar_names_stay_apart():
    assert normalize_employer("ST EXAMPLE HOSP") == "ST EXAMPLE HOSPITAL"  # saint, not state
    assert normalize_employer("Example University") != normalize_employer("Example State University")
    assert normalize_employer("The Company") == "COMPANY"  # never reduced to nothing


def test_both_uscis_heading_styles_load_and_add_up(tmp_path):
    (tmp_path / "2019.csv").write_text(
        f'{HEADINGS_2019}\n2019,DEMO INC,"1,200",3,10,0,54,1234,GA,BUFORD,30518\n2019,"DEMO, INC.",5,1,0,0,54,1234,GA,ATLANTA,30301\n',
        encoding="utf-8",
    )
    (tmp_path / "2023.csv").write_text(f"{HEADINGS_2023}\n2023,Demo LLC,7,0,2,1,54,1234,GA,BUFORD,30518\n", encoding="utf-8-sig")
    rows = load_uscis(tmp_path).set_index("fiscal_year")
    assert list(rows["employer"].unique()) == ["DEMO"]
    assert rows.loc[2019, ["initial_approvals", "initial_denials", "continuing_approvals"]].tolist() == [1205, 4, 10]
    assert rows.loc[2023, "continuing_denials"] == 1


def test_only_certified_h1b_filings_count_and_wages_are_yearly(tmp_path):
    pd.DataFrame(
        [
            ("Certified", "H-1B", "Analyst", "15-2051.00", "Demo Inc", "50", "Hour"),
            ("Certified", "H-1B", "Analyst", "15-2051", "Demo Inc", "$8,000.00", "Month"),
            ("Certified", "H-1B1 Chile", "Analyst", "15-2051", "Demo Inc", "90000", "Year"),
            ("Withdrawn", "H-1B", "Analyst", "15-2051", "Demo Inc", "90000", "Year"),
            ("Certified - Withdrawn", "H-1B", "Analyst", "15-2051", "Demo Inc", "90000", "Year"),
        ],
        columns=["CASE_STATUS", "VISA_CLASS", "JOB_TITLE", "SOC_CODE", "EMPLOYER_NAME", "WAGE_RATE_OF_PAY_FROM", "WAGE_UNIT_OF_PAY"],
    ).to_excel(tmp_path / "filings.xlsx", index=False)
    rows = load_lca(tmp_path)
    assert rows["yearly_wage"].tolist() == [104_000, 96_000]
    assert set(rows["job_code"]) == {"15-2051"}


def test_missing_columns_and_files_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="--sample"):
        load_uscis(tmp_path)
    (tmp_path / "wrong.csv").write_text("Year,Company\n2023,Demo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fiscal_year"):
        load_uscis(tmp_path)


def test_the_sample_is_clearly_made_up(sample):
    names = load_uscis(sample / "uscis")["employer"]
    allowed = ("EXAMPLE", "SAMPLE", "MOCK", "DEMO", "TRIAL", "PLACEHOLDER", "FICTIONAL")
    assert names.str.startswith(allowed).all()
