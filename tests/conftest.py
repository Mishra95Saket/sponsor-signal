import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def sample(tmp_path_factory):
    """A fresh copy of the made-up sample, so tests never touch data/."""
    from ingest import make_sample

    folder = tmp_path_factory.mktemp("sample")
    make_sample(folder)
    return folder
