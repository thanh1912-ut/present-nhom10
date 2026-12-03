import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'tests'))

from dataset.jena import prepare_jena_data
from fake_jena import make_fake_jena


@pytest.fixture(scope='session')
def fake_jena_csv(tmp_path_factory):
    return make_fake_jena(tmp_path_factory.mktemp('jena_raw'))


@pytest.fixture(scope='session')
def fake_jena_dir(fake_jena_csv, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp('jena_prep')
    prepare_jena_data(fake_jena_csv, out_dir)
    return out_dir
