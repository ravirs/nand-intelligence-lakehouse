import pytest

from nandlake.config import load_default_config
from nandlake.generator.run import generate, write_landing
from nandlake.lakehouse.pipeline import run_all


@pytest.fixture(scope="session")
def small_cfg():
    return load_default_config().scaled(n_lots=3, wafers_per_lot=4)


@pytest.fixture(scope="session")
def small_run(small_cfg):
    return generate(small_cfg)


@pytest.fixture(scope="session")
def built_lakehouse(tmp_path_factory, small_cfg, small_run):
    root = tmp_path_factory.mktemp("nand")
    landing = write_landing(small_run, root, small_cfg)
    stats = run_all(landing, root / "lakehouse")
    return landing, root / "lakehouse", stats
