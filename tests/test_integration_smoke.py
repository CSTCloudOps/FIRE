from src.utils.config import load_config
from src.utils.metadata import build_run_metadata


def test_config_and_metadata_smoke():
    cfg = load_config("configs/default.yaml")
    md = build_run_metadata(cfg)
    assert "generated_at_utc" in md
    assert "data_version" in md
