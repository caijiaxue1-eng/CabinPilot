import pytest


@pytest.fixture(autouse=True)
def disable_local_model_configuration(monkeypatch):
    """Keep offline regressions independent of the developer's downloaded model."""
    monkeypatch.setenv("CABINPILOT_BGE_DIR", "")
