"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch):
    """Tests never ask GitHub for update notices (#120); tests/test_updates.py turns it back on with a fake opener."""
    monkeypatch.setenv("LOCALLLM_NO_UPDATE_CHECK", "1")


@pytest.fixture(autouse=True)
def _english_messages(monkeypatch):
    """Tests compare printed text in English whatever language the test PC runs (#108); tests/test_i18n.py changes it."""
    monkeypatch.setenv("LOCALLLM_LANG", "en")


@pytest.fixture(autouse=True)
def _no_real_import_refs(monkeypatch, tmp_path):
    """Path references from `localllm import` (#110) live in a temp folder, never the real ~/.localllm."""
    from localllm import importer
    monkeypatch.setattr(importer, "REFS", tmp_path / "imported.json")
