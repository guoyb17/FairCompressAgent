import pytest

pytest.importorskip("dotenv")

from faircompressagent.experiments.protocol import ExperimentConfig
from faircompressagent.experiments.store import RunStore, load_credentials


@pytest.fixture
def credential_config(tmp_path, monkeypatch):
    for name in ("FCA_BASE_URL", "FCA_MODEL", "FCA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = ExperimentConfig(
        dataset_dir=tmp_path, checkpoint=tmp_path / "model.pt",
        output_dir=tmp_path / "run", env_file=tmp_path / "config" / ".env",
    )
    config.env_file.parent.mkdir()
    return config, RunStore(config)


@pytest.mark.parametrize("model", ["model-a", "vendor/model-b"])
def test_explicit_provider_configuration_and_key_redaction(credential_config, model):
    config, store = credential_config
    config.env_file.write_text(
        f"FCA_BASE_URL=https://api.example.com/v1/\nFCA_MODEL={model}\nFCA_API_KEY=fixture-key\n",
        encoding="utf-8",
    )
    assert load_credentials(config, store) == ("https://api.example.com/v1", model, "fixture-key")
    record = store.save("record.json", {"message": "provider echoed fixture-key"})
    assert "fixture-key" not in record.read_text(encoding="utf-8")


def test_process_configuration_overrides_the_explicit_file(credential_config, monkeypatch):
    config, store = credential_config
    config.env_file.write_text(
        "FCA_BASE_URL=https://file.example.com/v1\nFCA_MODEL=file-model\nFCA_API_KEY=file-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FCA_BASE_URL", "https://process.example.com/v1")
    monkeypatch.setenv("FCA_MODEL", "process-model")
    monkeypatch.setenv("FCA_API_KEY", "process-key")
    assert load_credentials(config, store) == ("https://process.example.com/v1", "process-model", "process-key")


def test_parent_environment_file_is_not_discovered(credential_config):
    config, store = credential_config
    (config.env_file.parent.parent / ".env").write_text(
        "FCA_BASE_URL=https://parent.example.com/v1\nFCA_MODEL=parent-model\nFCA_API_KEY=parent-key\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="explicitly configured"):
        load_credentials(config, store)
    assert store.secrets == []


@pytest.mark.parametrize("url", [
    "https://user:fixture-secret@example.com/v1",
    "https://example.com/v1?key=fixture-secret",
    "https://example.com/v1#fixture-secret",
    "file:///fixture-secret",
])
def test_invalid_endpoints_fail_without_exposing_values(credential_config, monkeypatch, url):
    config, store = credential_config
    monkeypatch.setenv("FCA_BASE_URL", url)
    monkeypatch.setenv("FCA_MODEL", "test-model")
    monkeypatch.setenv("FCA_API_KEY", "fixture-secret")
    with pytest.raises(ValueError, match="valid http") as caught:
        load_credentials(config, store)
    assert "fixture-secret" not in str(caught.value)
    assert url not in str(caught.value)


def test_blank_model_is_rejected(credential_config, monkeypatch):
    config, store = credential_config
    monkeypatch.setenv("FCA_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("FCA_MODEL", "   ")
    monkeypatch.setenv("FCA_API_KEY", "fixture-key")
    with pytest.raises(ValueError, match="nonempty model"):
        load_credentials(config, store)
