import json

import pytest
from pydantic import ValidationError
from test_training_data import episode

from training.contracts import DataError
from training.model_registry import ModelConfig, validate_snapshot
from training.sft import (
    SFTConfig,
    SFTExample,
    examples,
    preflight,
    tokenize_example,
    train_sft,
    validate_splits,
)


def row(**kwargs):
    return SFTExample.model_validate(
        {
            "task_id": "t",
            "family": "f",
            "split": "train",
            "prompt": "public prompt",
            "completion": '{"tool":"run_tests","args":{}}',
            "source_hash": "a" * 64,
            "initial_sources_hash": "b" * 64,
            **kwargs,
        }
    )


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "PREFIX"

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def test_only_actions_are_supervised_and_never_truncated():
    result = tokenize_example(row(), Tokenizer(), 100)
    assert result["labels"][:6] == [-100] * 6 and result["labels"][-1] == 99
    assert len(result["labels"]) == len(result["input_ids"])
    with pytest.raises(DataError):
        tokenize_example(row(), Tokenizer(), 10)


def test_fixture_actions_cannot_enter_sft():
    with pytest.raises(DataError):
        examples([episode()])


@pytest.mark.parametrize("split", ["test", "validation"])
def test_training_split_rejects_holdout(split):
    with pytest.raises(DataError):
        validate_splits([row(split=split)], [])


def test_family_and_source_overlap_are_rejected():
    with pytest.raises(DataError):
        validate_splits([row()], [row(split="validation")])


def test_training_preflight_reports_missing_dependencies_and_data(tmp_path):
    cfg = SFTConfig(model=ModelConfig(snapshot=str(tmp_path / "missing")))
    result = preflight(cfg, [], [])
    assert not result["ready"] and not result["training_executed"]
    with pytest.raises(DataError):
        train_sft(cfg, [], [], tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_no_remote_code_or_unknown_config_allowed(tmp_path):
    with pytest.raises(ValidationError):
        SFTConfig(max_steps=0)
    with pytest.raises(ValidationError):
        SFTConfig(trust_remote_code=True)
    with pytest.raises(DataError):
        validate_snapshot(ModelConfig(snapshot=str(tmp_path)))


def make_snapshot(tmp_path):
    from training.model_registry import MODEL_ID, REVISION, file_hash

    files = {
        "config.json": '{"model_type":"qwen3"}',
        "tokenizer.json": "{}",
        "tokenizer_config.json": "{}",
        "model.safetensors": "fixture never loaded",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    receipt = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "files": {name: file_hash(tmp_path / name) for name in files},
    }
    (tmp_path / "snapshot_manifest.json").write_text(json.dumps(receipt))
    return receipt


def test_fake_snapshot_hash_or_architecture_not_accepted(tmp_path):
    receipt = make_snapshot(tmp_path)
    assert validate_snapshot(ModelConfig(snapshot=str(tmp_path))) == receipt["files"]
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(DataError):
        validate_snapshot(ModelConfig(snapshot=str(tmp_path)))


@pytest.mark.parametrize(
    "name", ["generation_config.json", "special_tokens_map.json", "chat_template.jinja"]
)
def test_optional_loaded_files_require_snapshot_hash(tmp_path, name):
    from training.model_registry import file_hash

    receipt = make_snapshot(tmp_path)
    p = tmp_path / name
    p.write_text("{}")
    with pytest.raises(DataError, match="未声明"):
        validate_snapshot(ModelConfig(snapshot=str(tmp_path)))
    receipt["files"][name] = file_hash(p)
    (tmp_path / "snapshot_manifest.json").write_text(json.dumps(receipt))
    assert validate_snapshot(ModelConfig(snapshot=str(tmp_path))) == receipt["files"]
    p.write_text("changed behavior")
    with pytest.raises(DataError, match="摘要"):
        validate_snapshot(ModelConfig(snapshot=str(tmp_path)))


def test_failure_record_preserves_original_error(tmp_path, monkeypatch):
    from pathlib import Path

    from training.artifacts import write_json

    original = RuntimeError("primary")

    def fail(*a, **kw):
        raise OSError("disk")

    monkeypatch.setattr(Path, "open", fail)
    write_json(tmp_path / "record.json", {}, primary=original)
    assert "保存失败" in original.__notes__[0]


def test_distributed_launcher_is_not_silently_used(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert any("单进程" in reason for reason in preflight(SFTConfig(), [], [])["blockers"])
