"""固定本地基座/已训练LoRA推理；只返回公开动作，不提取推理链。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from training.contracts import DataError
from training.model_registry import file_hash
from training.rollout import parse_action
from training.sft import SFTConfig, SFTExample, local_components


def validate_artifact(
    path: Path, config: SFTConfig, *, kind: Literal["sft", "grpo"]
) -> dict[str, Any]:
    if path.is_symlink():
        raise DataError("不接受符号链接训练产物")
    manifest = json.loads((path / "training_manifest.json").read_text())
    expected = "sft" if kind == "sft" else "grpo_single_step"
    if (
        manifest.get("status") != "trained"
        or manifest.get("kind") != expected
        or manifest.get("global_step", 0) < 1
    ):
        raise DataError("模型未实际完成指定训练，不能参与训练后比较")
    model_cfg = manifest["config"].get("sft", manifest["config"])["model"]
    if (
        model_cfg["model_id"] != config.model.model_id
        or model_cfg["revision"] != config.model.revision
    ):
        raise DataError("训练与评测基座版本不一致")
    files = manifest.get("adapter_files")
    if (
        not isinstance(files, dict)
        or not {"adapter_model.safetensors", "adapter_config.json"} <= files.keys()
    ):
        raise DataError("缺少可验证的LoRA适配器")
    for name, digest in files.items():
        p = path / "adapter" / name
        if Path(name).name != name or p.is_symlink() or not p.is_file() or file_hash(p) != digest:
            raise DataError("训练产物摘要或路径不匹配")
    return manifest


class LocalPolicy:
    def __init__(
        self,
        config: SFTConfig,
        *,
        checkpoint: Path | None = None,
        kind: Literal["sft", "grpo"] = "sft",
    ) -> None:
        manifest = validate_artifact(checkpoint, config, kind=kind) if checkpoint else None
        self.model, self.tokenizer, hashes = local_components(config)
        if manifest:
            assert checkpoint is not None
            if manifest["base_files"] != hashes:
                raise DataError("基座权重内容与训练记录不同")
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model,
                str(checkpoint / "adapter"),
                is_trainable=False,
                local_files_only=True,
                use_safetensors=True,
            )
        self.model.eval()
        self.config = config

    def predict(self, row: SFTExample, *, max_new_tokens: int = 128) -> dict[str, Any]:
        if not 1 <= max_new_tokens <= 512:
            raise DataError("推理输出预算必须1–512")
        started = time.monotonic()
        input_tokens = None
        output_tokens = None
        try:
            import torch

            prefix = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": row.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded = self.tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(
                self.config.device
            )
            input_tokens = int(encoded["input_ids"].shape[-1])
            if input_tokens > self.config.max_length:
                raise DataError("评测输入超长，不能静默截断")
            with torch.inference_mode():
                output = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            ids = output[0, input_tokens:]
            output_tokens = int(ids.shape[-1])
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            action = parse_action(text)
            return {
                "task_id": row.task_id,
                "action": json.loads(action.wire()),
                "valid_format": True,
                "error_type": None,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "elapsed_seconds": time.monotonic() - started,
            }
        except Exception as exc:
            return {
                "task_id": row.task_id,
                "action": None,
                "valid_format": False,
                "error_type": type(exc).__name__,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "elapsed_seconds": time.monotonic() - started,
            }
