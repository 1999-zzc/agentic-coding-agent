"""可选真实框架CPU优化器冒烟；合成tokens不属于正式SFT数据或模型成绩。"""

import importlib.util
import os

import pytest


@pytest.mark.training
@pytest.mark.skipif(
    os.environ.get("RUN_TRAINING_TESTS") != "1", reason="显式启用才执行真实微型CPU训练引擎测试"
)
def test_hf_peft_tiny_cpu_engine(tmp_path):
    if any(
        importlib.util.find_spec(n) is None for n in ["torch", "transformers", "peft", "accelerate"]
    ):
        pytest.skip("真实训练依赖未安装；未发生训练")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments

    torch.manual_seed(42)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    model = get_peft_model(
        model,
        LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]),
    )
    rows = [
        {
            "input_ids": [2, 3, 4, 5, 6, 7, 8, 1],
            "attention_mask": [1] * 8,
            "labels": [-100] * 4 + [6, 7, 8, 1],
        }
    ]
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=1,
            use_cpu=True,
            report_to="none",
            push_to_hub=False,
            save_strategy="no",
        ),
        train_dataset=rows,
    )
    result = trainer.train()
    trainer.save_model(str(tmp_path / "adapter"))
    assert trainer.state.global_step == 1 and torch.isfinite(torch.tensor(result.training_loss))
    assert (tmp_path / "adapter" / "adapter_model.safetensors").exists()
