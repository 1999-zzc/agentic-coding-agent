# 独立后训练研究模块

本模块与原四种编码策略隔离。已经实现数据检查、奖励、训练与推理适配代码、独立评测协议和离线测试；**尚未实际训练基础预训练模型，未产出可用微调权重、损失曲线或提升结果**。当前真实轨迹只有环境失败，没有合法工具动作，不能训练。真实容器环境也不可用。

## 无下载预检

在仓库根目录、原开发环境执行：

```bash
python -m training.cli hardware
python -m training.cli sft --config training/configs/sft_smoke.json
python -m training.cli grpo --config training/configs/grpo_smoke.json --task-ids pricing_tax
python -m pytest tests/test_training_data.py tests/test_training_reward.py tests/test_training_sft.py tests/test_training_grpo.py tests/test_training_rollout.py tests/test_training_evaluate.py -q
```

默认仅预检；`--execute` 表示运行本地计算，不代表可租用资源或调用付费服务。没有自动下载、云训练或第三方监控接口。开发依赖与可选训练依赖分开，不影响原系统安装。未经本地正式数据与权重校验，执行训练明确失败，不能把预检打印视为训练完成。

## 合法数据与权限

`training/data.py` 只处理明确列入来源清单、`authorized=true`（已授权）、有用途/权利声明和SHA256（摘要）的文件；不会遍历私有运行目录。模板是 `training/configs/data_sources.example.json`。来源包含公开任务路径、家族、分区和轨迹摘要，原始记录不可变。历史真实环境失败清单是 `local_environment_sources.json`，只能复现质量检查，不能提供正例。

```bash
python -m training.cli prepare --manifest training/configs/data_sources.example.json --source-root . --output runs/training-data --execute
```

输出新目录含 `train.jsonl`、`validation.jsonl`、`test.jsonl`（训练/验证/测试逐行结构化数据）、质量报告和绑定文件摘要的收据。空清单输出不具备可训练性。示例不包含人工伪造成功。必须重新采集获授权的真实动作轨迹，开发与测试家族隔离，训练数据中不得加入最终隐藏测试、正确补丁或模型隐藏推理。来源授权与收据是本地可信控制器声明，不是数字签名或自动法律证明；分享前仍要人工复核。

## 小模型与本地快照

固定 `Qwen/Qwen3-0.6B`，修订 `c1899de289a04d12100db370d81485cdf75e47ca`；[官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)声明Apache-2.0（宽松许可证）。[官方元数据接口](https://huggingface.co/api/models/Qwen/Qwen3-0.6B)报告751632384个BF16（脑浮点）参数，不能用名称0.6B推导精确内存。仅使用非思考模式 `enable_thinking=False`；错误格式或思考标记被拒绝，不提取隐藏推理。模型不是已经验证可靠的编码模型，本阶段选型是低资源研究候选。

使用者自行审阅许可证并在获准网络/资源环境下载固定修订，例如：

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir="models/qwen3-0.6b",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE", "README.md"],
)
```

这是准备说明，本次未执行下载。快照需包含 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors`；检查无符号链接、无自定义Python（编程语言）代码。人工确认固定来源后创建 `snapshot_manifest.json`，格式为 `{"model_id":"Qwen/Qwen3-0.6B","revision":"c1899de289a04d12100db370d81485cdf75e47ca","files":{"config.json":"实际SHA256",...}}`，对所有将加载的模型/分词器文件记录真实摘要。不能填写占位摘要。推理/训练使用 `local_files_only=True`（只读本地）、`trust_remote_code=False`（拒绝远程代码）。收据只绑定当前字节，不能单独证明下载来源真实性。

## Linux NVIDIA（英伟达）参考环境

推荐独立Python 3.11或3.12环境与单块16GiB以上显存设备作初始调试；这是估算建议，并未实测吞吐、训练耗时或费用。不得自动启动或购买设备。由使用者自行完成驱动与PyTorch（张量框架）支持核查：

```bash
python3.11 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install -e '.[dev]'
python -m pip install -r training/requirements.txt
python -m pip check
CUDA_VISIBLE_DEVICES=0 RUN_TRAINING_TESTS=1 python -m pytest tests/test_training_engine.py -q -ra
```

依赖固定：torch 2.9.0、transformers 4.57.1、peft 0.17.1、accelerate 1.10.1、datasets 4.3.0、trl 0.24.0；本机没有安装，版本组合和加速器训练仍待真实联合验收。微型引擎测试用随机模型/合成词元验证真实优化器，不是预训练模型的正式训练实验。

准备真实训练数据后，先保留默认CPU（处理器）两步小规模配置，确认资源再修改 `device`（设备）为cuda或mps：

```bash
python -m training.cli sft --data runs/training-data/train.jsonl --validation runs/training-data/validation.jsonl --output runs/sft-smoke --execute
# 单步工具决策实验，要求真实Docker、可信本地模型与单GPU配置
CUDA_VISIBLE_DEVICES=0 python -m training.cli grpo --config training/configs/grpo_smoke.json --task-ids pricing_tax --output runs/grpo-smoke --execute
```

SFT（监督微调）只对动作JSON及结束词元计算损失，提示/观察标签为-100。LoRA（低秩适配）默认秩8、缩放16、目标q_proj/v_proj，两次优化步骤、最多32个样本、最大512词元；过长拒绝，不截断关键证据。输出适配器、安全权重、实际日志、数据摘要与训练清单；只有实际global_step（优化步）大于0才标记完成。单进程运行，拒绝隐式分布式启动。

GRPO（组相对策略优化）固定同一任务采样两候选，每个候选从新容器初始代码执行**一个工具动作**再运行可见测试；两次优化步骤最多四次生成、512个输出词元。这不是完整多轮智能体强化学习，也不是SFT后连续优化：当前SFT和GRPO分别从相同基础模型初始化，避免伪称已经接入适配器合并与参考策略。真实环境错误中止训练，不给零奖励冒充有效样本。

## 独立对比

```bash
python -m training.cli evaluate --data runs/training-data/test.jsonl --sft-checkpoint runs/sft-smoke --grpo-checkpoint runs/grpo-smoke --output runs/action-comparison --execute
python -m training.cli env-evaluate --task-ids bfs_shortest --sft-checkpoint runs/sft-smoke --output runs/environment-comparison --dry-run
```

第二条任务ID请从 `evaluation/local_tasks/catalog.json` 的独立测试分区选择实际ID；示例ID若不在目录会明确拒绝，不能静默回退。执行前先预检并确认真实Docker。离线动作评测只衡量格式合法与示范动作一致性；环境对比才有独立最终裁判的单动作任务成功率，仍不同于完整编码智能体成功率。未实际训练的适配器不会作为模型参与比较。所有变体固定测试家族、模型修订、贪心生成、128输出词元和镜像摘要，失败计入分母、缺失用量为null（缺失值）。

详细原理、公式与30道面试问答见 [学习文档](../docs/learning/phase6_agentic_rl.md)，真实阻塞与命令见 [验收](../docs/phase6_acceptance.md)。
