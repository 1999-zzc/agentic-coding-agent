# Phase 6（第六阶段）验收记录

日期：2026-12-10；基于第五阶段 `e97f031a307426ffa77acc84e8ac4c923a712741`。保留原四策略、任务/裁判和历史实验结果，用户已有 `AGENTS.md` 修改不纳入本阶段提交。本阶段是独立小规模后训练研究代码与离线验证，**未完成真实模型训练与环境端到端验收**。

## 交付

- `training/contracts.py/data.py`：公开轨迹契约、明确授权来源、哈希、成功/失败筛选、去重、无效工具、分区、质量和收据校验。只提取可见动作与反馈，不提取隐藏推理、隐藏裁判或标准答案。
- `training/reward.py`：固定可见测试主奖励、控制器完成奖励、重复/非法/预算/成本惩罚；缺证据不奖励模型自述。
- `training/sft.py/model_registry.py`：固定Qwen3小模型修订、动作损失掩码、LoRA（低秩适配）、官方Trainer（训练器）、安全本地加载与实际产物清单。
- `training/grpo.py/rollout.py`：官方GRPO（组相对策略优化）单工具决策适配、独立候选环境、奖励及组优势/裁剪/KL（相对熵）数学验证；不是完整多轮智能体强化学习，SFT与GRPO当前为独立基础模型分支。
- `training/inference.py/evaluate.py`：仅接受实际训练权重；离线动作格式/示范一致性及独立最终裁判单动作评测，未知用量不补0。
- `training/README.md`、配置、可选依赖、CLI（命令行）、硬件探测、原子错误产物和学习课/30道面试题；未引入云资源启动代码。

## 真实命令和结果

[commands.json](evidence/2026-12-10-phase6/commands.json)保存实际参数、退出码和输出；测试使用原仓库Python 3.14.6环境，在隔离工作副本加载源码，不升级原依赖。

| 检查 | 实际结果 |
| --- | --- |
| `python -m pytest -q -ra --tb=short` | 553通过、46跳过，17条上游弃用警告 |
| 新增训练模块测试 | 68通过、2跳过；其余485通过/44跳过为原工程测试重新执行 |
| `ruff check .` / `ruff format --check .` | 通过；153个格式检查文件 |
| `mypy agents algorithms configs memory sandbox evaluation harness training` | 64个源码文件通过 |
| `python -m pip check` | 无依赖冲突 |
| `python -m training.cli sft` | 预检退出0，但ready=false（不可训练） |
| `python -m training.cli sft --execute` | 预期拒绝退出2：无训练依赖、合格真实动作数据、可信模型快照；没有权重更新 |
| `python -m training.cli grpo --config training/configs/grpo_smoke.json --task-ids pricing_tax` | 仅预检；上限2步×2候选、512输出词元，无训练 |
| `RUN_TRAINING_TESTS=1 python -m pytest tests/test_training_engine.py -q -ra` | 1项跳过：训练依赖未安装；未运行真实微型引擎训练 |
| `RUN_DOCKER_TESTS=1 python -m pytest -m docker -q --tb=short` | 45失败、554未选；均缺Docker（容器引擎），未回退宿主执行 |
| `python scripts/audit_repository.py` | 当次318个可提交文本、无模式命中；不代表完全无泄漏 |

初始新增测试曾发现辅助函数遗漏（1失败）并修复；另有格式/类型中间失败已修正；提交前审查进一步补齐奖励证据数量/时序、训练镜像摘要冻结及加载文件摘要完整性，并新增17项回归，以上表格是最终本阶段检查，不将调试失败隐去，也不把简述称为完整逐字历史。

## 实际数据、硬件及指标

[数据命令](evidence/2026-12-10-phase6/data_command.json)、[质量报告](evidence/2026-12-10-phase6/data_quality.json)对应两份原有真实运行日志：明确授权、只读、不修改历史。去重后1条环境失败空轨迹，0个工具动作，不能训练。正式数据留在私有临时目录，未提交原始日志或源码轨迹。成功/失败/重复等分支的单元数据都是明确工程夹具，不能当真实训练样本。

[只读硬件结果](evidence/2026-12-10-phase6/hardware.json)：Apple M5、16GiB统一内存、10处理器核心、8图形核心。torch/transformers/peft/accelerate/datasets/trl（训练库）均未安装，MPS（苹果图形后端）可用性为缺失，不能据此判断硬件不支持。受限执行环境首次系统查询被拒，批准的只读探测后取得实际数值。包索引查询未找到torch候选，没有据此断言该硬件不兼容。约6.82GiB内存是SFT（监督微调）假设公式，非训练峰值实测、不保证适配，也不覆盖完整GRPO参考策略开销。Linux NVIDIA（英伟达）单设备说明见训练指南。

| 模型/指标 | 当前状态 |
| --- | --- |
| 基础模型实际推理/任务成功率 | 未运行、缺失 |
| SFT实际训练步/损失/检查点 | 未运行、无正式模型产物 |
| GRPO实际训练步/损失/检查点 | 未运行、无正式模型产物 |
| 前后工具准确率/格式率/词元/修复提升 | 缺失，不生成虚构曲线或改进结论 |
| 付费模型调用/云GPU启动 | 0次；未购买资源、未推送远程 |

## 验收层次与未完成

离线工程验收通过；真实Docker验收失败；真实模型SFT/GRPO及训练前后比较未执行；完整多轮环境强化学习未实现。依赖API（接口）依据已查固定官方源码，真实联合运行仍待完成。LoRA适配器继续GRPO、分布式训练、恢复任意优化器中断、多轮轨迹优势归因、强对抗裁判、自动许可证证明均不在已验收范围。可见测试奖励有过拟合/投机风险，独立测试仍需后续真实实验。

阶段完成独立本地提交后，根据用户最新授权继续最终仓库代码/架构审查；不把后续修复效果补入历史成绩。审查完成后等待人工验收。
