# 第六阶段：智能体强化学习与后训练源码课

本课对应 `training/` 真实源码。完成的是数据/算法数学检查及训练适配代码，不是模型训练成绩；真实依赖、数据、权重和容器尚未齐备。所有示例是说明，不是模型输出或实验结果。

## 问题、设计与边界

原系统用固定模型比较推理时算法。本模块研究能否把获得授权的可见动作轨迹转成策略学习数据，保持任务分区、环境和最终裁判独立。训练单独可选，避免重依赖影响原智能体或把新模型效果计入旧实验。只记录公开观察/动作/结果，不提取或恢复隐藏思维链。

| 实现 | 输入→输出 | 关键状态/异常 |
| --- | --- | --- |
| `data.convert_events` | 授权事件、公开任务→Episode（轨迹集） | 按事件序号/回调与工具ID关联；歧义、孤立、重号、在途工具拒绝 |
| `data.build_dataset` | 来源清单→分区/去重/质量结果 | 固定摘要、合法工具/路径；已知测试家族及源码变体不能改标训练 |
| `contracts.Transition` | task/observation/action/tool_result/next_observation/terminal_status/reward | 只有可见证据；模型“完成”文本不决定成功 |
| `reward.score_episode` | 轨迹、权重→奖励分解/缺失 | 最后一次可见测试决定主奖励；环境或用量未知不伪造 |
| `sft.tokenize_example` | 提示、动作、分词器→词元与损失标签 | 提示-100，动作及结束词元有监督；超长拒绝 |
| `sft.train_sft` | 合法真实数据+本地快照→实际适配器/清单 | 正式训练不得用工程夹具；缺依赖/快照提前停止 |
| `grpo.train_single_step` | 开发任务、同基础模型→单决策策略适配器 | 两候选各新容器、一次工具动作、固定可见测试；失败环境中止 |
| `inference.LocalPolicy` | 公共观察→合法动作/错误及真实用量 | 不合法输出不尝试提取隐藏推理，未知用量保留缺失 |
| `evaluate.compare/compare_environments` | 固定测试样本、真实模型清单→对比 | 动作一致性不同于任务成功；最终裁判不回馈训练 |

`contracts`、`artifacts`、`model_registry`分别提供验证契约、保留主异常的原子写入、固定修订/加载相关文件摘要。`hardware`只读取设备信息，估计显式标记；没有资源购买能力。CLI（命令行接口）默认预检。

## 数据算法与调用链

```text
coding-train prepare
 → load_manifest / safe_path / 来源哈希与授权核对
 → load_task（只读可信任务文本，不执行目标）
 → convert_events（仅model_end.tool_calls和对应tool_end）
 → 公开白名单、任务隔离、非法工具与重复检测
 → score_episode（可见验证证据）
 → write_dataset（分区、质量与摘要收据）
```

```python
for source in manifest:
    require_authorized_and_exact_hash(source)
    reject_known_holdout_relabel_or_normalized_source_copy(source)
    episode = match_visible_calls_with_results(source.events)
    reject_hidden_fields_or_ambiguous_inflight_pairs(episode)
    mark_invalid_or_duplicate_actions(episode)
    if selected_status(episode) and not duplicate_episode(episode):
        emit_to_fixed_split(episode)
```

例：公开范围求和任务→读取源码动作→工具返回内容→下一观察新增动作与返回；若随后真实可见测试通过，控制器结束事件标记passed（通过）。中间动作奖励0，终止动作承接整个轨迹奖励。实际历史环境失败没有动作，转换成空轨迹仅用于质量审计，不能凭空补动作/奖励为成功。原始模型文本、额外供应商字段和最终裁判事件不构成训练观察。

去重以初始源码、动作/返回和终态为身份，忽略运行ID；任务家族和规范化源码禁止跨分区。文件摘要侧车防止意外篡改，不是能抵抗不可信宿主重签的可信认证。扫描只针对明确授权来源；当前核心工具同步事件适配对歧义并行/复杂子智能体日志采取拒绝，后续需要独立扩展，不能丢关联后猜测。

## 奖励与投机

默认 R = I(最后可见测试真实通过) + 0.2×I(控制器完成且测试通过) - 0.2×非法动作数 - 0.1×重复动作数 - 0.2×I(预算耗尽)。合法动作权重默认0，可配置小额奖励；真实词元成本惩罚默认0，开启后真实用量缺失则总奖励缺失，不能填0。成功要求退出0、非空测试且通过数与总数一致。

只付最后测试奖励，避免不断重复运行已通过测试赚奖励；最后出现回归失败则取消正奖励。最终隐藏测试不成为策略输入或训练奖励，训练使用开发任务可见测试，独立测试仅评估。但可见测试仍可能被过拟合，Python（编程语言）与pytest（测试框架）同进程也可能被目标代码干扰。容器权限、不可修改测试、独立裁判降低风险，不能证明不存在奖励投机；还需更强判据、对抗审计和未见任务评估。不能单凭模型声称完成奖励成功。

## SFT（监督微调）与LoRA（低秩适配）

调用链：`cli sft → read_episodes → examples → validate_splits → tokenize_example/collate → local_components → get_peft_model → Trainer.train → 保存适配器及实际日志`。

目标为成功轨迹中合法动作的负对数似然：L = -Σ动作词元 log πθ(a_t|公开上下文)。输入/工具返回提供条件但标签-100，不训练模型去复述观察。成功轨迹不保证每个中间动作最优，这是行为克隆局限。LoRA用W+α/r·BA表示更新，只训练低秩矩阵，减少可训练权重与优化器状态；基础权重及激活仍占内存。默认r=8、α=16，目标q_proj/v_proj，实际训练后才统计真实可训练参数。

固定本地Qwen3修订、禁远程代码、非思考模板；两步/32样本/512长度用于流程验证，不能从这种规模推出泛化结论。模型、词元器、可选生成配置都需要摘要；安全权重格式不意味着模型文件没有许可证或供应链风险。仅实际步数>0且有限损失才能记录trained（已训练）。当前没有任何这类模型产物或曲线。

## GRPO（组相对策略优化）与实际边界

调用链：`cli grpo → validate_rl_tasks → 冻结训练镜像 → local_components → GRPOTrainer → reward_funcs → run_candidate → DockerSandbox → 一次工具执行 → 可见测试 → 官方反向传播`。

```python
for task in fixed_development_tasks:
    candidates = sample_same_policy(task, group_size=2)
    rewards = []
    for candidate in candidates:
        with new_isolated_initial_environment(task):
            action = validate_one_json_action(candidate)
            run_authorized_tool(action)
            evidence = run_fixed_visible_tests()
            rewards.append(score_visible_evidence(evidence))
    advantages = (rewards - mean(rewards)) / (sample_std(rewards) + 1e-4)
    optimize_clipped_ratio_with_reference_kl(candidates, advantages)
```

同组优势 A_i=(r_i-mean(r))/(sample_std(r)+1e-4)，使用样本标准差，与固定TRL版本一致；等分组优势为0，没有有用学习信号。概率比ρ=exp(logπ新-logπ采样旧)，损失取负的 min(ρA,clip(ρ,1-ε,1+ε)A)，再加β×KL（相对熵）项。k3近似为 exp(logπ参考-logπ新)-(logπ参考-logπ新)-1，仅生成词元参与。`group_advantages/clipped_objective`是无梯度数学测试；实际策略更新由官方张量优化器执行，不能把纯Python标量函数称为模型训练。

PPO（近端策略优化）通常借助价值函数估计优势；GRPO用同任务候选组奖励替代价值网络，减小价值模型需求，但需要多候选环境采样。KL约束相对冻结参考策略漂移，裁剪约束相对采样旧策略的更新；二者基准与作用不同。默认β=.04、ε=.2，显式loss_type='grpo'（分序列平均），不误用该版本默认dapo（另一种损失归一化）。仅单进程/单设备，小组/两步，没有分布式训练和长期经验回放。

当前实现只采样一个工具JSON（结构化动作），在环境中执行后计算奖励；**不是完整多轮Agentic RL（智能体强化学习）**。离线SFT无环境采样，单轮GRPO有真实动作执行但只有一步，完整多轮还需要跨轮状态、动作/观察掩码、轨迹级归因、分支环境回收和预算控制。上游库整体能力不受本适配器局限；不能声称官方只支持单轮。SFT和GRPO分别从同基础模型开始，未实现SFT适配器合并后继续GRPO的参考策略绑定。

## 评测、硬件与限制

离线比较格式合法率与示范动作完全一致率；后者不是工具语义正确率。环境比较以固定未见测试家族、初始源码、镜像摘要、生成参数和单动作预算评估独立最终通过率，所有失败入分母，另报有效环境样本；真实词元缺失不填0。没有任何模型运行时，各模型指标均缺失，不能生成损失曲线或提升百分比。

本机实查Apple M5、16GiB统一内存、10处理器/8图形核心；训练依赖与权重未安装，MPS（苹果图形后端）运行能力未知。内存公式FP32（单精度）基础权重751632384×4字节，加假设LoRA优化状态和4GiB激活得到约6.82GiB，仅用于SFT初步估算，未含操作系统/缓存/碎片，也非GRPO全量峰值。GRPO还需参考策略/生成中间状态；不将此数当16GiB一定足够。Linux NVIDIA单设备配置见训练指南，无耗时/费用实测、无GPU（图形处理器）采购。

固定API（接口）核查来自官方版本源码：[Trainer](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/trainer.py)、[TrainingArguments](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/training_args.py)、[LoraConfig](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/config.py)、[GRPOTrainer](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_trainer.py)、[GRPOConfig](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_config.py)；分别核对processing_class（词元处理器）、reward_funcs（奖励函数）、completion_ids（生成词元）、掩码/裁剪/参考KL和组大小约束。[当前官方说明](https://huggingface.co/docs/trl/grpo_trainer)不替代固定源码。库未安装，训练调用尚待运行验收，不把静态核查称为真实训练通过。

## 面试追问与参考答案

1. 后训练与推理时反思区别？前者更新模型权重，后者固定模型改变执行过程。
2. 为什么独立模块？隔离重依赖与实验协议，保留原策略可比较性。
3. 数据从哪里来？明确授权、哈希固定的真实可见工具调用/返回，不扫描私有目录。
4. 隐藏推理如何处理？不提取、不恢复、不训练；含隐藏字段的候选拒绝。
5. 什么决定轨迹成功？控制器终态与非空、数量一致的可见测试，不是模型文字。
6. 训练测试怎么隔离？按家族/任务/源码身份固定分区，拒绝改名或空白变体跨分区。
7. 为什么只看任务ID不够？同一源码可换ID造成泄漏，需规范化指纹与人工相似性审查。
8. 数据收据能证明授权吗？只能绑定当前字节与本地声明，法律授权和来源真实性仍需审阅。
9. 空失败日志能训练吗？无观察动作对，不能伪造样本；仅纳入质量报告。
10. SFT损失覆盖哪些词元？合法动作及结束词元，上下文标签-100。
11. 为什么不截断长样本？防止关键工具结果或任务条件丢失导致错误监督。
12. 成功轨迹每步都最优吗？不保证；行为克隆会学习绕路，需要质量筛选和独立评估。
13. LoRA节约什么？可训练参数、梯度与优化器状态，基础权重和激活仍存在。
14. 为什么保存固定模型修订？远程标签可能漂移，文件哈希还要覆盖词元器和生成配置。
15. 为什么拒绝远程代码？防止模型仓库自定义Python在宿主执行；仍须审计本地权重来源。
16. 奖励如何防反复刷测试？最后测试奖励只计一次，重复动作惩罚，回归取消正奖励。
17. 奖励投机完全解决了吗？没有，同进程测试仍可能受影响，须独立判据和对抗检查。
18. 真实词元缺失如何算成本？报告缺失，启用成本奖励时不造0替代。
19. GRPO优势如何计算？同任务组内中心化并除样本标准差加稳定项。
20. 全组同分怎么办？优势0，缺学习信号；需要更有区分度任务/采样，不能伪造奖励差异。
21. PPO与GRPO区别？PPO通常有价值估计，GRPO用组相对奖励；采样成本与方差权衡不同。
22. KL项的作用？约束偏离冻结参考策略，防止只为局部奖励破坏原能力。
23. 裁剪与KL重复吗？相对采样旧策略与冻结参考策略不同，不能混为一谈。
24. 代码哪里真的更新权重？官方Trainer/GRPOTrainer的反向传播与优化器，标量数学函数不会更新。
25. 单轮决策等于完整智能体RL吗？不等，缺少跨轮交互、轨迹归因和环境状态管理。
26. GRPO从SFT继续了吗？当前没有，二者从同基础模型独立初始化，实验必须如此标明。
27. 环境故障应给负奖励吗？当前中止并记录，不让策略学习容器不可用的伪信号。
28. 动作一致率等于修复率吗？不等，多种合法修复可能不同，任务成功需要独立最终测试。
29. 怎样证明训练成功？实际优化步骤、有效损失、可加载权重和独立评估；本次均未发生正式训练。
30. 本项目能写哪些简历成果？可写数据/奖励/训练适配设计与真实工程测试，不能写模型提升或完整多轮RL成果。
