# 最终 Code Review（代码审查）与架构审查

日期：2026-12-10。基于第五阶段 `e97f031` 与第六阶段原仓库独立提交 `37a60f8`，完成逐模块静态审查、真实官方图/SQLite（本地数据库）工程集成及故障注入。原始任务、隐藏裁判、第一至第六阶段验收和既有实验结果不改写；原 `AGENTS.md` 用户修改保留且不提交。以下结论限于本地同步研究系统，**不代表生产安全认证或真实模型验收通过**。

结论：未发现可复现P0（最高风险）问题；发现并修复4类P1（高风险）问题及必要P2（中风险）问题。四种策略具备真实独立控制逻辑，统一接口已接通；实际容器、模型修复、官方基准和模型训练仍未完成验收。不能将工程通过数、训练数学检查或夹具输出当作算法性能。

## 审查范围与完整架构

[逐文件源码索引](evidence/2026-12-10-final-review/source_inventory.json)列出63个核心/辅助Python（编程语言）文件的定义、项目导入与当前摘要。人工检查核心调用与边界，自动化回归验证行为；配置、40项任务、技能正文、脚本、持续集成与文档一并核对。索引不是仅凭导入次数推断实现有效：协议适配和数值核对函数的用途单独列明。

```mermaid
flowchart TD
    U[公开问题 / 固定任务与版本] --> C[单任务CLI / 可选恢复演示]
    C --> SC[StrategyContext: 同任务/模型/工具/预算/裁判]
    SC --> A[ReAct]
    SC --> B[规划执行]
    SC --> D[规划 + 固定反思]
    SC --> E[自适应恢复规则]
    B --> P[Planner: 结构校验 / DAG / 有界格式修复]
    D --> P
    E --> P
    P --> X[Deep Agents受限模型工具循环]
    A --> X
    X --> T[步骤工具授权 + 全局预算 + 工作区限时串行]
    T --> S[独立Docker工作容器 / 源码白名单 / 可见测试]
    S --> V[确定性验证 / 分类 / 失败签名与进展]
    V --> R[按策略反思 / 局部修复 / 重试 / 重规划 / 终止]
    R --> X
    V --> M[隔离经验与上下文选择]
    M --> X
    V --> J[新容器独立最终裁判]
    J --> O[终态 / 补丁 / 公开轨迹 / 缺失保真的用量]
    H[可选Harness: 技能/子代理/预算和工具日志/图检查点] --> SC
    Q[评测调度: 固定矩阵 / 独立进程 / 断点续跑] --> C
    O --> Z[全任务指标 / 配对 / 消融 / 报告]
    O --> F[授权可见轨迹导出]
    F --> TR[独立training: 数据 / 奖励 / SFT / 单动作GRPO]
```

官方框架复用：Deep Agents（深度智能体框架）的循环/摘要/技能/子代理，LangGraph（图运行时）的消息通道/状态图/检查点语义，LangChain（模型框架）的工具/回调，Transformers/PEFT/TRL（训练/高效适配/强化学习库）的实际优化器。自主实现：计划合法性与调度、证据验证/规则归因、独立结构化反思、自适应动作与依赖失效闭包、经验选择、共享预算、安全限制、恢复一致性协议及评测/训练适配。未宣称提出新的基础模型或验证了启发式收益。

## 核心调用链与完成状态

| 范围 | 实际调用链 | 状态与边界 |
| --- | --- | --- |
| 原单任务 | `agents.cli.run → load_task → DockerSandbox → StrategyContext → get_strategy → verify_patch` | 已接通工程链；真实环境未验收；原入口由操作者自行保证费用授权 |
| ReAct（推理与行动） | `ReActStrategy → build_agent → ReActBoundary → 官方图/五工具 → 独立裁判` | 有限循环；记忆写回未实现，现拒绝启用该组合 |
| 规划执行 | `Planner → validate_plan → PlanExecuteStrategy显式图 → execute_step → verify_step` | Pydantic（数据校验）+Kahn依赖检查、就绪调度和失败停止，非仅提示词 |
| 反思 | `RecoveryStrategy → Verifier → FailureClassifier → ReflectionEngine → 再执行` | 独立模型调用、证据引用/文件白名单/历史核验、次数上限；不是普通自然自纠错 |
| 自适应重规划 | `AdaptivePolicy.decide → LOCAL_REPAIR/RETRY_STEP/REPLAN/ABORT → invalidate_dependents` | 签名去重、进展、预算余量、完成项保留和循环上限均真实参与；阈值待实验 |
| 经验/上下文 | `remember_attempt → EpisodicMemory → selected_memory → ContextSelector` | 三种规划策略接通；任务域隔离；附加文本预算非完整会话账单 |
| 技能/子代理 | `HarnessSession → capability → 官方中间件 → 当前步骤权限交集` | 四技能/四角色，正文不授权；同预算、串行修改；未实际模型验证 |
| 检查点 | `DurableSaver + DurableBudget + ToolExecutor日志 + 源码快照 → 恢复身份校验` | 真实SQLite关闭重开、图中断/非幂等夹具通过；不是只保存消息 |
| 评测 | `benchmark → prepare_plan → run_experiment → worker → 原策略 → metrics/report` | 干净任务环境设计、已完成任务跳过、失败全计分母；无正式模型实验 |
| SWE-bench（软件修复基准） | `swebench_pipeline → run_repair → SWEWorkspace → safe_official_grade` | 固定真实实例/初始提交/候选补丁；真实容器与官方脚本联合验收未完成 |
| 数据/训练 | `training.cli → data/reward → sft或grpo → inference/evaluate` | 离线契约通过；训练依赖/权重/动作数据缺失，实际训练未执行 |

单一 `ExecutionBudget`（执行预算）覆盖规划/格式修复/反思/模型辅助分类/子代理/框架摘要，工具在授权分发前计次，控制器验证和源码导出也计工具预算。创建新执行图不会重置预算；持久预算恢复保留已消费次数。词元在响应后核验，可能一请求超额；在途调用失败用量未知，有累计词元上限则停止。时间为边界检查和底层超时，不是任意用户态/内核操作硬实时抢占；恢复计活动时间、不计停机间隔。

## P0–P3 分级与修复记录

分级：P0为立即危害宿主/秘密或破坏证据的严重问题；P1为可复现安全/正确性/评测隔离问题；P2为局部可靠性、复现或契约缺口；P3为清理/文档一致性。未发现不等于证明不存在。

| 级别/编号 | 原问题与触发 | 实际修复与验证 |
| --- | --- | --- |
| P0 | 本轮未发现可复现问题 | 普通容器安全和真实环境未认证，不能外推绝对安全 |
| P1-01 | `Trajectory`原样记录消息/供应商字段，会保存reasoning_content（推理内容）及思考块 | `memory/trajectory.py`消息白名单+统一结构净化，带推理标记文本整段省略；模型身份/实际用量保留。`test_final_privacy.py`覆盖输入、输出、算法事件与真实用量回退 |
| P1-02 | 默认工具节点同轮并发两次替换，读改写竞态丢一次修改；运行控制路径有锁而原入口无锁 | `agents/tools.py`按沙箱对象共用限时锁，覆盖读取/修改/测试与重复工厂；无新预算、无写入盲重试。17项回归含真实官方图和互斥/等待超时 |
| P1-03 | `prepare_plan`仅按任务路径识别分区，复制测试清单可改标开发任务 | `evaluation/runner.py`同时核对任务ID、规范化源码和完整已注册契约；未知须外部分区，legacy（旧示例）以固定身份摘要兼容。12项复制/改名/空白/判据篡改回归 |
| P1-04 | 原CLI和SWE修复入口继承全局跟踪设置，可默认外发代码 | `local_tracing_only`显式关闭第三方跟踪；演示保留明确开关。测试在环境和父上下文启用跟踪时仍关闭，不发真实网络请求 |
| P2-01 | 工具失败后日志/事件写入再次失败，会覆盖主异常；持久预算finally（结束分支）同类问题 | `harness/tools.py/budget.py`、原CLI与子代理诊断逐项保护并附注原异常；成功时持久化失败仍停止，不伪造提交。7项联合故障回归 |
| P2-02 | ReAct记忆开关只有空检索无经验写回 | `Settings`明确拒绝`react+memory_enabled`，移除空装载；保留其余三策略功能与测试。未假装已实现ReAct记忆优化 |
| P2-03 | Git对象包只在输出完成后检查240MiB，期间可能超限落盘 | `sandbox/docker.py`复用非阻塞管道提供`bounded_run_to_file`，写入前计限、失败删除部分文件；SWE固定提交包使用该接口。4项可信进程/真实Git回归 |
| P2-04 | 检查点JSON或图结构损坏导致初始化失败时可能遗留SQLite连接 | `harness/checkpoint.py`初始化全程错误回收、保留损坏记录；2项实际数据库回归 |
| P2-05 | 训练奖励只看退出0，测试计数矛盾或修改后无新验证仍可能获奖励 | 第六阶段提交前统一`confirmed_visible_pass`，成功筛选/可训练性/奖励共同要求计数及证据时序；不改历史实验 |
| P2-06 | GRPO（组相对策略优化）候选使用可变镜像标签 | 第六阶段`freeze_training_images`先冻结摘要、全候选复用并写训练清单 |
| P2-07 | 本地模型清单只检查已列文件，额外生成配置可改变行为 | 第六阶段拒绝未声明的加载文件与链接，覆盖生成配置/词元器/聊天模板 |
| P3-01 | 规划器缓存最后响应但无消费者；文档泛称全部策略记忆 | 删除未使用缓存/空路径，补当前学习资料与README边界；不删整个有用协议适配器 |
| P3-02 | 未接主链的后端/数学核对可能被误读为生产路径 | 下节明确实际用途；学习文档源码文件引用自动检查无缺失，人工补充调用链核对 |

初期故障注入已复现隐私、并发丢更新和分区绕过等问题。集成修复期间，工具工厂新增settings（配置）契约使旧测试替身产生3–4项失败，已补齐替身契约；一个旧测试原本接受空记忆开关，现保留该参数分支并断言明确拒绝，未删除测试或改裁判求通过。早期格式/类型错误已修正。并非每条中间命令都保留逐字输出，不能把这段摘要称为完整调试日志。最终原始命令结果见下节。

## 未接主链项、重复实现与未完成模块

- `sandbox/backend.py` 的 `RestrictedSandboxBackend`（受限后端）有协议/权限测试，但默认图仍用五工具及官方图内状态后端；这是可选适配，不声称已把它用于全部策略。
- `training.grpo.group_advantages/clipped_objective`（组优势/裁剪目标）是独立数值核对，不执行反向传播。真实优化调用官方 `GRPOTrainer`，当前未运行，不能把数值测试称作训练。
- `run_official`（通用官方评测入口）因上游容器权限要求被预检阻止，不作为已完成的官方验证；实际安全适配链使用`safe_official_grade`，仍未真实联合验收。
- 高风险人工审批有请求摘要绑定接口及命令行预填，但默认工具没有自由高风险命令或自动危险识别，未声称能自动审批任意操作。
- `DurableSaver`（持久保存器）复用官方内存检查点状态语义并自行适配SQLite，不是官方SqliteSaver（数据库保存器）；非生产存储，不接受不可信数据库。
- 常量任务契约/文件摘要用于身份和泄漏防护，未发现把正确答案按任务ID返回的修复逻辑。测试里的脚本模型/字典沙箱/合成词元是明确夹具，用于工程行为；不计正式效果。未发现核心策略占位返回成功或只换提示词冒充算法。
- 未实现/未验收：完整多轮环境强化学习、SFT后连续GRPO、真实训练检查点/损失/比较，分布式配额、任意副作用恰好一次、子代理内部完整会话恢复、真实模型/容器联合验收、正式对照/消融/官方基准成绩。

## 真实测试、证据与指标

[commands.json](evidence/2026-12-10-final-review/commands.json)保存真实命令、退出码及输出。使用本地Python 3.14.6和原环境依赖；没有安装训练包或升级核心包，Python 3.11及远程持续集成尚未实测。

| 命令/验收 | 真实结果 |
| --- | --- |
| `python -m pytest -q -ra --tb=short` | **600 passed、46 skipped**，17条上游弃用警告；含单元、框架工程端到端、权限、并发、恢复与故障注入 |
| `ruff check .` / `ruff format --check .` | 通过；160个文件 |
| `mypy agents algorithms configs memory sandbox evaluation harness training` | 64个源码文件通过（包含2个原示例静态检查文件） |
| `python -m pip check` | 无依赖冲突；不代表未安装训练依赖已验证 |
| `python -m agents.cli --help` | 通过 |
| `python -m harness.cli --dry-run --skills --multi-agent` | 通过，无模型请求；`--execute`无授权指纹预期退出2 |
| `python -m training.cli sft` | 命令退出0，ready=false（不可训练），不下载模型 |
| `RUN_TRAINING_TESTS=1 python -m pytest tests/test_training_engine.py -q -ra` | 1跳过：无训练依赖；未运行优化器 |
| `RUN_DOCKER_TESTS=1 python -m pytest -m docker -q --tb=short` | **45 failed、601 deselected**：无Docker，无宿主回退 |
| 当前文本/历史模式扫描 | 当次332个可提交文件与349个本地历史小型Git对象无密钥模式命中；非完整秘密证明，后续文档数可能增加 |

默认46项跳过为45项需要真实Docker和1项训练引擎。显式容器测试失败与默认跳过分开报告，不把跳过说成通过。SQLite/官方图/可信子进程实际运行，目标代码只在模拟字典中被当作文本；无不可信目标在宿主执行。真实容器不可用，不能证明实际CPU（处理器）/内存/进程/磁盘隔离、崩溃或图/工作区恢复全部成立。

[历史完整性](evidence/2026-12-10-final-review/historical_integrity.json)核查148份原任务/裁判/阶段验收/证据/实验记录未改变，第六阶段验收证据亦未改写。[环境](evidence/2026-12-10-final-review/environment.json)记录Docker和模型条件；[历史模式扫描](evidence/2026-12-10-final-review/history_pattern_audit.json)只报告对象/规则，不输出敏感匹配值。[学习资料路径核对](evidence/2026-12-10-final-review/documentation_paths.json)无缺失核心Python引用，不代替语义审阅。

| 实验量 | 当前真实值/缺失原因 |
| --- | --- |
| 本地任务目录 | 40项，开发/独立测试各20项，8类，简单15/中等20/困难5；不代表已被模型修复 |
| 正式模型对照/消融样本 | 0；配置计划为开发300/测试300/开发消融360，不是执行结果 |
| 模型解决率/通过率/恢复率/延迟/成本/真实供应商词元 | **缺失**；无正式模型样本，不填0、不画提升曲线 |
| 官方SWE-bench成绩 | **缺失**；仅5调试+20正式子集身份，无子集得分或完整基准成绩 |
| 训练数据审计 | 2份真实环境失败日志，去重1条空轨迹、0个动作，不能训练 |
| Base/SFT/GRPO（基础/监督微调/组相对优化）效果 | **缺失**；无实际模型推理/训练或适配器产物 |
| 本轮付费模型调用、云设备购买、远程推送 | 均0；没有据密钥存在擅自消费 |

统计实现保留失败/超时/预算/环境错误的全任务分母，另报预先定义有效环境集合；真实用量缺失保持缺失并给覆盖率。任务/版本/重复配对，任务簇重采样；配置及实现指纹变化需新预检与费用授权。新工程修复和后训练不能计入旧算法结果或声称收益显著。

## 已知限制与人工审查重点

1. 普通Docker共享内核，不能承诺绝对安全；候选Python与测试同进程仍可影响裁判，当前用于可控非对抗任务，不能当强对抗基准认证。
2. 隐藏裁判在新环境，仅控制器终局使用；官方镜像可能残留隐藏材料，安全镜像审计与ARM（处理器架构）兼容均未真实验证。未知代码语义相似性无法靠空白指纹完全阻止，任务家族划分仍需人工复核。
3. 轨迹过滤仅识别已知结构/推理标记，不保证普通源码、异常或正文没有秘密。图检查点保留官方原始状态，仍可能含供应商字段和代码，是0600权限的可信本地敏感材料，不可直接发布或训练；授权数据导出另有白名单和质量检查。
4. 同一工作区串行锁有期限，但操作先后不保证与模型列举顺序完全一致；依赖修改应分轮执行，同一旧文本第二次替换可明确失败。全局时间/词元边界非硬费用保证。
5. 恢复针对受限源码快照、图和操作日志；任意外部副作用、子代理内部状态与经验文件跨数据库事务不保证恰好一次；强制进程死亡下逐字一致恢复仍待专项验收。SQLite单条64MiB限制不是磁盘总配额，本地全部轨迹/工作日志也未设置总磁盘配额。
6. 训练库API（接口）已按固定官方源码核查，但依赖/权重未安装；Mac（苹果电脑）M5/16GiB只读硬件确认，不代表MPS（苹果图形后端）训练已可运行，资源估算不是实测。
7. 任务协议仍是预配置的Python（编程语言）项目/固定命令/源码白名单，40项为自建可控任务，不代表任意GitHub问题可自动准备环境；未实现通用Issue（问题单）抓取、任意依赖安装或无限制仓库执行。
8. 许可仍需人工复核：项目MIT（宽松许可证）不覆盖所有依赖/目标数据/模型；第六阶段模型卡声明Apache-2.0，未安装可选训练依赖的许可证/版本联合验证仍待完成。未再分发模型权重或标准答案。

## 核心源码阅读顺序

1. `configs/settings.py`、`algorithms/contracts.py`：配置、任务/计划/结果边界。
2. `agents/cli.py → agents/runtime.py → agents/react.py → algorithms/react.py/budget.py`：官方循环、策略接口、预算及工具授权。
3. `agents/tools.py → sandbox/docker.py/helper.py → evaluation/judge.py`：串行工具、管道与容器隔离、独立裁判。
4. `algorithms/planner.py → plan_execute.py → verifier.py → failure_classifier.py`：结构规划、状态图与证据。
5. `reflection.py → adaptive_replanning.py → recovery.py → memory/episodic_memory.py/context_selector.py`：独立反思、规则动作、依赖保留与记忆。
6. `harness/session.py → checkpoint.py/budget.py/tools.py → skills.py/subagents.py/observability.py`：图/工作区恢复、能力交集和默认隐私。
7. `evaluation/catalog.py/runner.py → metrics.py/report.py → swebench_pipeline.py/swebench_adapter.py`：分区、调度、统计、官方适配限制。
8. `training/contracts.py/data.py/reward.py → sft.py/grpo.py/rollout.py → inference.py/evaluate.py`：授权数据、奖励、训练范围与未验收边界。
9. 对照每个模块的测试和本报告问题表，最后阅读学习资料与简历，不先背未经复现的结论。

## 最终简历推荐内容

以下可选条目需按本人实际源码理解、参与及实验范围调整；项目由Codex（开发辅助工具）辅助实现，不虚构企业经历、全部独立手写或模型提升。

- 基于Deep Agents与LangGraph构建可切换编码智能体研究框架，统一四种策略、任务、工具、预算及独立终局裁判，实现可审计执行轨迹。
- 实现结构化规划与DAG（有向无环图）校验、确定性失败证据/分类、独立反思及预算约束的自适应恢复规则，支持依赖失效和有效完成步骤保留；收益尚待真实实验。
- 完成受限容器工具、权限交集、默认本地跟踪、图检查点/源码快照/操作日志一致性和故障处理；通过官方图/数据库工程测试，明确真实容器和模型验收未完成。
- 建设40项版本化任务目录及20/20家族隔离分区，实现批量重复/配对/消融配置与断点续跑，保留失败分母和缺失指标；不声称已有正式成功率或官方成绩。
- 可选研究表述：实现授权可见轨迹、可见测试奖励、动作SFT/LoRA和单决策GRPO训练适配及独立评测代码，尚未实际训练模型，未实现完整多轮强化学习。

不推荐写“生产级安全”“修复率提升X%”“节省Y%词元”“完成SWE-bench榜单”“已训练GRPO模型”。600项工程通过不能换算模型成功率。下一步应由人工审阅本次差异，再补真实环境和明确费用方案后的独立实验；本轮停止开发，等待审查。

## 逐模块源码索引

下表从真实抽象语法树生成顶层定义，结合上述调用链审查；空定义仅代表包初始化或常量模块。完整摘要和项目依赖见证据JSON（结构化数据）。

| 源码 | 实际顶层对象 |
| --- | --- |
| `agents/__init__.py` | 包初始化/导出 |
| `agents/cli.py` | run, main |
| `agents/react.py` | build_agent |
| `agents/runtime.py` | Strategy, StrategyContext, ReActStrategy, get_strategy |
| `agents/tools.py` | _workspace_lock, make_tools |
| `algorithms/__init__.py` | 包初始化/导出 |
| `algorithms/adaptive_replanning.py` | Action, PolicyConfig, DecisionInput, Decision, failure_signature, invalidate_dependents, retain_valid_completed, AdaptivePolicy |
| `algorithms/budget.py` | ExecutionBudget, BudgetCallback |
| `algorithms/contracts.py` | validate_python_path, fixed_test_command, TaskSpec, PlanStep, Plan, StepResult, RunResult, AgentState |
| `algorithms/failure_classifier.py` | FailureClassification, _text, classify_failure, FailureClassifier |
| `algorithms/plan_execute.py` | StateTransitionError, next_ready_step, PlanExecuteStrategy |
| `algorithms/planner.py` | PlanningError, validate_plan, Planner |
| `algorithms/react.py` | BudgetExceeded, ReActBoundary |
| `algorithms/recovery.py` | RecoveryState, signature_of, RecoveryStrategy |
| `algorithms/reflection.py` | ReflectionError, ReflectionLimitError, ReflectionResult, ReflectionEngine |
| `algorithms/verifier.py` | VerificationResult, _count, verify_feedback, Verifier |
| `configs/__init__.py` | 包初始化/导出 |
| `configs/settings.py` | Settings |
| `memory/__init__.py` | 包初始化/导出 |
| `memory/context_selector.py` | ContextBudgetExceeded, ContextSelection, ContextSelector |
| `memory/episodic_memory.py` | AttemptRecord, EpisodicMemory |
| `memory/trajectory.py` | local_tracing_only, _public_value, public_message, public_usage, Trajectory |
| `sandbox/__init__.py` | 包初始化/导出 |
| `sandbox/backend.py` | RestrictedSandboxBackend |
| `sandbox/docker.py` | SandboxError, bounded_run, bounded_run_to_file, _bounded_run, evaluation_labels, harness_labels, DockerSandbox |
| `sandbox/helper.py` | safe_path, perform |
| `sandbox/manager.py` | LeaseStatus, SandboxState, SandboxLease, SandboxManager |
| `evaluation/__init__.py` | 包初始化/导出 |
| `evaluation/ablation.py` | comparison_variants, ablation_variants |
| `evaluation/benchmark.py` | probe_environment, main |
| `evaluation/catalog.py` | CatalogTask, _manifest_path, load_catalog, select_tasks |
| `evaluation/contracts.py` | Variant, ExperimentConfig, EvaluationRecord, fingerprint |
| `evaluation/judge.py` | verify_patch |
| `evaluation/metrics.py` | as_records, percentile, wilson_interval, _numeric_summary, _bootstrap_mean, compute_metrics, variant_name, summarize_by_variant, summarize_subgroups, _numeric_pair_differences, paired_analysis |
| `evaluation/report.py` | _cell, _flatten, _svg_bars, _failure_analysis, write_report |
| `evaluation/runner.py` | _normalized_source_hash, prepare_plan, _cleanup_containers, _events, execute_job, run_experiment |
| `evaluation/swebench_adapter.py` | SWEAdapterError, SWEInstance, load_instances, load_hf_instances, freeze_subsets, preflight, official_command, run_official, write_prediction, validate_patch, write_base_pack, SWEWorkspace, _official_helper, safe_official_grade, main, validate_image_audit, SWEAgentTask, run_repair |
| `evaluation/swebench_pipeline.py` | prepare_swe_tasks |
| `evaluation/task_loader.py` | load_task, list_dev_tasks |
| `evaluation/worker.py` | main |
| `harness/__init__.py` | 包初始化/导出 |
| `harness/budget.py` | DurableBudget |
| `harness/checkpoint.py` | RecoveryError, DurableSaver |
| `harness/cli.py` | main |
| `harness/observability.py` | LocalObserver |
| `harness/session.py` | HarnessOptions, implementation_hash, cleanup_owned_containers, HarnessSession |
| `harness/skills.py` | CapabilityBundle, SkillSpec, SkillError, estimate_tokens, SkillCatalog, SkillBackend, SkillActivation, build_skills |
| `harness/subagents.py` | DelegationInput, RoleResult, RejectParallelTools, SerializedDelegation, build_subagents |
| `harness/tools.py` | digest, ApprovalRequired, ToolExecutor, JournaledTool |
| `training/__init__.py` | 包初始化/导出 |
| `training/artifacts.py` | write_json |
| `training/cli.py` | main |
| `training/contracts.py` | DataError, fingerprint, public_text, Strict, PublicTask, Action, VisibleMessage, ToolResult, VisibleTestEvidence, Transition, Episode |
| `training/data.py` | Source, DataManifest, DatasetResult, safe_path, load_manifest, visible_evidence, _tool_payload, convert_events, build_dataset, write_dataset, read_episodes |
| `training/evaluate.py` | metrics, compare, compare_environments |
| `training/grpo.py` | group_advantages, clipped_objective, GRPOConfig, validate_rl_tasks, freeze_training_images, train_single_step |
| `training/hardware.py` | probe, memory_estimate |
| `training/inference.py` | validate_artifact, LocalPolicy |
| `training/model_registry.py` | ModelConfig, dependencies, file_hash, validate_snapshot |
| `training/reward.py` | RewardConfig, confirmed_visible_pass, score_episode |
| `training/rollout.py` | parse_action, initial_observation, run_candidate |
| `training/sft.py` | SFTConfig, SFTExample, action_prompt, examples, validate_splits, tokenize_example, collate, preflight, local_components, train_sft |
| `scripts/audit_repository.py` | audit |

## 后续容器验收修复（2026-12-10）

`04ff730`在GitHub Actions（持续集成）已完成双Python版本离线检查和镜像构建，容器集成为102通过、2失败。已定位并复现同秒等长修改复用旧字节码，新增统一缓存隔离及确定性回归。此次结果与先前600通过/46跳过属于不同检查快照，原记录保留；当前检查与远程结果见[字节码专项验收](bytecode_cache_acceptance.md)。

修复提交`cd2506d`的[远程验收](https://github.com/1999-zzc/agentic-coding-agent/actions/runs/48524954476)现已通过：Python 3.11.18/3.14.10各607通过、48跳过，规范/类型检查通过；镜像构建成功，容器测试作业106通过、0失败。原先“真实Docker未通过”保留为历史审查快照，当前固定任务容器链路状态以该专项为准；真实模型及训练/官方成绩仍缺失。
