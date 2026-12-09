# Phase 2（第二阶段）验收记录

日期：2026-12-09（亚洲/上海）。基线提交为 `75d8f75`；Phase 1 原始实现 `9bde686`、后续清理修复及原始实验记录均保留。原工作区已有未提交的 `AGENTS.md` 长期规范，本阶段不覆盖或夹带提交该变更。

## 结论与进度

| 项目 | 真实结论 |
| --- | --- |
| Phase 1 超时、清理和边界回归 | 45 项通过；既有修复保留，共享全局预算另有新增边界集成测试 |
| Phase 2 离线工程验收 | 132 项通过、12 项默认跳过、17 条第三方警告 |
| 真实 Docker（容器引擎） | 尚未通过；当前找不到命令或桌面应用，构建未能启动；显式集成测试12项因缺少环境失败 |
| 真实模型自动修复 | 未执行；未配置模型密钥/型号，也无新增付费调用授权 |
| 实际模型用量、补丁效果、算法提升 | 未获取；不使用脚本化结果代替，不声明性能提升 |
| 阶段边界 | 显式规划已实现；不进入 Phase 3，未实现反思与动态重规划 |

## 实现范围

- `algorithms/contracts.py`：统一 `TaskSpec`（任务）、`AgentState`（算法状态）、`ExecutionBudget` 的配套数据、`RunResult`（运行结果）、`StepResult`（步骤结果）及计划模式。消息通道继承官方状态，步骤消息增量合并后不再重复保存在步骤摘要。
- `algorithms/budget.py`：唯一共享预算和官方回调。规划、模式修复、各执行图、框架内部模型请求、模型工具及控制器验证共用预算；创建新执行图不能恢复额度。
- `algorithms/planner.py`：普通JSON（结构化数据）输出经Pydantic（数据验证）和DAG（有向无环图）检查，拒绝空/重复/循环/依赖缺失/工具非法/步骤超限；有限模式修复同样消耗预算。
- `algorithms/plan_execute.py`：真实LangGraph（图运行时）节点实现规划、执行、步骤验证、推进、最终验证，失败直接结束。对初始状态、执行顺序和完成集合有确定性检查。
- `agents/runtime.py`：统一策略接口及执行上下文，已有工具循环由Deep Agents（深度智能体框架）承担；修改授权步骤不能只读取后宣称完成。两种策略的最终通过条件一致。
- `evaluation/task_loader.py` 与 `evaluation/judge.py`：多文件任务加载、完整文件哈希和新容器最终裁判；仅带入授权源码，不带入可见测试、缓存或其他运行产物。
- `evaluation/dev_tasks/`：10个版本化受控任务，覆盖边界、逻辑、异常、多文件依赖和回归；原求和任务与裁判文件未修改。
- `agents/cli.py`：保留默认任务与旧运行入口，新增 `--strategy react` / `--strategy plan_execute`；保存结构化结果、轨迹和可导出的最终候选补丁。导出失败不覆盖原步骤失败结果；清理诊断保留原始错误。

## 框架接口核查

本次没有凭空添加框架API（应用程序接口）。实际安装版为 Deep Agents 0.7.41、LangChain（语言模型应用框架）1.5.2、LangGraph 1.2.24。检查了 `StateGraph` 构造、`add_node`、`add_conditional_edges`、官方 `AgentState` 消息通道、`create_deep_agent` 与模型/工具中间件签名，并用实际框架进行脚本模型集成测试。Pydantic模式与计划语义合法性检查由本项目实现，不将官方工具循环当作自主规划算法。

## 真实命令与结果

在隔离工作副本 `/private/tmp/agentic-phase2-20261209` 先完成实现与验收，使用当前仓库 `/Users/zzc/Projects/agentic-coding-agent/.venv/bin/` 下的现有依赖工具；核对差异后同步回当前仓库。测试只执行可信工程代码，目标开发任务没有回退到宿主执行。

```bash
python -m pytest -q --tb=short -p no:cacheprovider
# 132 passed, 12 skipped, 17 warnings in 5.78s
ruff check .
# All checks passed!
ruff format --check .
# 44 files already formatted
mypy agents algorithms configs memory sandbox evaluation
# Success: no issues found in 23 source files
python -m pip check
# No broken requirements found.
```

[完整命令索引](evidence/2026-12-09-phase2/commands.json)、[完整pytest输出](evidence/2026-12-09-phase2/pytest.txt)。索引保存实际工具绝对路径。17条警告来自第三方LangSmith（框架跟踪组件）使用Python 3.14弃用接口；依赖检查还提示缓存目录不可写，但依赖关系检查通过，没有修改权限绕过限制。Python 3.11及远程持续集成尚未验证。

Phase 1 回归单独运行原模型循环、配置、沙箱、子进程和运行控制器测试：

```bash
python -m pytest tests/test_agent.py tests/test_sandbox.py tests/test_subprocess.py \
  tests/test_runner.py tests/test_config_trace.py -q --tb=short -p no:cacheprovider
# 45 passed, 17 warnings in 5.51s
```

本阶段新增测试覆盖正常/非法规划、环、模式修复、步骤失败、越权、全局模型/工具预算、多个模型/执行图不重置额度、词元缺失、正确状态流转、状态注入、相同任务/裁判、最终测试不入模型、源码导出边界和只读测试初始化。通过测试数不是任务修复成功率。

## 真实环境阻塞及证据

`docker info`、镜像构建无法创建进程，因此没有Docker命令退出码或镜像摘要；证据标记为缺失而非成功。显式执行：

```bash
RUN_DOCKER_TESTS=1 python -m pytest tests/test_docker_integration.py \
  tests/test_multifile_docker.py -q --tb=short -p no:cacheprovider
# 12 failed, 17 warnings in 0.18s
# SandboxError: 未找到 Docker；禁止回退到宿主机执行
```

这12项是1项原单文件、10项开发任务及1项文件权限隔离验收；均在容器创建前失败，不证明容器内任务或参考补丁正确。镜像构建、真实超时清理、目标测试、只读归属和新环境最终验证仍待补验。[环境探测](evidence/2026-12-09-phase2/environment.json)、[显式Docker输出](evidence/2026-12-09-phase2/docker_integration.txt)。

两种CLI（命令行）策略各执行一次环境失败路径，均退出码2，未请求模型服务。保存了 [ReAct失败轨迹](evidence/2026-12-09-phase2/environment_react.jsonl) 与[规划后执行失败轨迹](evidence/2026-12-09-phase2/environment_plan_execute.jsonl)，只有运行开始和环境错误，不是修复成功轨迹。模型调用数为0；实际供应商词元用量和真实最终补丁均未获取。没有新增费用或远程推送。

## 必须保留的局限

- `success_criteria`（成功标准）是自然语言说明；实际确定性门槛是工具观察与固定可见测试，不是任意语义目标的证明。
- 累计词元在实际响应后核对，单次可能超额；全程计时为调用边界和清理完成检查，不是所有在途操作的硬抢占，不能称为付费额度硬上限。
- 独立最终测试只注入新容器，模型在执行阶段不能读取；但目标与测试同Python进程，仍可能操纵运行时和测试框架，不构成抵御恶意样本的强可信裁判。
- 仅支持固定源码集合及安全pytest命令模板，没有任意文件增删、任意Shell（命令解释器）或远程仓库导入。10项开发任务不等于SWE-bench（软件修复基准）。

学习材料为 `docs/learning/phase2_planning.md`，包括设计、算法伪代码、源码定位、完整调用链、状态实例、边界、对比、局限和18道面试问答。本阶段创建独立本地版本，停止等待审查；Phase 3 需新的明确指令。
