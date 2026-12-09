# Phase 1（第一阶段）实际验收记录

最新复验：2026-11-24（亚洲/上海）。工作目录：`/Users/zzc/Projects/agentic-coding-agent`。复验起点为本地提交 `9bde686`。

## 验收状态

| 验收项 | 本次真实结论 | 证据 |
| --- | --- | --- |
| 自动化测试通过 | **通过**：44 项通过，默认跳过 1 项真实容器测试 | [测试原始输出](evidence/2026-11-24/automated_tests.txt) |
| 真实 Docker（容器）验收通过 | **未通过验收，环境阻塞**：Docker 命令和 Desktop（桌面应用）均未找到；显式启用集成测试后是 1 项失败，不能写成通过 | [环境探测](evidence/2026-11-24/environment.json)、[显式集成测试输出](evidence/2026-11-24/docker_integration.txt) |
| 真实模型自动修复成功 | **尚未启动**：缺少 Docker，同时未配置模型密钥和型号；模型服务请求数为 0 | [真实环境结果](evidence/2026-11-24/real_environment_results.json) |
| 尚未验证的能力 | 镜像能否成功构建、实际容器资源限制与超时清理、真实模型修复效果、真实 Token（词元）用量以及其他 Python 版本 | 不能从模拟或脚本化测试推导上述结论 |

本次只修复 Phase 1 的代码审查问题，不进入 Phase 2。没有使用付费模型，没有产生真实模型修复成功率或性能数据。完成后仅作本地 Git Commit（版本提交），不推送远程。

## 修复内容和自动化验证

原 `bounded_run()`（受限命令执行）在 `wait(timeout=...)`（限时等待）之前同步写入标准输入，存在拒读输入导致的无限等待；后台输出线程及无期限进程回收也会破坏超时边界。现以非阻塞管道和单调时钟期限统一限制输入、输出及进程退出，并在结束后终止客户端进程组、关闭无缓冲管道，最多再等 2 秒回收客户端。

原 `close()`（容器清理）失败会覆盖原始异常，且提前清除状态导致无法重试。现保留待清理状态，禁用继续执行，支持明确重试和成功后的幂等关闭。已有异常时附加清理诊断并保留原始异常对象及回溯；没有原始异常时清理失败仍报错。命令行输出和 `run_error.notes`（运行错误补充字段）同时保存补充信息。

新增 18 项用例，覆盖大输入拒读、双向数据传输、提前关闭输入、输出结束但进程未退出、后代持有输出管道、超量输出、进程回收失败、启动/执行/业务三类原始异常保留、删除超时与非零退出、清理重试及幂等、诊断输出和落盘。子进程测试只执行测试自写的可信代码，未在宿主机执行目标项目。

最终真实执行命令：

```bash
.venv/bin/python -m pytest -q --tb=short
# 44 passed, 1 skipped, 17 warnings in 5.53s

.venv/bin/ruff check .
# All checks passed!

.venv/bin/ruff format --check .
# 28 files already formatted

.venv/bin/mypy agents algorithms configs memory sandbox
# Success: no issues found in 13 source files

.venv/bin/python -m pip check
# No broken requirements found.
```

命令退出码均为 0，详见[自动化结果索引](evidence/2026-11-24/automated_results.json)。17 条警告仍来自 LangSmith（框架跟踪组件）使用 Python 3.14 弃用接口，没有隐藏。默认唯一跳过项为 `test_bug_reproduce_fix_and_pass`，它需要显式开启，不能计入已通过的容器验收。

本机 Python 3.14.6、macOS ARM（苹果芯片）；Deep Agents 0.7.41、LangGraph 1.2.24、LangChain 1.5.2。项目类型检查通过不表示第三方依赖本身经过全面类型验证。

## 真实 Docker 检查、构建和集成测试

检查了当前命令搜索路径、系统及用户应用目录、Docker Desktop 内置命令路径，以及常见安装路径，均未找到 Docker。没有安装或启动其他容器产品来替代真实环境。

尝试以下两条命令时均在创建进程前因 `docker` 不存在而受阻，没有镜像生成：

```bash
docker info
docker build -f sandbox/Dockerfile -t coding-agent-sandbox:phase1 .
```

记录见 [Docker 检查](evidence/2026-11-24/docker_info.txt) 和[镜像构建](evidence/2026-11-24/docker_build.txt)。记录中的退出码为 `null`（无），表示命令无法启动，不是 Docker 命令执行后返回了成功或失败状态。

随后实际显式运行：

```bash
RUN_DOCKER_TESTS=1 .venv/bin/python -m pytest tests/test_docker_integration.py -q --tb=short
# 1 failed, 17 warnings in 0.02s
# SandboxError: 未找到 Docker；禁止回退到宿主机执行
# 退出码 1
```

这是环境前置条件失败，容器尚未创建，不能称为真实 Docker 验收通过；也没有退回宿主机执行目标测试。删除命令、资源限制及容器内测试仍待实际验证。

## 真实模型任务、轨迹及产物

只检查密钥环境变量是否存在，不读取或记录其值。`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GOOGLE_API_KEY`、`CODING_AGENT_MODEL` 和 `OPENAI_BASE_URL` 均未设置；项目根目录也没有 `.env`。没有可验证的密钥或明确配置的模型，故没有请求模型服务或消耗费用。

实际执行命令行的环境失败路径：

```bash
.venv/bin/coding-agent --output runs/phase1-review-2026-11-24
# 运行失败：SandboxError: 未找到 Docker；禁止回退到宿主机执行
# 退出码 2
```

保存了[终端输出](evidence/2026-11-24/agent_environment_failure.txt)，以及本地 `runs/phase1-review-2026-11-24/trajectory.jsonl`（逐行 JSON 轨迹）。经检查不含密钥的轨迹副本也保存为[环境失败轨迹](evidence/2026-11-24/agent_environment_trajectory.jsonl)，便于本地提交审查。该文件只有 `run_start`（运行开始）与 `run_error`（运行错误），**没有模型调用、工具调用或修复成功事件**。

| 所请求产物 | 实际状态 |
| --- | --- |
| Trajectory（执行轨迹） | 仅环境失败轨迹已保存；没有真实模型修复轨迹 |
| 最终补丁 | 不存在，结果为 `null`；没有由模型生成或应用修复 |
| 测试结果 | 自动化与显式容器测试的真实输出均已保存；不存在容器内目标测试结果 |
| 实际 Token（词元）用量 | 未获取，结果为 `null`；模型请求数为 0，不用脚本化用量代替真实用量 |

本次代码审查修复将通过本地版本提交保存，它与“真实模型生成的最终补丁”是两类不同产物。

## 待补验收与历史记录

安装并启动 Docker Desktop 后，重新构建镜像和显式运行集成测试。具备有效密钥、明确模型及相应调用授权后，再按 README 运行一次真实任务，保留轨迹、修复源码/补丁、初始与最终测试结果及供应商返回用量。缺少供应商用量时应保留 `null`，不得估算补齐。

2026-11-21 的初次离线验收为 26 项通过、1 项跳过；当时同样没有 Docker 与真实模型成功证据。本次新增回归覆盖，将离线通过数更新为 44，但完整修复闭环仍未验收。其他 Python 版本及远程持续集成运行结果也尚未验证。

## 2026-12-09 增量复验（保留上述历史记录）

Phase 2（第二阶段）开发前再次核查既有 `bounded_run()`（受限命令执行）与容器清理：非阻塞输入输出、单调期限、有限回收及原始异常补充诊断的修复已在 `75d8f75` 保存，本次没有回滚这些修复。原模型循环、配置、沙箱、子进程与运行控制器回归45项通过；全局模型/工具预算的新边界与跨执行图测试另在新阶段覆盖。

真实Docker（容器引擎）仍无法启动，原Docker测试显式执行后因找不到命令失败；没有费用授权或已配置模型，未进行真实模型调用。完整修复闭环仍未验收通过。原始源码、裁判与2026-11-24证据未修改；新增证据与详细命令见 `docs/phase2_acceptance.md` 及 `docs/evidence/2026-12-09-phase2/`。
