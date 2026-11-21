# Phase 1（第一阶段）实际验收记录

日期：2026-11-21（亚洲/上海）。工作目录：`/Users/zzc/Projects/agentic-coding-agent`。

## 结论

代码实现与离线验收已完成；真实 Docker（容器）和真实模型端到端验收尚未完成。本次未进入下一阶段、未提交或推送版本库，也未生成模型性能数据。

## 环境与命令

本机实际 Python 3.14.6，macOS Apple Silicon（苹果芯片）；Deep Agents 0.7.41、LangGraph 1.2.24、LangChain 1.5.2。通过 `.venv`（项目隔离环境）安装依赖并成功执行可编辑安装：

```bash
.venv/bin/python -m pip install -e . --no-deps
```

最后一次测试命令与实际摘要：

```bash
.venv/bin/python -m pytest -q --tb=short
# 26 passed, 1 skipped, 17 warnings in 1.40s

.venv/bin/ruff check .
# All checks passed!

.venv/bin/ruff format --check .
# 25 files already formatted

.venv/bin/mypy agents algorithms configs memory sandbox
# Success: no issues found in 13 source files

.venv/bin/python -m pip check
# No broken requirements found.

.venv/bin/coding-agent --help
# 成功显示配置、任务目录、输出目录参数
```

17 条警告来自 LangSmith（框架跟踪组件）使用 Python 3.14 弃用接口 `asyncio.iscoroutinefunction`；没有将这些警告隐藏。通过项目类型检查不表示第三方依赖本身经过全面类型验证。

测试覆盖真实官方图的模型/工具循环、模型可见工具集合、伪造越权工具调用、两类调用预算、框架内部模型请求预算、用量和异常日志、配置拒绝、容器参数组装、超时清理、路径及符号链接检查、唯一文本替换、搜索，以及控制器独立判定成功而不采信模型自述。控制器测试使用明确标注的容器存根，不执行目标代码。

## 真实环境失败路径

实际执行：

```bash
.venv/bin/coding-agent --output runs/environment-check
# 运行失败：SandboxError: 未找到 Docker；禁止回退到宿主机执行
# 退出码 2
```

生成 `runs/environment-check/trajectory.jsonl`，含 `run_start` 和 `run_error` 两个真实事件。`runs/` 为本地输出且已被忽略。没有 Docker 容器实际运行，也没有访问模型服务。

默认跳过的唯一测试是 `tests/test_docker_integration.py::test_bug_reproduce_fix_and_pass`，原因是未设置显式开关且本机未检测到 Docker。该测试已实现，但不可将“已实现”描述为“实际通过”。启用后环境缺失会使测试失败。

## 待补验收

安装并启动 Docker Desktop 后：

```bash
docker build -f sandbox/Dockerfile -t coding-agent-sandbox:phase1 .
RUN_DOCKER_TESTS=1 .venv/bin/python -m pytest tests/test_docker_integration.py -q
```

之后配置真实模型与密钥，按 README.md 运行 `coding-agent`。只有容器验收和真实模型运行都完成，才能验收完整修复闭环。不能从脚本化模型推导模型修复成功率。本次没有在其他 Python 版本执行验证；持续集成工作流只完成配置，未提交触发远程运行。
