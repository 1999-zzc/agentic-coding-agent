# 基于 Deep Agents 的长程任务规划与自我纠错 Coding Agent

面向 2027 年春招的开源简历项目。当前交付 **Phase 1（第一阶段）：基础 ReAct（推理与行动）编码助手**，不是已经完成的长程规划或自我纠错系统。

输入本地 Bug（缺陷）描述，助手通过容器工具阅读、搜索、修改 Python 源码并运行固定测试；JSONL（逐行 JSON）文件记录执行轨迹。当前仅支持自带的上界遗漏任务，未接入任意 GitHub 仓库。

## macOS 环境配置

推荐 Python 3.11 或 3.12、Docker Desktop，以及 Git。安装 Docker Desktop 后启动应用，确认 `docker info` 成功。Apple Silicon（苹果芯片）可使用原生 ARM 镜像，无需强制平台转换。

在项目根目录执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

如果使用本次验证环境的精确依赖快照，可在相同 Python 3.14/macOS ARM 环境使用：

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

快照是本次环境的安装版本记录，不是跨操作系统的哈希锁文件。项目下限是 Python 3.11，本地本次实际验证为 Python 3.14.6；3.11 的持续集成配置已提供，尚未观察到远程运行结果。

## 无密钥验收

```bash
python -m pytest -q
ruff check .
ruff format --check .
mypy agents algorithms configs memory sandbox
```

默认测试不运行目标项目，只验证可信工程代码。脚本化模型会驱动真正的 Deep Agents / LangGraph（图运行时）工具循环，但不访问模型服务。Docker 验收默认明确跳过，启用方法：

```bash
docker build -f sandbox/Dockerfile -t coding-agent-sandbox:phase1 .
RUN_DOCKER_TESTS=1 python -m pytest tests/test_docker_integration.py -q
```

该验收在真实容器中先复现断言失败，再由测试代码应用已知补丁，最后检查 5 项验收测试通过；它验证隔离执行与任务契约，不测量模型能力。显式启用后，Docker 或镜像缺失会失败，不会静默跳过。

## 使用真实模型

先构建上述镜像。编辑 `configs/default.toml` 中的模型为账户可用型号；示例型号不构成性能推荐。配置会拒绝未知字段和未实现策略。默认调用预算为 12 次模型、24 次工具，每次模型输出上限 2048 个 Token（词元）；请求超时 60 秒、关闭供应商重试。

```bash
export OPENAI_API_KEY='你的密钥'
export CODING_AGENT_MODEL='openai:你的可用模型型号'
export LANGSMITH_TRACING=false
coding-agent --config configs/default.toml --output runs/first-review
```

不要提交真实密钥。`.env.example` 只是示例，程序不自动读取 `.env`。当前真实运行会访问所选模型服务并产生相应费用；容器本身没有网络，也不接收 API（应用程序接口）密钥。源码及工具输出可能发送给模型服务。

`--task-dir` 选择具有 `calculator.py` 和 `issue.txt` 的可信本地示例目录；固定验收仍是镜像中的求和任务，不支持任意项目的自动适配。问题单链接应先人工转换为文本；尚不自动获取链接。

输出：`runs/first-review/trajectory.jsonl` 与修复后的 `calculator.py`。输出目录必须不存在，避免覆盖实验。命令退出码：0 为固定验收通过，1 为验收失败，2 为配置或运行异常。运行异常的轨迹保留在输出目录；无 Docker 不会执行任何目标代码。

## 工作原理与限制

```text
命令行 → 配置验证 → JSONL 记录器 → Docker 受限容器
                    ↓
初始固定测试失败 → create_deep_agent → 模型选择受限工具 → 观察结果 → 再次调用模型
                    ↓
最终固定测试 → 保存修改源码与验收事件 → 清理容器
```

框架负责模型/工具循环、消息状态和上下文管理；项目负责工具允许列表、调用预算、容器生命周期、固定任务与本地轨迹。官方默认文件工具与子代理工具即使被模型伪造调用，也会在执行边界被拒绝。当前工具不提供自由 Shell（命令解释器），仅允许五项固定操作。

容器限制包括 1 CPU（处理器核配额）、256 MiB 内存、64 个进程、无网络、非管理员、只读根目录、移除能力、禁止提权；工作目录与临时目录各 16 MiB，命令超时 15 秒，输出最多 32000 字节。无宿主目录、敏感目录或 Docker 套接字挂载。输入、输出和客户端退出共享命令期限；使用非阻塞管道，无后台读写线程。超时和超量输出会终止客户端进程组并尝试删除整个任务容器。客户端回收额外最多等待 2 秒；每次容器删除命令最多 10 秒，另加最多 2 秒客户端回收。清理失败保留容器名称和待清理状态，允许显式重试；已有原始异常时附加诊断，不覆盖原始错误。镜像构建下载依赖属于可信准备步骤，不是运行目标代码的权限。

Docker 共享宿主内核，适合本阶段可控任务；本项目未证明能抵御恶意内核利用或测试进程被目标代码操纵。固定测试放在只读 `/oracle`，仍不构成对抗性基准评测系统。后续需要独立裁判和更强隔离。

轨迹记录模型输入、可见输出、工具输入/输出、异常、供应商可提供的用量，以及运行起止和独立验收事件。不收集隐藏思维链；用量缺失保存 `null`，不估算。预期工具错误可能作为 `tool_end` 中的错误对象返回；抛出异常记录为 `tool_error`，框架/预算异常由 `run_error` 兜底。轨迹包含问题描述和代码，分享前检查敏感信息。

目前尚无独立 Planning（规划）、Reflection（反思）、Adaptive Replanning（自适应重规划）、策略对照、SWE-bench（软件修复基准）、断点续跑、总词元/成本硬预算或任意仓库导入。没有声称真实模型修复成功率。

设计细节和官方源码依据见 [架构文档](docs/architecture.md)，真实执行结果见 [验收记录](docs/phase1_acceptance.md)。下一阶段和学习问题见 [后续建议](docs/next_steps.md)。此处停止，等待 Code Review（代码审查）和验收。
