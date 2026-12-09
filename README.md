# 基于 Deep Agents 的长程任务规划与自我纠错 Coding Agent

用于2027年春招的开源算法项目。当前已实现 Phase 3（第三阶段）的可见反馈验证、独立反思、自适应重规划和经验选择，同时保留 ReAct（推理与行动）及 Plan-and-Execute（规划后执行）基线。两者共用任务、模型、受限工具、全局预算及新容器最终裁判。

**开发进度：** Phase 1 的基础循环及超时/清理修复已保存历史版本；Phase 2 代码和离线工程验收已完成，真实 Docker（容器引擎）与真实模型端到端验收仍受环境阻塞。Phase 3 已完成离线工程实现与验收，真实容器/模型效果尚未验收；未宣称任意语义验证或算法提升，Phase 4 尚未启动。

## macOS 开发配置

使用 Python（编程语言）3.11+，推荐在本地隔离环境中安装项目：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

本次实际验证环境为 Python 3.14.6；框架接口根据已安装 Deep Agents（深度智能体框架）0.7.41、LangChain（语言模型应用框架）1.5.2、LangGraph（图运行时）1.2.24源码及签名检查。`requirements-lock.txt` 是初始环境依赖快照，不是跨平台哈希锁文件；远程持续集成结果尚未验证。

## 离线工程检查

```bash
python -m pytest -q
ruff check .
ruff format --check .
mypy agents algorithms configs memory sandbox evaluation
```

默认不执行不可信目标代码。脚本化模型会运行真实框架状态图，容器存根仅验证接口；均不代表真实模型修复效果。真实容器测试默认跳过，需要显式启用：

```bash
docker info
docker build -f sandbox/Dockerfile -t coding-agent-sandbox:phase1 .
RUN_DOCKER_TESTS=1 python -m pytest tests/test_docker_integration.py tests/test_multifile_docker.py -q
```

镜像名称继续兼容原默认配置，但需从当前 Dockerfile（容器镜像构建文件）构建。任务清单可指定镜像引用，实验时应固定镜像摘要，不将可变标签混作同一环境。构建需要下载可信依赖；运行容器无网络、无宿主挂载、非管理员、只读根目录，并保留处理器、内存、进程和命令限制。无 Docker 时明确失败，禁止宿主执行回退。

## 两种策略的运行方式

真实调用前须具备有效模型密钥、明确模型型号以及费用授权。环境中存在密钥本身不构成授权；本次没有发起付费请求。`.env.example`（环境变量示例）不自动加载，不能提交真实密钥。所选模型服务会收到问题描述和可见源码信息。

```bash
export OPENAI_API_KEY='你的密钥'
export CODING_AGENT_MODEL='openai:你已获授权使用的模型型号'
export LANGSMITH_TRACING=false

# 兼容原默认任务与默认react策略
coding-agent --output runs/react-review

coding-agent --strategy react --task-dir evaluation/dev_tasks/pricing_tax --output runs/pricing-react
coding-agent --strategy plan_execute --task-dir evaluation/dev_tasks/pricing_tax --output runs/pricing-plan
```

配置文件默认为 `configs/default.toml`，可用 `--config` 指定；`--strategy` 覆盖配置中的策略，环境变量可覆盖模型。原 `evaluation/tasks/off_by_one` 目录和 `run(settings, task_dir, output)` 入口继续可用，旧裁判文件没有修改。

输出目录必须不存在。成功导出时保存源码、`final.patch`（最终候选补丁）、`result.json`（结构化结果）和 `trajectory.jsonl`（逐行JSON执行轨迹）。失败时保留运行错误或步骤结果；无法导出时记录跳过原因，不伪造补丁。补丁存在不等于已通过验收，必须检查结果状态与独立裁判事件。退出码0表示通过、1表示算法/裁判未通过、2表示配置或运行异常。

## 算法与统一预算

- `react`：官方模型/工具循环，不先建立独立计划。
- `plan_execute`：模型输出结构化子任务，经过模式、授权和DAG（有向无环图）验证后进入显式状态图。按照依赖执行，步骤失败直接停止；无效计划可有限次修复格式及依赖，不执行失败后重规划。
- 默认总预算：12次模型调用、24次工具/控制器操作、每次模型输出上限2048个 Token（词元）、全程300秒；规划最多8步，模式修复最多1次。规划、格式修复、多个执行图和框架内部调用都共享同一预算对象。
- 初始、步骤和最终控制器测试计入工具预算，源码导出也计入；初始化和清理不逐项记为模型工具调用，但计入全程时间。实验必须保持同一口径。
- `max_total_tokens`（累计词元上限）可选。没有供应商用量时保存缺失；启用上限后缺失用量会停止。用量在响应返回后核对，单次请求可能超额，不能当费用硬上限。
- 全程期限在调用边界和清理结束后检查；模型请求与容器命令各有超时，尚不是所有在途调用的硬抢占。调用次数则使用共享原子上限，不因创建新执行图而重置。

步骤目标及成功说明是自然语言；确定性门槛为成功工具观察，授权包含修改或测试操作时还需固定可见测试通过。不能把这称作任意语义目标的自动证明。

## 多文件任务与独立裁判

`evaluation/dev_tasks/` 中有10个可控开发任务，覆盖边界、逻辑、异常处理、多文件依赖和回归。`task.json`（任务清单）包含问题、初始源码、可见测试、独立最终测试、固定命令、镜像、版本及完整文件SHA256（摘要）；加载时只读取文本，不在宿主导入目标模块。

当前源码集合固定，不能任意增删文件；测试命令仅支持经过校验的固定pytest（测试框架）模板。工具允许读取可见测试，但不能修改测试或读取最终裁判。最终测试只在新建评测容器注入，仅带入白名单源码，不带入可见测试、缓存或运行产物。验证之后不再给模型隐藏测试反馈。

最终测试与目标Python代码仍在同进程执行，目标可能操纵模块、测试框架或退出行为；新容器不能消除解释器内作弊。Docker共享宿主内核，当前也不是强对抗虚拟化裁判。开发任务测试未实际在Docker中运行前不能称为完整任务验收。

文档入口：[架构](docs/architecture.md)、[Phase 1历史验收](docs/phase1_acceptance.md)、[Phase 2验收](docs/phase2_acceptance.md)、[Phase 2学习文档与18道问答](docs/learning/phase2_planning.md)、[开发任务说明](evaluation/dev_tasks/README.md)。该记录为第二阶段交付入口，第三阶段增量说明见下文。

## 第三阶段策略与独立记忆开关

```bash
coding-agent --strategy plan_reflection --task-dir evaluation/dev_tasks/pricing_tax --output runs/fixed-reflection
coding-agent --strategy adaptive_replanning --task-dir evaluation/dev_tasks/pricing_tax --output runs/adaptive
coding-agent --strategy adaptive_replanning --memory --memory-strategy recent --output runs/recent
coding-agent --strategy adaptive_replanning --memory --memory-strategy relevance --output runs/relevance
coding-agent --strategy plan_execute --no-memory --output runs/baseline
```

真实调用仍须有效模型配置与费用授权。记忆检索默认关闭；纠错尝试可保存在本次运行的 `memory.jsonl`（经验记录），不自动读取其他任务。最近/相关性策略只选择经验附加文本，保留官方会话摘要；前后词元默认明确标估算，关键证据超额则失败，不声称压缩了完整会话。

`max_attempts`（最大尝试）、`max_reflections`（最大反思）、`max_replans`（最大重规划）、`max_step_retries`（最大临时重试）及剩余预算阈值均在配置中。规则阈值未经性能实验验证；模型与工具、验证、反思、规划和可选分类共享全局预算。环境错误停止，真实工具超时关闭容器后不支持自动重建恢复。隐藏最终裁判是终点，不回流纠错或记忆。

文档：[Phase 3验收](docs/phase3_acceptance.md)、[源码学习与25道问答](docs/learning/phase3_reflection_replanning.md)。本阶段结束后等待审查，不进入 Phase 4。
