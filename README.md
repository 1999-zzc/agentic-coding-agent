# 基于 Deep Agents 的长程任务规划与自我纠错 Coding Agent

面向2027年春招的开源学习与简历项目：输入Python（编程语言）缺陷描述，在容器内定位、修复和测试，保存可审计轨迹，并在固定条件下比较策略。

**当前进度：Phase 6（第六阶段）独立后训练研究代码与离线验证已交付；未执行真实模型训练；固定任务容器集成已通过远程验收，真实模型端到端仍待验证。** 第一至第四阶段版本与实验记录保留。当前没有真实模型修复率、算法提升或官方基准成绩；新增工程功能默认关闭，不追溯计入历史算法结果。没有企业实习背景或独立个人完成的虚构声明：项目使用Codex（代码开发助手）辅助实现与测试，使用者需按学习资料自行复现、理解并说明贡献。

## 系统架构

```mermaid
flowchart TD
    U[问题描述与固定任务] --> CLI[原单任务CLI / 可选恢复CLI]
    CLI --> S[策略: ReAct / 规划执行 / 反思 / 自适应重规划]
    S --> DA[Deep Agents官方模型工具循环]
    DA --> H[可选Harness: 技能 / 子智能体 / 操作日志 / 检查点]
    H --> SM[沙箱管理器: 并发槽 / 生命周期 / 状态监控]
    DA --> D[受限Docker源码与可见测试]
    SM --> D
    D --> S
    S --> J[新建容器中的独立最终裁判]
    J --> O[结果 / 候选补丁 / 本地轨迹 / 指标]
    E[固定任务与评测调度] --> CLI
    O --> E
```

技术栈：Python 3.11+、Deep Agents（深度智能体框架）0.7.41、LangGraph（图运行时）1.2.24、LangChain（模型应用框架）1.5.2、Pydantic（数据验证）、pytest（测试框架）、Docker（容器引擎）、JSONL（逐行结构化轨迹）及SQLite（本地数据库）。无需前端或微服务。

框架提供模型工具循环、消息状态、技能/子智能体中间件与检查点语义；本项目实现计划合法性、确定性验证、失败分类、独立反思、自适应规则、经验选择、统一预算，以及受限运行与评测适配。它们是可读、可切换的代码模块，不能把提示词描述或框架功能当作自主算法。

## 快速配置与无密钥预检

macOS（操作系统）推荐源码检出后可编辑安装。实际本地测试环境为Python 3.14.6；GitHub Actions（持续集成）已通过Python 3.11.18/3.14.10离线检查。顶层技能和任务是源码资源，当前不承诺普通二进制安装包包含全部数据。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m harness.cli --dry-run --bug '修复范围求和的边界错误' --strategy plan_execute
python -m evaluation.benchmark --config configs/local_comparison_dev.json --output runs/preflight --dry-run --probe-environment
```

预检不请求模型、不构建或拉取镜像。单任务演示打印调用/词元上限和授权指纹，费用缺少价格或输入假设时保留缺失。正式评测入口还要求模型快照、镜像摘要、累计词元目标、费用假设和对应指纹的明确授权。

准备真实容器后执行无模型集成测试：

```bash
docker info
docker build -f sandbox/Dockerfile -t coding-agent-sandbox:phase1 .
RUN_DOCKER_TESTS=1 python -m pytest -m docker -q
```

当前本机缺少Docker命令与桌面应用，无法本地构建或验收；GitHub Actions已完成镜像构建与固定任务容器集成，见下方专项记录。禁止回退到宿主执行目标代码。没有配置有效模型和费用授权时也不会进行真实模型演示。`.env.example`（环境变量示例）不会自动加载，密钥只能通过环境提供。

## 原算法基线与可选演示

原入口继续兼容，输出目录必须为新目录：

```bash
coding-agent --strategy react --task-dir evaluation/dev_tasks/pricing_tax --output runs/react
coding-agent --strategy plan_execute --task-dir evaluation/dev_tasks/pricing_tax --output runs/planning
coding-agent --strategy plan_reflection --task-dir evaluation/dev_tasks/pricing_tax --output runs/reflection
coding-agent --strategy adaptive_replanning --memory --memory-strategy relevance --output runs/adaptive
```

真实调用必须先配置已获费用授权的模型与密钥。原配置是 `configs/default.toml`；原入口支持 `CODING_AGENT_MODEL`（模型环境覆盖），可选演示读取明确配置文件。以下演示命令只有用户明确提供当前指纹授权后才执行：

```bash
coding-demo --task-dir evaluation/dev_tasks/pricing_tax --strategy adaptive_replanning --skills --multi-agent --dry-run
# 核对预算及当前指纹后，由使用者明确授权；不能把占位符直接当授权
coding-demo --task-dir evaluation/dev_tasks/pricing_tax --strategy adaptive_replanning --skills --multi-agent --execute --authorize-model-use <本次预检指纹> --output runs/demo
# 同一任务/模型/功能/代码/镜像的检查点恢复，再次提供相同配置和明确授权
coding-demo --task-dir evaluation/dev_tasks/pricing_tax --strategy adaptive_replanning --skills --multi-agent --execute --authorize-model-use <本次预检指纹> --output runs/demo --resume
```

`coding-demo`（演示命令）可覆盖公开Bug描述，选择四种策略，显示计划、可见工具反馈、候选差异、测试结果和预算。默认使用本地JSONL，不启用外部跟踪；显式 `--langsmith` 才允许向LangSmith（跟踪服务）发送代码与轨迹，新增该选项会改变恢复身份。界面不展示或声称获得模型隐藏思维链。

## 策略与算法流程

```mermaid
flowchart LR
    P[结构化规划与DAG检查] --> X[授权步骤执行]
    X --> V[静态与可见测试验证]
    V -->|通过且有后续| X
    V -->|全部完成| F[独立最终裁判]
    V -->|失败且策略允许| C[基于证据分类]
    C --> R[有界独立反思 / 局部修复 / 重试 / 重规划 / 终止]
    R --> X
```

- `react`：官方推理与行动循环；没有独立规划模块。
- `plan_execute`：结构化子任务、DAG（有向无环图）验证、依赖执行；步骤失败停止。
- `plan_reflection`：可见验证失败后触发独立反思调用，次数有限。
- `adaptive_replanning`：按错误、重复签名、进展、依赖和剩余预算作可解释决策；规则阈值属于待实验验证的启发式。
- 经验选择对三种规划策略独立开关，最近/相关性两种策略；默认任务隔离，官方会话摘要保留。`react --memory` 因未接入经验写回而明确拒绝，避免空开关。

默认预算12次模型、24次工具/控制器操作、每次输出上限2048词元、300秒；规划、反思、子智能体和额外模型调用共享预算。实际用量缺失不补零，词元在响应后核对可能单次超额，不能当费用硬上限。

## 第五阶段运行控制

| 模块 | 行为与边界 |
| --- | --- |
| `sandbox/manager.py` | 独立任务/终局租约、1–8进程内并发槽、生命周期与显式状态/OOM（内存耗尽）监控；清理未确认继续占槽 |
| `sandbox/backend.py` | 实现官方受限沙箱协议；固定测试/语法命令；拒绝自由命令、上传、删除和全量覆写，不宣称透明支持任意后端操作 |
| `harness/skills.py` | 官方技能发现及渐进加载；四技能、依赖检查、有效步骤权限筛选、全量/按需片段估算 |
| `harness/subagents.py` | 官方隔离委派；定位/修复/审查/测试角色，只有修复角色可用授权修改工具，委派串行 |
| `harness/checkpoint.py` | 官方内存检查点语义加本地SQLite持久适配，保存全部通道与待提交写；不是官方SqliteSaver，也不接受不可信检查点导入 |
| `harness/tools.py` | 参数/权限、请求绑定审批、读取有限重试、修改前后摘要、重复去重及不确定状态停止 |
| `harness/session.py` | 图、源码快照、操作日志、预算共同恢复；旧所有者容器有界回收后重建，最终隐藏裁判不回流 |
| `harness/observability.py` | 运行/步骤/工具关联与耗时；本地默认，外部服务显式选择 |

新增功能不会自动在原CLI或冻结的评测矩阵中启用。关闭规划的消融使用明确联合替代，不能单独归因规划。恢复只支持当前同步本地运行，不能宣称任意进程外副作用恰好一次；子智能体内部会话不单独恢复。累计活动时间排除控制器停机时间，容器命令有明确超时；通用工具处理函数不能靠线程取消实现硬抢占。

## 实验、消融与真实证据

40项本地任务按家族划分为开发/独立测试各20项，覆盖8类错误；任务的已知补丁契约已由远程容器测试验证，不代表真实模型自动修复。A–E（五种策略组合）每任务重复3次，开发和测试矩阵各300样本；开发消融360样本。失败、超时、预算耗尽和环境故障均保留在全任务分母，同时报告预定义有效环境样本及缺失覆盖。

**没有真实模型对照或消融结果，因此不能声称任何模块提高成功率或节省成本。** 第四阶段389项工程测试通过是历史测试记录，不是修复率。SWE-bench（软件修复基准）只冻结真实5例调试与20例正式子集元信息；无官方成绩，不冒充完整基准。官方默认容器权限与本项目约束冲突，安全适配仍需真实环境验证，见[环境说明](docs/swebench_setup.md)。

[第五阶段验收](docs/phase5_acceptance.md)保存当前真实命令、通过/跳过/失败和阻塞。[第四阶段实验报告](docs/experiments/experiment_report.md)及历史验收文件保持原样，新增工程效果须重新评测，不能补进历史数字。

失败案例包括：无Docker时拒绝宿主回退；模型中断时在途词元标未知；源码与日志不一致时拒绝盲重试；清理失败保留主错误且不提交成功完成标记；只读步骤试图委派写入被拒绝。工程故障注入中的模拟通过不等于真实容器或模型效果。

## 安全、许可与局限

容器无网络、无宿主挂载或Docker Socket（容器引擎套接字）、非管理员、只读根文件系统、移除能力，并限制CPU（处理器）、内存、进程数、输入输出和执行时间。源码白名单与只读测试分离；最终裁判在新环境只注入候选源码和隐藏测试，Agent不能提前读取。技能正文与目标仓库文本不授予权限。

普通Docker仍共享宿主内核，不是绝对安全的强对抗执行环境。候选Python与裁判同进程，仍有解释器/测试作弊风险。官方镜像可能残留隐藏材料，需独立审计；当前官方子集、ARM（处理器架构）兼容性、真实资源耗尽及真实模型恢复均未完成验收。

项目使用MIT（开放源码许可证），依赖包含不同许可证，不能整体称为全部MIT；SWE数据与目标仓库再分发条件仍需核查。[许可清单](docs/licenses.md)记录本地依赖元数据及未核实项。运行文件默认在忽略的 `runs/`，检查点与轨迹不得随意发布。`python scripts/audit_repository.py` 仅作本地模式检查，不能代替人工敏感数据审阅。

## 测试、学习与职业材料

```bash
python -m pytest -q -ra
ruff check .
ruff format --check .
mypy agents algorithms configs memory sandbox evaluation harness training
python -m pip check
```

源码导读为 [01总览](docs/learning/01_project_overview.md) 至 [15面试准备](docs/learning/15_interview_preparation.md)，涵盖框架、循环、规划、反思、重规划、记忆、沙箱、技能、多智能体、恢复、工具、评测与消融；每课结合真实源码和至少15道问答。[120道面试题](docs/career/interview_questions.md)、[简历亮点](docs/career/resume.md)、[1/3/5分钟介绍](docs/career/project_intro.md)明确区分自研、框架复用及辅助开发。

下一步是最终仓库审查，以及补齐真实环境与明确费用方案后的实验验收；不自动租用设备或执行付费模型调用。

## 可选后训练研究

独立 `training/`（训练模块）提供授权可见轨迹转换、分区/去重/质量检查、真实可见测试奖励、动作SFT（监督微调）、LoRA（低秩适配）、单工具决策GRPO（组相对策略优化）和独立测试协议，不改变原策略/任务/历史实验。固定Qwen3-0.6B（开源小模型）修订，按本地安全权重加载；模型/观察不计动作损失，拒绝隐藏思维链和最终裁判输入。

当前Mac（苹果电脑）为Apple M5、16GiB统一内存、10个处理器核心和8个图形核心；训练依赖/权重未安装，MPS（苹果图形后端）可用性缺失，不能宣称已训练。两份真实历史日志只有环境错误，去重后1条空轨迹、0个动作，不具备训练数据条件。单动作强化学习代码不是完整多轮智能体强化学习；SFT与GRPO为相同基础模型的独立分支，没有已经训练的SFT/GRPO模型或改进数字。

```bash
python -m training.cli hardware
python -m training.cli sft
python -m training.cli grpo --config training/configs/grpo_smoke.json --task-ids pricing_tax
```

默认预检，无下载和付费请求。[训练指南](training/README.md)、[第六阶段学习](docs/learning/phase6_agentic_rl.md)及[验收证据](docs/phase6_acceptance.md)说明实际API（接口）依据、Linux（操作系统）单设备准备、资源估算与局限。第六阶段提交时离线测试553项通过、46项跳过；这不是模型效果指标。

## 最终代码与架构审查

2026-12-10完成代码审查修复：保护默认工具并发修改、禁止复制任务绕过分区、过滤已知推理字段并默认关闭入口外部跟踪、保留工具/预算主异常、限制Git（版本管理）对象包流式输出并回收初始化失败的检查点连接。最终测试600项通过、46项跳过；显式容器验收45项因缺Docker失败，真实模型修复、SFT/GRPO（监督微调/组相对策略优化）与官方成绩仍未验证。完整分级、源码清单、实际命令和推荐简历措辞见 [最终审查](docs/final_review.md)。

## 容器测试缓存修复（2026-12-10）

针对`04ff730`远程容器验收102通过、2失败，已确定性复现同秒等长修改误读旧`.pyc`（字节码缓存）。固定测试入口现使用每次全新缓存目录并禁写，保留测试预期与安全限制。本地607通过、48跳过；本机仍无Docker（容器引擎）。[GitHub Actions运行](https://github.com/1999-zzc/agentic-coding-agent/actions/runs/48524954476)已通过双版本离线检查、镜像构建及容器集成106项（0失败），证据与边界见[专项验收](docs/bytecode_cache_acceptance.md)。
