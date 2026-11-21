# Phase 1（第一阶段）架构与设计依据

## 官方接口核查

2026-11-21 检查官方仓库，并安装检查 PyPI（Python 包索引）发布版 `deepagents==0.7.41` 的签名与实际图运行。项目以该发布版本为准，不随官方主分支漂移。

- [官方仓库](https://github.com/langchain-ai/deepagents)
- [官方图组装源码](https://github.com/langchain-ai/deepagents/blob/65d33b2c114d0edd34ed48235e8be6654e691739/libs/deepagents/deepagents/graph.py)
- [官方后端协议](https://github.com/langchain-ai/deepagents/blob/65d33b2c114d0edd34ed48235e8be6654e691739/libs/deepagents/deepagents/backends/protocol.py)
- [官方文件中间件](https://github.com/langchain-ai/deepagents/blob/65d33b2c114d0edd34ed48235e8be6654e691739/libs/deepagents/deepagents/middleware/filesystem.py)
- [发布包](https://pypi.org/project/deepagents/0.7.41/)

检查的官方主分支提交为 `65d33b2c114d0edd34ed48235e8be6654e691739`，发布包安装依赖快照另存 `requirements-lock.txt`。主分支与发布包不保证逐字相同，接口正确性以发布包集成测试为证据。

官方源码主要位于 `libs/deepagents/deepagents/`；`graph.py` 通过 LangChain（语言模型应用框架）的 `create_agent` 组装 LangGraph（图运行时），中间件位于 `middleware/`，文件与执行后端位于 `backends/`，模型与运行配置能力还有 `profiles/`。默认包含文件、子代理、摘要和工具调用修补等能力；规划待办能力可能由模型配置附加，不能假定所有版本、模型的默认工具完全相同。

## 扩展点与复用范围

| 位置 | 官方已有能力 | 项目使用方式 |
| --- | --- | --- |
| `create_deep_agent` | 模型、工具和中间件图组装 | 直接调用，不重写循环 |
| `AgentMiddleware` | 拦截模型和工具调用 | 实现允许列表与预算 |
| `FilesystemMiddleware` | 文件工具及上下文卸载 | 通过官方同名替换接口收窄工具集合 |
| `StateBackend` | 图状态内的虚拟文件 | 保留默认状态后端，不连接宿主目录 |
| 后端协议及 `BaseSandbox` | 可接入通用命令执行与文件工具 | 本阶段不开放自由命令；后续一般仓库适配可评估复用 |
| 回调接口 | 模型与工具生命周期事件 | 落地为 JSONL（逐行 JSON） |
| 检查点与存储 | 断点和持久状态扩展点 | 未启用，不把轨迹日志称为断点续跑 |

`FilesystemMiddleware(tools=[])` 在锁定版本会报错，要求保留 `read_file`。当前保留该工具满足官方约束，再通过自研边界从模型输入中删除，并在工具执行前拒绝。默认子代理仍可能在官方图组装时创建，但基线不可见、不可执行 `task`，没有实际委派调用。集成测试验证伪造工具调用也会被拒绝。并非仅靠提示词约束。

为何写小型受限文件工具：官方 `BaseSandbox` 面向通用执行器，文件方法也会生成容器命令。本阶段有意只支持已知示例，使用固定脚本及 JSON 参数缩小暴露面；这不是另造完整后端框架。之后支持任意仓库前，应评估实现官方后端协议，而非扩展成第二套文件系统。

## 本地模块与关键调用链

- `configs/settings.py`：Pydantic（数据验证）模型，拒绝未知字段与未实现策略，限制预算和资源范围；TOML（配置格式）不含密钥。
- `agents/cli.py`：读取可信示例文本，创建全新运行目录，记录依赖与初始源码摘要；先复现再启动模型，最后由控制器运行固定验收，不能仅采信模型的成功描述。
- `agents/react.py`：将模型、受限工具与边界交给官方图构造器；每次运行创建新图，避免计数器跨任务复用。当前仅同步接口。
- `algorithms/react.py`：模型调用前过滤工具并计数；工具调用前二次授权并计数。计数受锁保护，可限制一轮多个并行工具的调用总数。工具包装器异常可能被框架变成错误观察，因此同时设置耗尽标志，下一次模型调用前强制终止，不允许继续消耗模型预算。
- `agents/tools.py`：五项具备类型与工具说明的操作，输入经工具模式与容器脚本检查；预期安全错误反馈给模型。
- `sandbox/docker.py`：组装参数数组调用可信 Docker 客户端，不使用宿主 Shell（命令解释器）；每个任务独立容器，固定参数，限制命令输出与时长，退出清理。容器上限 1800 秒是崩溃后寿命兜底，正常运行由上下文管理器清理。
- `sandbox/helper.py`：脚本源码传入容器解释器，JSON（结构化数据）从标准输入提供；限制相对 Python 路径、符号链接、文件大小、唯一文本替换与搜索返回数量。受测项目代码不会在宿主机导入。
- `memory/trajectory.py`：线程安全顺序号、UTC（协调世界时）时间、运行与调用关联标识，每行刷新，独占创建且权限 0600；使用框架回调保留可获取的词元统计。
- `evaluation/tasks/off_by_one/`：可重复的上界遗漏缺陷；容器的固定测试覆盖零、边界、一般输入及负数异常。源任务和裁判隔离存放。

完整路径：

`main → Settings.load → run → Trajectory → DockerSandbox.__enter__ → seed → initial run_tests → init_chat_model → build_agent → graph.invoke → ReActBoundary.wrap_model_call → 模型 → ReActBoundary.wrap_tool_call → 工具 → docker exec → 固定脚本或 pytest → 工具观察 → 模型 → final run_tests → 保存源码 → 容器清理`。

记录器同时对包含框架摘要在内的实际聊天模型请求计数；达到总请求上限时在调用模型前抛出异常，禁止因框架内部模型调用绕过预算。供应商重试在模型初始化时关闭。

每个模型与工具的开始、结束和抛出异常进入回调；运行器记录额外验收及顶层异常。日志是可见执行过程，不是隐藏思维链。

## 公平比较尚需补足的约束

当前配置显式记录模型、输出上限、调用次数及容器资源；初始与最终控制器验收不计入模型工具预算，模型调用测试工具则计入。后续所有策略应统一这一口径。尚未限制累计输入词元、供应商隐藏推理词元、总费用或精确全程墙钟时间。温度 0 也不保证供应商完全确定性；未来须保存响应模型版本及重复实验分布。
