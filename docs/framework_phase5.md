# Phase 5（第五阶段）实际框架接口核查

2026-12-09 在本地已安装 Deep Agents（深度智能体框架）0.7.41、LangChain（语言模型框架）1.5.2、LangGraph（图运行时）1.2.24 源码上通过 `inspect.signature`（函数签名检查）和源码阅读核查。没有升级依赖，也没有根据未来版本猜测接口。

## 技能接口与复用边界

实际来源为 `deepagents/middleware/skills.py`：

```python
SkillsMiddleware(backend=..., sources=["/skills/"], system_prompt=...)
```

官方 `before_agent()` 使用后端的 `ls()`（列目录）及 `download_files()`（读取文件）发现技能，解析前置元数据并只在模型请求中注入名字、描述、路径。`skills_metadata`（技能元数据）是框架私有状态，不应假定它会出现在最终输出。官方 `before_model()` 对 `pinned_skills`（固定加载的技能名）读取正文并添加到会话，再清空待加载集合。

本项目 `harness/skills.py` 的 `SkillBackend` 继承 `BackendProtocol`（后端协议），只提供内存中的授权技能，不连接宿主文件系统。`SkillCatalog` 负责控制器元数据、依赖DAG（有向无环图）、来源链接及大小检查、关键词选择与工具授权子集检查。`SKILL.md`（技能正文）中的权限声明不参与授权；前置元数据只以可信目录中的名字和描述重建，正文仍视为参考数据。新增 `read_skill(name)`（读取技能）只允许已选名字，不能传任意文件路径或取得额外工具。

全量模式设置官方 `pinned_skills`，由官方中间件加载；按需模式由官方发现元数据，再经受限读取工具加载当前技能及依赖。没有重新实现框架的模型/工具循环、官方摘要或动态工具授权。技能都不带可执行脚本，测试生成技能仅能输出建议，不能篡改固定可见测试或隐藏裁判。

记录的上下文口径为**唯一已加载技能片段**的UTF8（文本编码）字节数除4向上取整，排除系统包装、工具历史和其他消息；不是完整模型上下文，也不是供应商实际词元。重复读取返回短提示，不重复返回正文，但短提示和工具历史仍有实际成本。真实模型用量继续由全局回调记录，缺失不填估算值。

可复现的无模型片段比较：在全工具授权及查询 `review`（审查）下，全量四技能片段估算761；按需初始仅元数据37，加载 `code-review`（代码审查）及定位依赖后371。相同文件、同一估算函数得到这些数字，**不能据此声称真实请求词元减少或修复效果提升**。任一正文变化都应重算，正式算法历史结果不更新。

核查时官方技能模块文件SHA256（文件摘要）：`89730063630e0764c7408dc39baaf6ce2d15fbd59e0ab3ff3d1cda355a768cac`。

## 子智能体接口与复用边界

实际来源为 `deepagents/middleware/subagents.py`：

```python
SubAgentMiddleware(
    backend=..., subagents=[{"name": ..., "description": ..., "mode": "isolated", "runnable": ...}]
)
```

`CompiledSubAgent`（预编译子智能体）接受可运行图；`mode="isolated"`（隔离模式）由官方建立独立输入上下文。官方 `task`（委派工具）自动继承父回调，若显式再复制回调会重复计数。它优先将子图返回的 `structured_response`（结构化响应）转成工具结果，否则取最后一条助手消息。

实际 `deepagents/graph.py` 的 `create_deep_agent()` 会自动增加 `general-purpose`（通用子智能体）。因此只传四个自定义子智能体不足以移除通用角色；本项目用同名 `SubAgentMiddleware` 替换默认分派中间件，只有定位、修复、审查、测试四角色。子图使用官方 `langchain.agents.create_agent()`，显式 `checkpointer=False`（关闭子图持久化）；不安装文件系统、任意执行或递归委派工具。

`harness/subagents.py` 自主实现权限交集、结构化输入输出、全局预算一致性检查、单轮只允许一个工具和工作区串行锁。只有修复角色可取得 `replace_source`（修改源码），且必须已经获得主图授权；测试角色只能调用固定可见测试。委派期间主图其他工具不能并行操作工作区。父模型、委派工具、子模型和子工具均计原全局预算，不新建预算。缺少相同预算的 `BudgetCallback`（预算回调）时拒绝模型调用。

输入 `description`（委派描述）必须为JSON（结构化文本），包含 `objective`（目标）、`files`（已授权路径）、`success_criteria`（成功说明）；文件范围不得超出控制器任务白名单。子图仅接收该明确输入，不接收父消息全文或控制器裁判。角色工具仍受整个主图源码白名单限制，`files` 是任务声明，不能扩大权限，也不是单次委派的独立文件访问沙箱。

输出 `RoleResult` 包含状态、摘要、证据字符串和受限源码路径。结构校验不证明模型证据真实，成功标志只是角色报告，整任务成功仍由控制器独立最终裁判决定。不提供异步后台子智能体；子图内部消息不单独恢复，外层恢复必须核对工具日志和工作区，不得无条件重复修复调用。

核查时官方子智能体模块文件SHA256：`c745a3935591739f4ea4172d75881031e84cbe6724398e5fa94e9769beb6fa10`。

## 集成接口

`build_skills(query, allowed_tools, record, mode="on_demand", root=None)` 与 `build_subagents(model, tools, allowed_tools, budget, record, source_paths)` 都返回 `CapabilityBundle`（能力配置），包括 `middleware`（中间件）和 `extra_tool_names`（明确新增工具名）。父图仍使用原执行边界，允许列表显式合并新增名字；默认不调用工厂时旧基线栈保持原样。使用技能、子智能体或新的控制框架后，必须另建实验配置并重新评测，不能修改历史算法成绩。

对应验证为 `tests/test_skills_phase5.py` 和 `tests/test_subagents_phase5.py`：官方渐进/全量加载、依赖与授权、路径/符号链接、重复读取、结构化子任务、只读角色拒绝写、共享预算、回调缺失拒绝、并发串行等。脚本模型只能证明框架链路，不能算真实模型或真实容器效果。
