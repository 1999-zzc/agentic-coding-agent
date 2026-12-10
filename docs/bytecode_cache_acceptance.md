# 字节码缓存隔离修复验收（2026-12-10）

基于 `04ff73024891731c89c86ada61d18b66f96b7f07`，修复 GitHub Actions（持续集成）容器测试中同秒等长源码修改读取旧字节码的问题。不更改任务、裁判、正确预期、容器权限或资源限制，不引入等待跨秒的规避手段。

## 故障与根因证据

[原失败运行](https://github.com/1999-zzc/agentic-coding-agent/actions/runs/48482248902/job/148932434954)实际为102通过、2失败；Python（编程语言）3.11/3.14离线检查及镜像构建成功。`clamp_bounds`返回0而应为5，`pricing_tax`返回18.0而应为22，失败发生于替换源码后的可见测试，尚未进入新容器最终裁判。[原日志节选](evidence/2026-12-10-bytecode-cache/initial_ci_failures.txt)只保存失败相关段落，文本日志仅规范化行尾空白，保留真实失败内容。

`helper.perform`确实完成文件替换；普通CPython（Python解释器）时间戳字节码有效性以整数秒修改时间和源文件字节数为依据。两个修改长度相同，落于同一秒时，旧`__pycache__/*.pyc`仍被判断有效。每次新Python进程只能清空内存模块状态，工作容器中的文件缓存仍在。

[修复前确定性复现](evidence/2026-12-10-bytecode-cache/before_fix.txt)：可信测试自写`value = 1`模块，预编译时间戳缓存；调用真实`helper.perform`改成等长`value = 2`后用`os.utime`固定同一秒，确认新源码、相同大小/时间与未改变的旧缓存。默认解释器和仅`-B`都读回1；原可见/最终包装器也仍失败。此6项初始用例为2通过、4失败，证明替换成功和缓存复用可以同时发生。宿主仅执行本测试自写可信夹具，不执行项目任务代码。

`pytest -p no:cacheprovider`只关闭pytest（测试框架）的跨会话缓存插件，不能禁用解释器字节码或断言重写缓存。`-B`及`sys.dont_write_bytecode`只禁写，仍可能读取已有文件；`-I`又忽略`PYTHON*`环境变量，不能只设置环境开关。依据：[Python命令行](https://docs.python.org/3.11/using/cmdline.html#cmdoption-B)、[缓存目录语义](https://docs.python.org/3.11/library/sys.html#sys.pycache_prefix)、[pytest 8.3.5重写源码](https://github.com/pytest-dev/pytest/blob/8.3.5/src/_pytest/assertion/rewrite.py)、[pytest缓存插件](https://docs.pytest.org/en/stable/how-to/cache.html)。

## 实际修复与调用链

`sandbox/docker.py`新增唯一`_run_pytest`可信包装器。每次在容器受限`/tmp`中创建全新临时目录，在导入pytest/目标代码前设置`sys.pycache_prefix`及`sys.dont_write_bytecode=True`；命令保留`-I`并设置`-B`。新目录隔离旧缓存读取，禁写避免生成下一轮缓存，退出时上下文清理。pytest断言重写也遵守新前缀。正常和失败测试都验证临时目录已回收；进程强杀仍由既有超时删除容器兜底。

调用链：固定任务命令校验 → `_run_fixed_tests` → `_run_pytest` → 限时`docker exec` → 新缓存目录 → pytest/目标源码 → 清理 → 退出码/输出。第一阶段旧`run_tests`入口也复用该包装器；可见测试与最终裁判使用一致机制。先导入可信pytest，后添加`/workspace`，保留防直接同名模块劫持的原顺序。

`helper.py`无需递归删缓存或篡改文件时间；源码替换的唯一匹配、路径、大小及符号链接规则保持原样。未更改任务协议固定命令，因此初始任务摘要和裁判文件保持不变。[任务完整性](evidence/2026-12-10-bytecode-cache/task_integrity.json)保存核对结果。SWE-bench（软件修复基准）的自定义命令不在本次固定pytest入口修复范围内，不声称已完成其真实环境验收。

## 回归覆盖与本地实际结果

- `tests/test_bytecode_cache.py`：7项离线回归。包含默认/仅禁写读取旧缓存的对照、真实可见/最终包装器、旧入口、每轮新前缀、正常/失败清理与禁写行为。
- `tests/test_multifile_docker.py`：保留原失败用例不改预期；新增两项真实容器回归，预置旧pyc后固定修改前后秒数与字节长度，检查源码确已改变、缓存头仍与旧源码匹配，再连续验证两次可见测试及新容器最终裁判。没有sleep（休眠）或跳过规避。

[真实本地命令](evidence/2026-12-10-bytecode-cache/local_checks.json)：

| 检查 | 实际结果 |
| --- | --- |
| `python -m pytest -q -ra --tb=short` | 607通过、48跳过，17条上游弃用警告 |
| `ruff check .` / `ruff format --check .` | 通过；162个格式检查文件 |
| `mypy agents algorithms configs memory sandbox evaluation harness training` | 64个源码文件通过 |
| `python -m pip check` | 无依赖冲突 |
| `docker info` / 镜像构建 | 找不到Docker（容器引擎）命令，未启动进程，无本地新镜像 |
| `RUN_DOCKER_TESTS=1 python -m pytest tests/test_multifile_docker.py -q --tb=short` | 13项因缺Docker失败，不冒充通过 |

48项跳过为47项真实容器测试及1项训练引擎测试。当前本地环境不能完成真实容器验收；已按用户授权推送main（主分支），通过GitHub Actions完成下述真实远程验收。保留原失败和本地阻塞记录，不将远程通过写成本机Docker可用。

## 局限

这是固定本地任务测试入口的缓存正确性修复，不是安全隔离强度提升、真实模型修复或算法收益实验。普通容器共享内核、目标与pytest同进程的评测可信度局限继续保留。可能增加从源码导入pytest/依赖的时间，仍受相同命令/任务预算限制；不把耗时差异计入历史算法结果。没有调用模型或购买资源。

## GitHub Actions真实验收结果

修复提交：`cd2506dc35cedc7b1bf5411cd9d7734af249ece2`。[完整运行](https://github.com/1999-zzc/agentic-coding-agent/actions/runs/48524954476)三个作业均成功；[结构化步骤及日志节选](evidence/2026-12-10-bytecode-cache/github_actions.json)绑定提交与运行ID（标识）。

| 作业 | 真实结果 |
| --- | --- |
| Python 3.11.18离线 | 607通过、48跳过，Ruff和Mypy均通过 |
| Python 3.14.10离线 | 607通过、48跳过，Ruff和Mypy均通过 |
| 镜像构建 | 成功，镜像配置摘要见日志证据 |
| 容器集成（Linux x86_64，Python 3.11.18） | **106通过、0失败**，111.75秒 |

[容器作业](https://github.com/1999-zzc/agentic-coding-agent/actions/runs/48524954476/job/149077124630)使用原工作流的6个测试文件，106项包含工程检查和真实容器用例，不能将106全部称为独立真实模型任务。原`clamp_bounds/pricing_tax`及新增两项强制旧缓存回归均未跳过、未修改正确预期。真实固定任务容器链路通过；真实模型修复、正式算法/消融成绩、模型训练、官方SWE-bench和macOS ARM（苹果处理器架构）容器仍未由此次运行验证。

本次只更新当前验收状态；历史阶段日志、原任务/裁判和既有算法结果保持不变。最终验收记录提交仅修改文档与证据，代码和测试与上述通过的修复提交相同。
