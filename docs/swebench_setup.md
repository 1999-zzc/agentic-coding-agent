# SWE-bench（真实软件修复基准）接入与验收边界

本阶段完成数据和预测格式适配、真实固定子集元数据、受限源码工作区，以及复用官方脚本和日志裁判的安全终局流程。**当前没有真实 SWE-bench 任务成绩；5 个调试实例和 20 个正式实例均未运行。** 本机缺少 Docker（容器运行平台）、官方 `swebench` 和 `datasets`（数据集工具包）依赖，也未完成官方实例镜像的隐藏材料审计。模型端到端入口因此保守拒绝启动。工程替身测试通过不等于真实基准验收通过。

## 已核查的真实接口

2026-12-09 检查官方源代码并固定版本：

- 官方版本 5.0.2，提交 `490635b2e9e775dca1e1d6b40ce9dbcff91e780f`。入口是 `swebench.cli.cli.main()`；当前命令形式为 `swebench eval verified -p predictions.jsonl --run-id ... -j ...`，旧模块入口仍兼容。[官方固定版本说明](https://github.com/SWE-bench/SWE-bench/blob/490635b2e9e775dca1e1d6b40ce9dbcff91e780f/README.md)
- 数据集 `SWE-bench/SWE-bench_Verified`，版本 `78f471bf655a3137b2e8a75af1501690ec009ec3`；正式读取通过 `datasets.load_dataset(..., split="test", revision=...)` 固定版本。[数据集元数据](https://huggingface.co/api/datasets/SWE-bench/SWE-bench_Verified)
- 官方预测行必须包含 `instance_id`、`model_name_or_path`、`model_patch`。`make_test_spec(instance)` 使用原始执行脚本、解析器及 `FAIL_TO_PASS`、`PASS_TO_PASS` 标签。[官方数据适配源码](https://github.com/SWE-bench/SWE-bench/blob/490635b2e9e775dca1e1d6b40ce9dbcff91e780f/swebench/harness/utils.py)
- `get_eval_report(test_spec, prediction, test_log_path, include_tests_status=True)` 判定目标失败测试是否修复以及原通过测试是否保持；容器退出码不能替代 `resolved`（解决标志）。[官方裁判源码](https://github.com/SWE-bench/SWE-bench/blob/490635b2e9e775dca1e1d6b40ce9dbcff91e780f/swebench/harness/grading.py)

官方提交、数据集版本、镜像引用、实际镜像摘要、仓库提交及候选补丁都会进入运行材料。官方源码除提交一致外还要求工作树干净，避免固定提交下执行被修改的模块。

## 隔离边界与官方流程的差异

官方固定版本 `create_container()` 添加 `SYS_ADMIN`（系统管理能力），没有沿用本项目的资源与权限限制，因此 `run_official(execute=True)` 默认拒绝。适配器仍可导出准确官方命令用于审查，不会执行云服务、推送、提交榜单或参考正确补丁模式。[官方容器创建源码](https://github.com/SWE-bench/SWE-bench/blob/490635b2e9e775dca1e1d6b40ce9dbcff91e780f/swebench/harness/run_evaluation.py)

`safe_official_grade()` 是本项目的安全流程适配：

1. 新建独立容器，使用 UID（用户标识）1000、移除全部能力、禁止提权、无网络、只读根文件系统、CPU（处理器）、内存、进程数和命令超时限制，无宿主目录或容器服务接口挂载。
2. 从本地仓库通过可信 Git（版本控制工具）只读取指定初始提交及祖先对象，复制到容器后恢复真实提交。目标安装、导入、测试和脚本执行全部在容器内完成；不复制宿主 `.git` 配置、钩子或未来修复提交。
3. 检查候选文本补丁只修改预先授权源码，使用 `git apply --check` 和 `git apply` 应用到干净环境。当前不支持链接、子模块、二进制补丁、增加文件或任意命令。文件工具继承现有单文件约 16KB、客户端输出 32KB 上限，单次命令最长 60 秒；超过限制明确失败。这些限制使本期适配器不能覆盖任意真实仓库，需通过实际调试确认所选实例可运行。由本项目导出的精确基准文本差异不需要官方模糊应用回退。
4. 仅向终局容器注入官方 `make_test_spec()` 产生的原执行脚本；词法解析、测试退出码标记和最终通过规则由固定官方源码提供。控制器调用官方 `get_eval_report()`，保存原日志与报告；不将隐藏反馈送回模型继续修复。
5. 原脚本在非特权、无网络、不可写系统环境中失败时如实报告环境错误，不改脚本绕过限制，也不把失败改为通过。额外二进制测试材料暂不支持，会明确拒绝。

该接口在工程替身测试中验证调用顺序与报告来源，但尚无真实镜像验收。它应称为“准确适配官方文本评测流程”，不能宣称原官方容器执行器已经验证。

`/testbed`（项目工作目录）和临时目录使用新的有界临时文件系统。模型工具只暴露授权源码以及原仓库可见测试的固定命令，不能直接读取控制器中的 `patch`、`test_patch`、`eval_script`、失败测试标签等。但目标测试代码仍可读取容器中的可读文件：**工具白名单不能证明上游镜像内没有残留隐藏材料。** 当前没有真实镜像审计记录，`run_repair()` 即使费用授权也会先阻塞。应逐镜像检查构建来源、文件、环境变量、标签及初始化材料，通过 `image_audit_path` 提供人工审计声明；程序核对实际镜像摘要、实例、官方版本、配方提交、来源、审计人和带时区时间。该声明记录人工责任，不是自动扫描或无泄漏证明。不得通过伪造声明声称安全验收完成。

最终测试与候选 Python（编程语言）代码仍在同一进程环境中，恶意代码可能伪造输出或修改运行时；官方解析器有部分检查但不能构成密码学可信裁判。最终报告必须保留这个限制。

## 固定实例与数据版本

`configs/swebench_debug.json` 冻结 5 个调试 ID（实例标识），`configs/swebench_formal.json` 冻结其余 20 个 ID。实例来源是公开数据行接口返回的前 25 条元数据，按 ID 排序后划分；选择过程不读取正确补丁、隐藏测试、失败测试标签或任务结果。`configs/swebench_public_snapshot.json` 保存公开字段和文件摘要。

公开行接口不支持指定版本；数据集版本由元数据接口另行确认。因此冻结文件只代表真实 ID 和公开仓库元数据，**尚不能替代固定版本完整执行数据**。正式运行须通过固定版本下载，逐条比对 ID、仓库提交、镜像，并保留本地数据文件摘要。若不匹配必须停止。25 例偏重 Astropy（天文科学库），不是代表性抽样；调试与正式 ID 分离也不证明上游任务族完全独立。不得把该子集称为完整基准成绩。

数据分层如下：控制器保留原始数据行；`SWEInstance.public()` 只输出问题描述、仓库、初始提交、镜像、版本和实例标识；`SWEAgentTask`（智能体公开任务结构）不包含最终裁判字段。原始控制器数据不得作为模型上下文、记忆或轨迹事件的字段。

## Linux x86_64（64 位英特尔/AMD 架构）准备路径

以下是后续环境配置步骤，不代表本次已经安装或运行。推荐独立 Linux（操作系统）机器，保持本项目容器权限限制。官方建议约 120GB 可用存储、16GB 内存、8 个处理器核心；每个任务仍受项目配置上限约束，过小资源会产生明确环境失败。[官方资源说明](https://github.com/SWE-bench/SWE-bench/blob/490635b2e9e775dca1e1d6b40ce9dbcff91e780f/README.md)

```bash
python -m venv .venv-swe
source .venv-swe/bin/activate
git clone https://github.com/SWE-bench/SWE-bench.git /path/to/SWE-bench
git -C /path/to/SWE-bench checkout 490635b2e9e775dca1e1d6b40ce9dbcff91e780f
python -m pip install -e /path/to/SWE-bench
python -m evaluation.swebench_adapter --preflight --official-checkout /path/to/SWE-bench
```

可信框架依赖可以在开发环境安装；目标仓库依赖安装或项目命令不能在宿主运行。通过固定版本官方镜像构建工具预先准备实例镜像，先查看 `swebench images build --help` 和固定版本任务仓库参数；不要使用正确补丁调试模式。适配器只接受已有镜像，并解析不可变镜像摘要，不静默拉取不同镜像。

获取固定版本真实数据并只保存于控制器目录：

```python
import json
from pathlib import Path
from evaluation.swebench_adapter import load_hf_instances

instances = load_hf_instances()  # 函数默认使用上述固定版本
Path("/controller/verified.jsonl").write_text(
    "\n".join(json.dumps(item.official_data) for item in instances) + "\n"
)
```

真实目标仓库应由可信 Git 下载，只读核查指定提交；工作区本身不使用宿主项目执行。先以 5 例预检镜像、路径、可见测试、资源与审计，完成后固定 20 例配置。正式模型调用仍需输出总任务数、重复次数、模型与工具调用上限、词元口径及费用估计，并等待本次明确费用授权。无授权只能进行无模型预检和已有候选补丁的裁判工程调试。

`run_repair(instance, settings, repository=..., source_paths=..., visible_command=..., dataset_path=..., official_checkout=..., output=..., paid_authorized=True)` 提供策略桥接点，复用现有四种策略与全局预算；当前因镜像审计缺失保守阻塞。可选 `expected_image_digest`（预期镜像摘要）在模型调用前核对已授权镜像，可选 `image_audit_path`（镜像审计声明路径）接收下述人工声明。`source_paths`（授权源码路径）必须在实验前固定，不能依据隐藏裁判选择；可见命令仅允许预先固定的 `python -m pytest -q ...`。

macOS ARM（苹果处理器架构）的支持在官方文档中仍为实验状态。本次机器未找到 Docker，未实际观察镜像构建或运行的架构错误，不能断言“ARM 镜像已失败”。后续若原生镜像不兼容，保存构建日志、实际架构和镜像摘要，改到 Linux x86_64 环境进行同一固定子集调试，不降低隔离限制。[官方 ARM 说明](https://github.com/SWE-bench/SWE-bench/blob/490635b2e9e775dca1e1d6b40ce9dbcff91e780f/README.md)

## 验收状态

| 项目 | 当前证据 |
| --- | --- |
| 官方接口与版本核查 | 已读取上述官方固定提交源码与真实数据集元数据 |
| 真实固定子集 | 已保存 5 + 20 个真实公开 ID 和版本核对限制 |
| 格式、安全与调用边界测试 | 已运行工程自动化测试；不等价于真实任务通过 |
| 官方镜像构建与 5 例环境调试 | 未运行：无 Docker，缺官方依赖，镜像隐藏材料未审计 |
| 真实模型与官方裁判联合验收 | 未运行：环境未满足，未申请或消耗付费调用 |
| 20 例正式对照实验 | 未运行：前述阻塞未解除，无成功率或词元成绩 |

原官方执行器若在超时后仍可能留下容器，适配器保存运行标识、容器命名模式、清理错误和 `resource_cleanup_verified=false`（资源清理未确认），不会将客户端被终止称为全部容器已回收。安全适配器只管理自己随机命名的容器，退出时由现有有界清理函数删除，清理异常保留原始错误。


人工声明文件格式示意（占位符必须由真实审计结果替换，示例不能作为验收记录）：

```json
{
  "schema_version": 1,
  "images": [{
    "image_digest": "sha256:<真实64位摘要>",
    "official_commit": "490635b2e9e775dca1e1d6b40ce9dbcff91e780f",
    "recipe_commit": "<官方构建配方真实40位提交>",
    "instance_ids": ["<实际覆盖的实例>"],
    "hidden_materials_absent": true,
    "provenance": "<构建来源、文件/环境变量/标签审查材料及记录位置>",
    "auditor": "<实际审计人>",
    "checked_at": "<含时区的实际审计时间>"
  }]
}
```
