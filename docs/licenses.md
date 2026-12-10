# 许可证、数据来源与敏感材料核查

核查日期：2026-12-09。这里记录本地发行包元数据和可核实来源，覆盖范围是当前解释器，不是所有平台、未来依赖或完整Git（版本管理）历史的法律审计。项目代码的 `LICENSE` 为MIT（宽松开源许可证），版权记为2026年项目贡献者；本阶段未改写许可证。

## 核查方法与直接依赖

使用原仓库已安装环境的 `importlib.metadata.distribution()`（发行包元数据）读取许可证表达式、许可证字段和分类。依照 `Requires-Dist`（依赖声明）和当前环境标记展开默认运行时依赖；未启用额外依赖组。直接依赖Deep Agents（深度智能体框架）、LangGraph（图运行时）、LangChain（语言模型应用框架）、LangChain OpenAI（模型适配器）和Pydantic（数据验证）均在当前安装包标为MIT。

以下60项是本次环境闭包，不是可移植锁文件。分类字段可能简写或过时，正式打包时仍应保留发行包中的LICENSE/NOTICE（许可证/声明）并核对实际分发文件。开发工具、容器基础系统包、可选官方SWE-bench（软件修复基准）依赖需分别核查；未将其混为已经完成的运行时扫描。

| 发行包 | 已安装版本 | 本地许可证字段/分类 |
| --- | --- | --- |
| `annotated-types` | `0.8.0` | MIT |
| `anthropic` | `2.12.0` | Apache-2.0 |
| `anyio` | `4.16.0` | MIT |
| `bracex` | `3.2.4` | MIT |
| `certifi` | `2026.11.20` | MPL-2.0 |
| `cffi` | `2.1.1` | MIT-0 |
| `charset-normalizer` | `3.5.2` | MIT |
| `cryptography` | `50.0.2` | Apache-2.0 OR BSD-3-Clause |
| `deepagents` | `0.7.41` | MIT |
| `distro` | `1.9.0` | Apache License, Version 2.0 |
| `docstring_parser` | `0.18.0` | MIT |
| `filetype` | `1.2.0` | MIT |
| `google-auth` | `2.63.0` | Apache 2.0 |
| `google-genai` | `3.6.1` | Apache-2.0 |
| `h11` | `0.16.0` | MIT |
| `httpcore` | `1.0.9` | BSD-3-Clause |
| `httpcore2` | `2.16.2` | BSD-3-Clause |
| `httpx` | `0.28.1` | BSD-3-Clause |
| `httpx2` | `2.16.2` | BSD-3-Clause |
| `idna` | `3.20` | BSD-3-Clause |
| `jiter` | `0.19.0` | MIT |
| `jsonpatch` | `1.48` | BSD-3-Clause |
| `jsonpointer` | `3.12` | BSD-3-Clause |
| `langchain` | `1.5.2` | MIT |
| `langchain-anthropic` | `1.7.12` | MIT |
| `langchain-core` | `1.8.4` | MIT |
| `langchain-google-genai` | `4.5.2` | MIT |
| `langchain-openai` | `1.8.5` | MIT |
| `langchain-protocol` | `0.0.22` | MIT |
| `langgraph` | `1.2.24` | MIT |
| `langgraph-checkpoint` | `4.3.2` | MIT |
| `langgraph-prebuilt` | `1.1.3` | MIT |
| `langgraph-sdk` | `0.4.14` | MIT |
| `langsmith` | `0.16.0` | MIT |
| `openai` | `3.57.0` | Apache-2.0 |
| `opentelemetry-api` | `1.45.2` | Apache-2.0 |
| `orjson` | `3.13.0` | MPL-2.0 AND (Apache-2.0 OR MIT) |
| `ormsgpack` | `1.13.1` | Apache-2.0 OR MIT |
| `packaging` | `26.3` | Apache-2.0 OR BSD-2-Clause |
| `pyasn1` | `0.6.5` | BSD-2-Clause |
| `pyasn1_modules` | `0.4.2` | BSD |
| `pycparser` | `3.12` | BSD-3-Clause |
| `pydantic` | `2.14.4` | MIT |
| `pydantic_core` | `2.50.5` | MIT |
| `PyYAML` | `6.0.4` | MIT |
| `regex` | `2026.11.19` | Apache-2.0 AND CNRI-Python |
| `requests` | `2.34.2` | Apache-2.0 |
| `requests-toolbelt` | `1.0.0` | Apache 2.0 |
| `sniffio` | `1.3.1` | MIT OR Apache-2.0 |
| `tenacity` | `9.1.4` | Apache 2.0 |
| `tiktoken` | `0.14.0` | MIT（本地License文本首行） |
| `truststore` | `0.10.5` | MIT |
| `typing_extensions` | `4.16.0` | PSF-2.0 |
| `typing-inspection` | `0.4.5` | MIT |
| `urllib3` | `2.8.0` | MIT |
| `uuid_utils` | `0.19.0` | BSD-3-Clause |
| `wcmatch` | `12.0.4` | MIT |
| `websockets` | `17.4` | BSD-3-Clause |
| `xxhash` | `4.1.0` | BSD-2-Clause |
| `zstandard` | `0.25.0` | BSD-3-Clause |

## 分发与遗漏边界

当前本地元数据包含MPL-2.0（Mozilla公共许可证）、Apache-2.0（Apache许可证）、BSD（伯克利许可证）及复合表达式等，不能把依赖统一描述为MIT。这里保留上游表达式，不凭元数据自动替用户选择复合许可分支，也不把“扫描到字段”当作逐文件许可结论。依赖升级、复制上游源码、修改再分发、打包容器系统库时，应重新核查对应版本的原声明、版权通知与分发材料。

项目目前通过依赖安装获取框架，没有把这些库全部复制为自有源码。许可证与服务使用条款是不同层面：SDK（开发工具包）的开源许可不授予模型API（应用程序接口）调用费用授权，也不意味着可公开发送或分发任何用户源码。

## 任务与数据

- 本地40项可控任务来源记录于 `evaluation/local_tasks/catalog.json`，其中新增30项为本项目自编，原10项历史任务保留；参考编辑在控制器测试中，不能当作模型预测或加入模型提示。发布时保留项目许可证及贡献说明，不声称这些题来自企业生产事故。
- 官方SWE-bench代码仓库的公开README（项目说明）将代码许可标为MIT，核查入口为[官方仓库说明](https://github.com/SWE-bench/SWE-bench/blob/main/README.md?plain=1)。本次固定提交的许可证页面读取失败，因此固定版本文件的逐字核查仍待在可信官方检出中完成。
- 本项目已冻结[SWE-bench Verified数据目录](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/main)中的真实公开ID（实例标识）与版本元信息。本次固定版本数据卡读取失败，**未确认数据卡是否有独立许可声明**。不能仅凭评测代码MIT就认定所有Issue（问题单）正文、补丁、隐藏测试、仓库代码、镜像及二进制材料都可按项目MIT重新许可。
- 真正下载或分发Astropy（天文库）、Django（Web框架）等目标仓库时，须按具体初始提交核对该仓库许可证与第三方文件；其源码和镜像不在本项目自有许可范围。公开元信息可用不等于已完成完整数据使用审查。
- 当前仓库只保存公开身份快照与适配代码，不打包完整官方标准答案或隐藏测试数据。正式裁判材料保留在控制器私有目录，不向模型暴露，也不在演示中公开。

数据卡、仓库提交、容器配方与镜像摘要应写入真实运行材料。许可未明的完整数据或镜像暂不作为本项目可再分发制品；可先提供准确下载和本地准备说明。

## 敏感文件与轨迹

`.gitignore`（忽略规则）覆盖 `.env`（环境密钥文件）、运行目录、缓存与本地环境；`.env.example`（配置示例）只应有占位符。忽略规则不等于历史无泄漏证明。最终审查应检查暂存差异、追踪文件、生成证据和必要的历史对象，不输出实际密钥进行“验证”。

JSONL（逐行结构化记录）轨迹、检查点、工作区快照和工具日志可能包含用户源码与问题描述。它们默认保留本地，导出或提交前应单独检查；将文件设为0600只限制本机普通文件权限，不能抵御管理员、设备失窃或共享备份。第三方监控默认关闭，模型服务调用也须用户明确授权。

## 发布前待办

1. 在真实Linux（操作系统）环境重新冻结依赖及容器系统包，逐项保留上游声明；当前60项清单不能替代容器软件清单。
2. 从可信固定官方检出读取SWE-bench许可证及固定版本数据卡，核对目标仓库与镜像材料的条款。
3. 重新检查待发布提交中的密钥、个人信息、私有源码、隐藏裁判与许可不明材料；不将占位符扫描结果当作完整法律或安全结论。
4. 记录核查人、日期、版本和实际分发范围。当前项目没有对外推送或榜单提交的自动授权。

## 第六阶段及最终审查补充（2026-12-10）

独立训练候选Qwen/Qwen3-0.6B（开源小模型）的[官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)声明Apache-2.0（宽松许可证），固定修订见`training/model_registry.py`。本次没有下载或再分发模型权重。torch/transformers/peft/accelerate/datasets/trl（训练库）未安装，固定可选版本见`training/requirements.txt`；没有将未安装依赖列为已完成本地许可证审计。下载前须核查对应模型修订、依赖与实际数据的使用/再分发条件。授权清单及SHA256（摘要）收据只提供数据来源声明和完整性核验，不能自动证明法律授权。最终代码/历史模式扫描无密钥匹配，不替代隐私和许可人工审阅。
