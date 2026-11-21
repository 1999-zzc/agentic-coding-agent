# Phase 1（第一阶段）创建文件清单

以下为实际创建的 37 个项目文件；不含隔离环境、缓存和运行输出。

```text
.dockerignore
.env.example
.github/workflows/ci.yml
.gitignore
AGENTS.md
LICENSE
README.md
agents/__init__.py
agents/cli.py
agents/react.py
agents/tools.py
algorithms/__init__.py
algorithms/react.py
configs/__init__.py
configs/default.toml
configs/settings.py
docs/architecture.md
docs/file_manifest.md
docs/next_steps.md
docs/phase1_acceptance.md
evaluation/__init__.py
evaluation/tasks/off_by_one/calculator.py
evaluation/tasks/off_by_one/issue.txt
evaluation/tasks/off_by_one/test_oracle.py
memory/__init__.py
memory/trajectory.py
pyproject.toml
requirements-lock.txt
sandbox/Dockerfile
sandbox/__init__.py
sandbox/docker.py
sandbox/helper.py
tests/test_agent.py
tests/test_config_trace.py
tests/test_docker_integration.py
tests/test_runner.py
tests/test_sandbox.py
```

本地另有 `.venv/` 依赖环境，以及 `runs/environment-check/trajectory.jsonl` 环境失败路径轨迹，均已加入忽略规则。
