# Phase 1（第一阶段）当前文件清单

2026-11-24 更新，共 51 个项目与验收证据文件；不含依赖环境、缓存和本地运行目录。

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
docs/evidence/2026-11-24/agent_environment_failure.txt
docs/evidence/2026-11-24/agent_environment_trajectory.jsonl
docs/evidence/2026-11-24/automated_results.json
docs/evidence/2026-11-24/automated_tests.txt
docs/evidence/2026-11-24/dependencies.txt
docs/evidence/2026-11-24/docker_build.txt
docs/evidence/2026-11-24/docker_info.txt
docs/evidence/2026-11-24/docker_integration.txt
docs/evidence/2026-11-24/environment.json
docs/evidence/2026-11-24/format.txt
docs/evidence/2026-11-24/lint.txt
docs/evidence/2026-11-24/real_environment_results.json
docs/evidence/2026-11-24/types.txt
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
tests/test_subprocess.py
```

本地另有 `.venv/` 依赖环境和 `runs/` 运行目录，均已加入忽略规则。初始 37 个项目文件的清单见初始版本历史；本次新增管道回归测试及真实验收证据。
