"""真实Docker（容器）任务契约验收；已知编辑不是模型预测或正式成绩。"""

import os

import pytest

from configs.settings import Settings
from evaluation.catalog import load_catalog
from evaluation.judge import verify_patch
from evaluation.task_loader import load_task
from sandbox.docker import DockerSandbox

# 仅测试控制器拥有参考编辑，不放入任务清单或模型上下文。
EDITS = {
    "binary_search_first": {
        "search.py": [
            [
                "            answer = middle\n            low = middle + 1",
                "            answer = middle\n            high = middle - 1",
            ]
        ]
    },
    "merge_intervals": {"intervals.py": [["start < result[-1][1]", "start <= result[-1][1]"]]},
    "group_records": {
        "grouping.py": [
            [
                "dict.fromkeys((item['team'] for item in records), [])",
                "{item['team']: [] for item in records}",
            ]
        ]
    },
    "json_optional": {"payload.py": [["json.dumps(text)", "json.loads(text)"]]},
    "env_flag": {
        "flags.py": [["return bool(normalized)", "return normalized in {'true','1','yes'}"]]
    },
    "bounded_retry": {"retrying.py": [["except Exception:", "except TransientError:"]]},
    "inventory_reservation": {
        "validation.py": [["quantity < 0", "quantity <= 0"]],
        "inventory.py": [["result[sku] += quantity", "result[sku] -= quantity"]],
    },
    "config_overlay": {
        "copying.py": [
            [
                "return dict(defaults)",
                "return {key: dict(value) if isinstance(value, "
                "dict) else value for key, value in "
                "defaults.items()}",
            ]
        ],
        "configuration.py": [
            [
                "    for key,value in overrides.items():",
                "    for key,value in overrides.items():\n"
                "        if value is None:\n"
                "            continue",
            ]
        ],
    },
    "ledger_report": {
        "ledger_validation.py": [["amount < 0", "amount <= 0"]],
        "ledger_balance.py": [
            [
                "total += entry['amount']",
                "total += entry['amount'] if entry['kind'] == 'credit' else -entry['amount']",
            ]
        ],
        "ledger_report.py": [
            ["[entry['id'] for entry in entries]", "sorted(entry['id'] for entry in entries)"]
        ],
    },
    "workflow_batch": {
        "batch_validation.py": [
            ["not isinstance(value,int)", "not isinstance(value,int) or isinstance(value,bool)"]
        ],
        "batch_transform.py": [["return value + 2", "return value * 2"]],
        "batch_workflow.py": [
            [
                "def run_batch(values, output=[]):",
                "def run_batch(values, output=None):\n    if output is None:\n        output=[]",
            ]
        ],
    },
    "partition_stable": {"partitioning.py": [["yes.insert(0, value)", "yes.append(value)"]]},
    "bfs_shortest": {"graph_search.py": [["queue.pop()", "queue.pop(0)"]]},
    "linked_cycle": {
        "linked.py": [["slow.value == fast.value if fast is not None else False", "slow is fast"]]
    },
    "running_mean": {"running.py": [["self.total // self.count", "self.total / self.count"]]},
    "nested_lookup": {"lookup.py": [["return current or default", "return current"]]},
    "csv_quoted": {
        "csv_row.py": [
            [
                "def parse_row(text):\n    return text.split(',')",
                "import csv\n\ndef parse_row(text):\n    return next(csv.reader([text]))",
            ]
        ]
    },
    "url_query": {"query.py": [["urlencode(parameters)", "urlencode(parameters, doseq=True)"]]},
    "timezone_epoch": {
        "time_conversion.py": [
            ["value.replace(tzinfo=timezone.utc)", "value.astimezone(timezone.utc)"]
        ]
    },
    "context_cleanup": {
        "lifecycle.py": [
            [
                "    yield events\n    events.append('close')",
                "    try:\n        yield events\n    finally:\n        events.append('close')",
            ]
        ]
    },
    "exception_chain": {
        "counts.py": [
            [
                "except ValueError:\n        raise DomainError('invalid count') from None",
                "except ValueError as exc:\n        raise DomainError('invalid count') from exc",
            ]
        ]
    },
    "utf8_length": {
        "text_limits.py": [["len(text) <= limit", "len(text.encode('utf-8')) <= limit"]]
    },
    "chunk_generator": {
        "chunking.py": [["range(0,len(values),size+1)", "range(0,len(values),size)"]]
    },
    "mail_routing": {
        "mail_address.py": [
            ["return cleaned.split('@',1)[1]", "return cleaned.rsplit('@',1)[1].lower()"]
        ]
    },
    "cart_discount": {
        "cart_validation.py": [
            ["if price < 0 or quantity < 0", "if float(price) < 0 or quantity < 0"]
        ],
        "cart_money.py": [
            [
                "Decimal(str(price)) * quantity - Decimal(str(discount))",
                "Decimal(str(price)) * quantity * (Decimal('1') - Decimal(str(discount))/100)",
            ]
        ],
    },
    "import_map": {
        "registry.py": [
            [
                "        self.handlers[name]=handler",
                "        if name in self.handlers:\n"
                "            raise ValueError('duplicate name')\n"
                "        self.handlers[name]=handler",
            ],
            ["return list(self.handlers)", "return sorted(self.handlers)"],
        ]
    },
    "event_replay": {
        "event_validation.py": [["event['quantity'] <= 0", "event['quantity'] < 0"]],
        "event_order.py": [[",reverse=True", ""]],
        "event_replay.py": [
            [
                "total += event['quantity']",
                "total += event['quantity'] if event['operation'] == 'add' else -event['quantity']",
            ]
        ],
    },
    "report_pipeline": {
        "report_filter.py": [
            ["if not record.get('enabled',False)", "if record.get('enabled',False)"]
        ],
        "report_group.py": [
            [
                "result[record['team']]=record['score']",
                "result[record['team']]=result.get(record['team'],0)+record['score']",
            ]
        ],
        "report_render.py": [["totals.items()", "sorted(totals.items())"]],
    },
    "filesystem_paths": {
        "path_types.py": [
            [
                "suffix.lower() in str(PurePosixPath(name)).lower()",
                "PurePosixPath(name).suffix.lower() == suffix.lower()",
            ]
        ]
    },
    "lru_touch": {
        "lru.py": [
            [
                "        return self.data.get(key)",
                "        if key not in self.data:\n"
                "            return None\n"
                "        self.data.move_to_end(key)\n"
                "        return self.data[key]",
            ]
        ]
    },
    "stack_min": {"min_stack.py": [["value < self.mins[-1]", "value <= self.mins[-1]"]]},
}

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(
        os.environ.get("RUN_DOCKER_TESTS") != "1", reason="新任务契约仅允许真实Docker验收"
    ),
]


@pytest.mark.parametrize(
    "entry",
    [row for row in load_catalog() if row.source == "self_authored"],
    ids=lambda row: row.task_id,
)
def test_new_local_task_then_controller_reference_in_fresh_judge(entry):
    task = load_task(entry.path)
    settings = Settings(model="test", image=task.image)
    with DockerSandbox(settings, isolated_tests=True) as sandbox:
        sandbox.install_task(task)
        broken = sandbox.run_visible_tests()
        assert broken["exit_code"] == 1, broken
        for path, replacements in EDITS[task.task_id].items():
            for old, new in replacements:
                assert sandbox.operation("replace", path=path, old=old, new=new) == {
                    "replaced": True
                }
        visible = sandbox.run_visible_tests()
        assert visible["exit_code"] == 0, visible
        sources = sandbox.export_sources()
    final = verify_patch(settings, task, sources)
    assert final["passed"], final
