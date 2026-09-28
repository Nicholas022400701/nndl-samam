"""Training metadata stored in the two released checkpoints, next to the training defaults of the pinned upstream code.

Each Lightning checkpoint is loaded once on the CPU with ``weights_only=False``. Only metadata is kept, never a
tensor: the top-level keys, the Lightning version, ``epoch`` and ``global_step``, every counter under ``loops``,
the optimizer state (range of the per-parameter step counters, parameter-group settings without the parameter
ids), the learning-rate scheduler state, the saved hyper-parameters verbatim, the callback keys, and the size of
the state dict split by module prefix. The upstream training script, Lightning module and data module of the
pinned checkout are then scanned for the lines that define the training defaults (iterations, batch size,
learning rate, loss weights, schedule, crops), each recorded with its file and line number, and the saved
hyper-parameters are placed next to the code defaults key by key. The job states facts about files; any reading
of them belongs to the report.
"""
from __future__ import annotations

import hashlib
import logging
import pickle
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch

from lab import environment as env

log = logging.getLogger("checkpoint_job")
CHECKPOINTS = {"samam_x8": "samam_x8", "samam_x4": "samam_x4"}
PRIMITIVES = (int, float, str, bool, type(None))
MAX_FLATTENED = 400
UPSTREAM_PATTERNS = {
    "TRAIN/train_SaMam.py": [r"add_argument\(", r"max_epochs\s*=", r"max_steps\s*=", r"Trainer\(", r"accumulate", r"precision",
                             r"save_checkpoint", r"val_check_interval", r"accelerator\s*=", r"devices\s*=", r"callbacks\s*=",
                             r"LearningRateMonitor\(", r"LightningModel\(", r"DataModule\(", r"trainer\.fit\("],
    "TRAIN/lightning_module/lightningmodel.py": [r"^\s*(style_weight|content_weight|lambda1|lambda2|lr)\s*=.*,\s*$", r"Adam\(",
                                                 r"lr_lambda", r"LambdaLR", r"\"interval\"|'interval'", r"\"frequency\"|'frequency'",
                                                 r"self\.loss_func\s*=", r"save_hyperparameters", r"return self\.content_weight",
                                                 r"return 1\s*/", r"^\s*\*\*_", r"def __init__", r"def configure_optimizers",
                                                 r"def training_step", r"self\.log\("],
    "TRAIN/lightning_module/datamodule.py": [r"Resize\(", r"RandomCrop\(", r"CenterCrop\(", r"EndlessDataset\(", r"DataLoader\(",
                                             r"def __init__", r"def get_files", r"train_test_split\(", r"files_in\("],
    "TRAIN/lightning_module/dataset.py": [r"^class EndlessDataset", r"^class StylizationDataset", r"def __iter__", r"def __len__",
                                          r"while True", r"random\.(choice|shuffle|randint|randrange|sample)", r"return len\("],
}
ARGUMENT_PATTERN = re.compile(r"add_argument\('--([\w-]+)'(?P<rest>.*)")
DEFAULT_PATTERN = re.compile(r"default=(?P<value>'[^']*'|\"[^\"]*\"|[\w.\-]+)")
TYPE_PATTERN = re.compile(r"type=(?P<value>\w+)")


def plain(value: Any) -> Any:
    """Convert a metadata value to something JSON can hold, never keeping tensor contents."""
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else f"tensor{tuple(value.shape)}:{str(value.dtype).replace('torch.', '')}"
    if isinstance(value, PRIMITIVES):
        return value
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        items = {str(k): plain(v) for k, v in value.items()}
        for k, v in (getattr(value, "__dict__", None) or {}).items():  # state of stubbed non-dict classes
            items[f"@{k}"] = plain(v)
        return items
    if isinstance(value, Path):
        return str(value)
    return f"{type(value).__module__}.{type(value).__name__}"


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries and lists into dotted paths with primitive leaves."""
    leaves: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            leaves.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            leaves.update(flatten(item, f"{prefix}[{index}]"))
    else:
        leaves[prefix] = plain(value)
    return leaves


PACKAGE_FOR_MODULE = {"lightning": "lightning", "lightning_fabric": "lightning", "pytorch_lightning": "pytorch-lightning"}
STUBBED_CLASSES: list[str] = []


class TolerantUnpickler(pickle.Unpickler):
    """Unpickler that replaces classes from missing packages with dict-like stubs, so metadata stays readable."""

    def find_class(self, module: str, name: str):  # noqa: D401
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            STUBBED_CLASSES.append(f"{module}.{name}")
            return type(name, (dict,), {"__module__": module})


def load_checkpoint(path: Path) -> tuple[dict | None, str]:
    """Load a checkpoint on the CPU; install the missing Lightning package and retry once, then fall back to stubs."""
    error_text = ""
    for attempt in range(2):
        try:
            return torch.load(str(path), map_location="cpu", weights_only=False), ""
        except ModuleNotFoundError as error:
            error_text = f"{type(error).__name__}: {error}"
            package = PACKAGE_FOR_MODULE.get((error.name or "").split(".")[0], "pytorch-lightning")
            log.warning("%s: %s (attempt %d)", path.name, error, attempt + 1)
            if attempt == 0:
                log.info("installing %s and retrying", package)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], capture_output=True, text=True)
        except Exception as error:  # noqa: BLE001 - the failure itself is the finding
            return None, f"{type(error).__name__}: {str(error)[:300]}"
    try:
        module = types.ModuleType("tolerant_pickle")
        module.Unpickler, module.load = TolerantUnpickler, pickle.load
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=module)
        return checkpoint, f"loaded with stub classes after {error_text}"
    except Exception as error:  # noqa: BLE001
        return None, f"{error_text}; stub fallback failed: {type(error).__name__}: {str(error)[:200]}"


def describe_state_dict(state: dict) -> dict:
    """Key count, parameter count and dtypes of the state dict, split by the first key segment(s)."""
    by_prefix: dict[str, dict] = {}
    dtypes: dict[str, int] = {}
    total = 0
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        parts = key.split(".")
        prefix = ".".join(parts[:2]) if parts[0] == "model" and len(parts) > 1 else parts[0]
        entry = by_prefix.setdefault(prefix, {"keys": 0, "numel": 0})
        entry["keys"] += 1
        entry["numel"] += value.numel()
        total += value.numel()
        dtype = str(value.dtype).replace("torch.", "")
        dtypes[dtype] = dtypes.get(dtype, 0) + 1
    model_numel = sum(v.numel() for k, v in state.items() if k.startswith("model.") and isinstance(v, torch.Tensor))
    return {"keys": len(state), "numel_total": total, "numel_model_prefix": model_numel, "dtypes": dtypes,
            "by_prefix": dict(sorted(by_prefix.items())), "first_keys": list(state.keys())[:5], "last_keys": list(state.keys())[-5:]}


def describe_optimizer(states: Any) -> Any:
    """Per-parameter step counter range and the parameter groups without their parameter id lists."""
    if not isinstance(states, list):
        return plain(states)
    described = []
    for optimizer_state in states:
        if not isinstance(optimizer_state, dict):
            described.append(plain(optimizer_state))
            continue
        steps = []
        state_keys: set[str] = set()
        for entry in optimizer_state.get("state", {}).values():
            if isinstance(entry, dict):
                state_keys.update(str(k) for k in entry.keys())
                step = entry.get("step")
                if step is not None:
                    steps.append(float(step.item() if isinstance(step, torch.Tensor) else step))
        groups = []
        for group in optimizer_state.get("param_groups", []):
            groups.append({k: plain(v) for k, v in group.items() if k != "params"} | {"n_params": len(group.get("params", []))})
        described.append({"n_state_entries": len(optimizer_state.get("state", {})), "state_entry_keys": sorted(state_keys),
                          "step_min": min(steps) if steps else None, "step_max": max(steps) if steps else None,
                          "n_step_values": len(steps), "param_groups": groups,
                          "other_keys": sorted(k for k in optimizer_state.keys() if k not in ("state", "param_groups"))})
    return described


def describe_checkpoint(name: str, path: Path) -> dict:
    """Everything the job records about one checkpoint file."""
    checkpoint, error = load_checkpoint(path)
    report: dict[str, Any] = {"file": env.short_path(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "load_note": error, "stubbed_classes": sorted(set(STUBBED_CLASSES))}
    if checkpoint is None:
        return report
    report["top_level_keys"] = {str(k): type(v).__name__ for k, v in checkpoint.items()}
    for key in ("pytorch-lightning_version", "epoch", "global_step", "hparams_name", "hyper_parameters", "callbacks", "loops",
                "lr_schedulers", "optimizer_states", "state_dict"):
        if key not in checkpoint:
            report[key] = None
            continue
        value = checkpoint[key]
        if key == "state_dict":
            report[key] = describe_state_dict(value)
        elif key == "optimizer_states":
            report[key] = describe_optimizer(value)
        elif key == "loops":
            leaves = flatten(value)
            report[key] = {"n_leaves": len(leaves), "leaves": dict(list(leaves.items())[:MAX_FLATTENED])}
            report["loop_counters"] = {k: v for k, v in leaves.items() if k.endswith("total.completed") or k.endswith("total.ready")}
        elif key == "callbacks":
            report[key] = {"keys": [str(k) for k in value.keys()] if isinstance(value, dict) else plain(value),
                           "content": plain(value) if isinstance(value, dict) else None}
        elif key == "hyper_parameters":
            report[key] = plain(dict(value))
        else:
            report[key] = plain(value)
    report["other_top_level"] = {str(k): plain(v) for k, v in checkpoint.items()
                                 if k not in ("state_dict", "optimizer_states", "loops", "callbacks", "lr_schedulers", "hyper_parameters")}
    log.info("%s: keys %s | epoch %s | global_step %s | lightning %s", name, sorted(report["top_level_keys"]), report.get("epoch"),
             report.get("global_step"), report.get("pytorch-lightning_version"))
    return report


def scan_upstream(repository: Path) -> dict:
    """Record the lines of the pinned training code that define defaults, with file and line numbers."""
    findings: dict[str, Any] = {"commit": env.REPOSITORIES["SaMam"][1], "files": {}, "arguments": {}}
    for relative, patterns in UPSTREAM_PATTERNS.items():
        path = repository / relative
        if not path.exists():
            findings["files"][relative] = {"error": "missing"}
            continue
        lines = path.read_text(errors="replace").splitlines()
        hits = []
        for number, text in enumerate(lines, start=1):
            if any(re.search(p, text) for p in patterns):
                hits.append({"line": number, "text": text.strip()[:200]})
            argument = ARGUMENT_PATTERN.search(text)
            if argument:
                rest = argument.group("rest")
                # defaults may sit on the same line or the next one
                probe = rest if "default=" in rest else rest + " " + (lines[number] if number < len(lines) else "")
                default = DEFAULT_PATTERN.search(probe)
                kind = TYPE_PATTERN.search(probe)
                findings["arguments"][argument.group(1).replace("-", "_")] = {
                    "file": relative, "line": number, "default": default.group("value").strip("'\"") if default else None,
                    "type": kind.group("value") if kind else None}
        findings["files"][relative] = {"n_lines": len(lines), "hits": hits}
    return findings


def compare(hyper: dict | None, upstream: dict) -> list[dict]:
    """Place each saved hyper-parameter next to the code default of the same name."""
    rows = []
    if not hyper:
        return rows
    for key in sorted(hyper):
        saved = hyper[key]
        default = upstream["arguments"].get(key)
        row = {"key": key, "checkpoint": saved, "code_default": default["default"] if default else None,
               "code_line": f"{default['file']}:{default['line']}" if default else None}
        if default and default["default"] is not None:
            row["same_text"] = str(saved).replace("_", "") == str(default["default"]).replace("_", "")
        rows.append(row)
    return rows


def main() -> dict:
    env.configure_logging()
    started = time.time()
    log.info("environment: %s", env.describe_environment())
    repositories = env.clone_repositories(["SaMam"])
    upstream = scan_upstream(repositories["SaMam"])
    log.info("upstream arguments found: %d; files: %s", len(upstream["arguments"]),
             {k: v.get("n_lines") for k, v in upstream["files"].items()})
    checkpoints = {}
    for name, key in CHECKPOINTS.items():
        path = Path(env.weight_paths([key])[key])
        checkpoints[name] = describe_checkpoint(name, path)
        checkpoints[name]["comparison_with_code_defaults"] = compare(checkpoints[name].get("hyper_parameters"), upstream)
    summary = {"job": "checkpoint_metadata", "environment": env.describe_environment(), "upstream_commits": {"SaMam": upstream["commit"]},
               "checkpoints": checkpoints, "upstream_defaults": upstream, "elapsed_s": round(time.time() - started, 1),
               "note": "metadata only; tensor contents are never stored; strings in hyper_parameters are recorded verbatim"}
    env.write_json(env.ARTIFACT_DIR / "summary.json", summary)
    for name, report in checkpoints.items():
        log.info("%s: global_step %s, epoch %s, state_dict numel %s (model prefix %s), loop counters %s", name, report.get("global_step"),
                 report.get("epoch"), (report.get("state_dict") or {}).get("numel_total"), (report.get("state_dict") or {}).get("numel_model_prefix"),
                 report.get("loop_counters"))
    return summary
