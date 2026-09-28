#!/usr/bin/env python3
"""Run a generated notebook locally on CPU: ``%%writefile`` cells write files, ``%pip`` lines are skipped,
``/kaggle`` is redirected to a fake tree and extra job arguments are appended for the tiny CPU model.

Usage: ``python3 train/nbsim.py <kernel dir> <fake root> [extra job argument ...]``
"""
import json
import sys
from pathlib import Path


def main() -> int:
    directory, root, extra = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    notebook = json.load(open(directory / "main.ipynb"))
    import importlib.machinery
    import types

    fake = types.ModuleType("mamba_ssm")
    fake.__spec__ = importlib.machinery.ModuleSpec("mamba_ssm", None)
    sys.modules["mamba_ssm"] = fake
    namespace: dict = {"__name__": "__main__"}
    for item in notebook["cells"]:
        if item["cell_type"] != "code":
            continue
        source = "".join(item["source"]).replace("/kaggle", root)
        if source.startswith("%%writefile"):
            header, body = source.split("\n", 1)
            target = Path(header.split()[-1])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
            print(f"[SIM] wrote {target} ({len(body)} bytes)")
            continue
        lines = []
        for line in source.splitlines():
            if line.lstrip().startswith(("%", "!")):
                print(f"[SIM] skipped magic: {line[:80]}")
                continue
            if line.startswith("JOB_ARGUMENTS = ") and extra:
                line = f"JOB_ARGUMENTS = {json.dumps(json.loads(line[len('JOB_ARGUMENTS = '):]) + extra)}"
            if line.strip().startswith('"--max-seconds", "2400",') and extra:
                line = line.replace("2400", extra[extra.index("--max-seconds") + 1] if "--max-seconds" in extra else "2400")
            if line.strip().startswith('"--scan-backend", "cuda",') and extra and "--scan-backend" in extra:
                line = line.replace('"cuda"', '"torch"')
            if line.strip().startswith('"--resolutions", "512,256",') and extra and "--resolutions" in extra:
                line = line.replace("512,256", extra[extra.index("--resolutions") + 1])
            lines.append(line)
        print(f"[SIM] running cell {item['id']}")
        exec(compile("\n".join(lines), f"cell-{item['id']}", "exec"), namespace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
