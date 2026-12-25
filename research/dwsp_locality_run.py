"""Run each GPU stage in a separate process and enforce the existing memory limit."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/locality-20261214"
STAGES = {
    "collect": ("dwsp_locality.py",),
    "train": ("dwsp_locality_train.py", "train"),
    "previous": ("dwsp_locality_train.py", "previous"),
    "decide": ("dwsp_locality_train.py", "decide"),
    "evaluate": ("dwsp_locality_eval.py", "evaluate"),
    "replay": ("dwsp_locality_eval.py", "replay"),
    "boolq": ("dwsp_locality_train.py", "boolq"),
    "mmlu": ("dwsp_locality_mmlu.py",),
}


def run(stage):
    args = STAGES[stage]
    RUN.mkdir(exist_ok=True)
    start = time.monotonic()
    with (RUN / f"{stage}.log").open("a") as file:
        result = subprocess.run(["systemd-run","--user","--scope","-p","MemoryMax=5G","-p","MemorySwapMax=0",
                                 sys.executable,*args], cwd=ROOT,stdout=file,stderr=subprocess.STDOUT)
    with (RUN/"stages.jsonl").open("a") as stream:
        stream.write(json.dumps({"stage":stage,"seconds":round(time.monotonic()-start,1),"exit":result.returncode})+"\n")
    if result.returncode:
        raise RuntimeError((RUN / f"{stage}.log").read_text()[-1600:])
    print(stage, "completed", flush=True)


if __name__ == "__main__":
    for current in sys.argv[1:]:
        run(current)
