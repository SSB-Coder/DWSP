"""Temporary, job-specific cooling breaks. Leaves GPU and desktop settings alone."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

UNIT="dwsp15-run.service"
LOG=Path("runs/phase15/temperature.jsonl")


def control(*args):
    return subprocess.run(["systemctl","--user",*args,UNIT],capture_output=True,text=True,timeout=10)


def main():
    last_log = 0.0
    while control("is-active","--quiet").returncode==0:
        state=control("show","-p","FreezerState","--value").stdout.strip()
        if state not in ("frozen","running"):
            time.sleep(2)
            continue
        query=subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu,power.draw",
                              "--format=csv,noheader,nounits","-i","0"],capture_output=True,text=True,timeout=10)
        try:
            temp,busy,watts=map(float,query.stdout.strip().split(","))
        except ValueError:
            if state=="running":
                control("freeze")
            time.sleep(5)
            continue
        action=None
        if state=="running" and temp>=80:
            action="freeze"
        elif state=="frozen" and temp<=69:
            action="thaw"
        if action:
            control(action).check_returncode()
        if time.monotonic()-last_log < 60:
            time.sleep(3)
            continue
        last_log=time.monotonic()
        with LOG.open("a") as log:
            log.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),celsius=temp,
                                      utilization=busy,watts=watts,state=state,action=action))+"\n")
        time.sleep(3)


if __name__=="__main__":
    main()
