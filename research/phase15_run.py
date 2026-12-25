"""Serial, restartable GPU stages. Run in a user scope with 5 GiB RAM and no swap."""
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

RUN=Path("runs/phase15")
STAGES={
    "collect":["phase15_data.py"],
    "zs_inputs":["phase15_eval.py","zs_inputs"],
    "train":["phase15_train.py","train"],
    "decide":["phase15_train.py","decide"],
    "evaluate":["phase15_eval.py","evaluate"],
    "replay":["phase15_eval.py","replay"],
    "zs_transfer":["phase15_eval.py","zs_transfer"],
    "boolq":["phase15_eval.py","boolq"],
    "mmlu":["phase15_eval.py","mmlu"],
    "report":["phase15_report.py"],
}


def run():
    RUN.mkdir(parents=True,exist_ok=True)
    if "--follow" in sys.argv:
        while subprocess.run(["systemctl","--user","is-active","--quiet","dwsp15-collect.service"]).returncode == 0:
            sleep(5)
    for name,args in STAGES.items():
        done=RUN/(name+".done")
        if done.exists():
            continue
        if name=="collect" and all(len(list((RUN/group).glob("*.json")))==n for group,n in
                                  [("train",400),("val",80),("test",200)]):
            done.write_text("completed by standalone collection\n")
            continue
        start=monotonic()
        with (RUN/(name+".log")).open("a") as log:
            result=subprocess.run([sys.executable,"-u",*args],stdout=log,stderr=subprocess.STDOUT)
        record=dict(stage=name,seconds=round(monotonic()-start,2),exit=result.returncode)
        with (RUN/"stages.jsonl").open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        if result.returncode:
            raise RuntimeError((RUN/(name+".log")).read_text()[-1200:])
        done.write_text(json.dumps(record)+"\n")


if __name__=="__main__":
    run()

