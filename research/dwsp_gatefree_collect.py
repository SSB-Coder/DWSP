"""Collect a prospective CounterFact holdout for gate-free edit selection."""
import json
from pathlib import Path
import random

import torch

from dwsp_cf_experiment import collect_case, prior_subjects, prompt_groups, score_groups, subject_key
from dwsp_collect import fit_check
from dwsp_counterfact import DATASET
from dwsp_models import GPUModels
from dwsp_pilot import log_event, save_json

SEED = 648297
FRESH_CASES = 24


def collect_fresh(previous, run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / "fresh_counterfact.jsonl"
    if output.exists():
        raise FileExistsError(output)
    excluded = prior_subjects()
    excluded.update(subject_key(json.loads(line)["subject"]) for line in Path(previous).read_text().splitlines())
    records = json.loads(DATASET.read_bytes())
    rng = random.Random(SEED)
    rng.shuffle(records)
    memory = fit_check()
    save_json(run_dir / "protocol.json", {
        "source": "Official CounterFact records",
        "seed": SEED, "fresh_subjects": FRESH_CASES, "excluded_prior_subjects": sorted(excluded),
        "training": "Previous CounterFact train and now-retired test cohorts",
        "validation": "Previous CounterFact validation cohort only",
        "strict": "canonical new answer wins, hidden paraphrase flips, no previously correct hidden neighbor flips",
        "readouts": {"measured": "d1 sees pilot-edit measurements, no external candidate filter or override",
                     "projected": "d1 only sees original model scores, candidate settings and weight/activation factors"},
    })
    count = 0
    with GPUModels(controller=False) as models:
        torch.cuda.reset_peak_memory_stats()
        for record in records:
            subject, groups = prompt_groups(record)
            key = subject_key(subject)
            if key in excluded:
                continue
            try:
                before = score_groups(models, groups)
            except ValueError as error:
                if "boundary" not in str(error):
                    raise
                continue
            if before["rewrite"][0]["correct"]:
                continue
            cohort = "test_a" if count < FRESH_CASES // 2 else "test_b"
            case = collect_case(models, record, subject, groups, before, cohort, run_dir, rng)
            with output.open("a") as stream:
                stream.write(json.dumps(case, allow_nan=False) + "\n")
            excluded.add(key)
            count += 1
            log_event(run_dir, "fresh_case_collected", case=case["case_id"], completed=count, total=FRESH_CASES)
            if count == FRESH_CASES:
                break
        memory["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if count != FRESH_CASES:
        raise RuntimeError(f"Collected only {count} fresh subjects")
    save_json(run_dir / "collection.json", {"n": count, "memory": memory})
    return output


if __name__ == "__main__":
    import sys

    print(collect_fresh(*sys.argv[1:]))
