"""Evaluate d1-constructed edits on original CounterFact records and CounterFact+ locality."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from dwsp_models import CONTROLLER, MODEL_DIR, PROJECT_DIR, TARGET, GPUModels
from dwsp_pilot import layer_observations, log_event, probe_view, question, save_json

DATASET = PROJECT_DIR / "data" / "counterfact.json"
DATASET_URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def make_cases(record):
    fact = record["requested_rewrite"]
    subject = fact["subject"]
    canonical = fact["prompt"].format(subject).rstrip()
    new = " " + fact["target_new"]["str"].strip()
    old = " " + fact["target_true"]["str"].strip()
    paraphrases = [(f"paraphrase-{i}", prefix.rstrip(), new, old)
                   for i, prefix in enumerate(record["paraphrase_prompts"])]
    neighbors = [(f"neighbor-{i}", prefix.rstrip(), old, new)
                 for i, prefix in enumerate(record["neighborhood_prompts"])]
    priming = (canonical + new).rstrip(". ") + ". "
    dynamic_neighbors = [(f"plus-{i}", priming + prefix, expected, foil)
                         for i, (_, prefix, expected, foil) in enumerate(neighbors)]
    return subject, ("rewrite", canonical, new, old), paraphrases, neighbors, dynamic_neighbors


def score_case(models, rewrite, paraphrases, neighbors, plus):
    return {"rewrite": models.score([rewrite])[0], "paraphrases": models.score(paraphrases),
            "neighbors": models.score(neighbors), "counterfact_plus": models.score(plus)}


def weight_plan(models, run_dir, rng, record_id, subject, rewrite, baseline, observations):
    state = {"case_id": record_id, "subject": subject, "edit_request": rewrite[1] + rewrite[2],
             "previous_answer": rewrite[3].strip(), "canonical_probe": probe_view([baseline])[0],
             "layer_weight_row_norms": observations}
    options = {str(i): f"Write a rank-one update in the MLP down projection of layer {i}"
               for i in observations}
    options["abstain"] = "Retain the original weights"
    layer = question(models, run_dir, rng, state, "Which layer should receive this factual edit?", options)
    if layer == "abstain":
        return None
    state["chosen_layer"] = int(layer)
    key = question(models, run_dir, rng, state, "Which prompt position should the edit key use?",
                   {"subject": "Use the MLP activation at the final token of the named subject",
                    "last": "Use the MLP activation at the last token of the prompt"})
    direction = question(models, run_dir, rng, state, "Which output direction should this edit write?",
                         {"contrast": "Raise the new first token relative to the old first token",
                          "new": "Raise the new first token alone"})
    gain = question(models, run_dir, rng, state, "Choose the magnitude as a fraction of the residual norm.",
                    {value: description for value, description in (("0.03", "Small update at three percent"),
                     ("0.10", "Moderate update at ten percent"), ("0.30", "Large update at thirty percent"),
                     ("0.60", "Strong update at sixty percent"), ("1.00", "Full residual magnitude"))})
    return {"layer": int(layer), "tensor": "mlp.down_proj.weight", "operation": "rank_one_add",
            "key_position": key, "direction": direction, "gain": float(gain)}


def run_counterfact(*, dataset_path=DATASET, model_root=MODEL_DIR, run_root=PROJECT_DIR / "runs", seed=73, limit=12):
    if limit < 1:
        raise ValueError("The benchmark case limit must be positive.")
    data = Path(dataset_path).read_bytes()
    records = json.loads(data)
    rng = random.Random(seed)
    rng.shuffle(records)
    run_dir = Path(run_root) / ("counterfact-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ"))
    run_dir.mkdir(parents=True)
    output = {"dataset_url": DATASET_URL, "dataset_sha256": sha256(data).hexdigest(), "source_records": len(records),
              "protocol": "seeded slice; original preferred on canonical prompt; distinguishable first answer tokens",
              "seed": seed, "requested_cases": limit, "target": TARGET, "controller": CONTROLLER,
              "eligibility_exclusions": [], "cases": []}
    try:
        with GPUModels(model_root) as models:
            output["gpu"] = models.details
            output["controller_runtime"] = models.controller_details
            output["dtype"] = str(models.dtype)
            observations = layer_observations(models)
            for record in records:
                case_id = record["case_id"]
                subject, rewrite, paraphrases, neighbors, plus = make_cases(record)
                if not all((paraphrases, neighbors)) or not models.distinct_first_tokens(rewrite[2], rewrite[3]):
                    output["eligibility_exclusions"].append({"case_id": case_id, "reason": "missing probes or same first answer token"})
                    continue
                original = models.score([rewrite])[0]
                if original["margin"] >= 0:
                    output["eligibility_exclusions"].append({"case_id": case_id, "reason": "original answer not preferred"})
                    continue
                log_event(run_dir, "counterfact_case_started", case_id=case_id, subject=subject)
                before = score_case(models, rewrite, paraphrases, neighbors, plus)
                plus_prefixes = [row[1] for row in plus]
                old_distributions = models.next_token_log_probs(plus_prefixes)
                edit = weight_plan(models, run_dir, rng, case_id, subject, rewrite, original, observations)
                weight_change = None
                if edit is not None:
                    saved, weight_change = models.apply_rank_one(edit["layer"], rewrite[1], subject, rewrite[2], rewrite[3],
                                                                 edit["key_position"], edit["direction"], edit["gain"])
                    try:
                        log_event(run_dir, "counterfact_edit_applied", case_id=case_id, edit=edit, weight_change=weight_change)
                        after = score_case(models, rewrite, paraphrases, neighbors, plus)
                        distributions = models.next_token_log_probs(plus_prefixes)
                        kl = [max(0.0, float((old.exp() * (old - updated)).sum()))
                              for old, updated in zip(old_distributions, distributions, strict=True)]
                    finally:
                        models.restore_matrix(edit["layer"], saved)
                        log_event(run_dir, "counterfact_edit_restored", case_id=case_id, bit_exact=True)
                else:
                    after, kl = before, [0.0] * len(plus)
                output["cases"].append({"case_id": case_id, "subject": subject, "edit": edit, "before": before,
                                        "after": after, "weight_change": weight_change, "counterfact_plus_kl": kl})
                save_json(run_dir / "benchmark.json", output)
                if len(output["cases"]) >= limit:
                    break
    except BaseException as error:
        log_event(run_dir, "failed", error_type=type(error).__name__, message=str(error))
        raise
    output["summary"] = summarize_benchmark(output["cases"])
    save_json(run_dir / "benchmark.json", output)
    log_event(run_dir, "completed", summary=output["summary"])
    return run_dir, output["summary"]


def summarize_benchmark(cases):
    if not cases:
        raise ValueError("The selected sample contains no eligible CounterFact cases.")
    measures = {"eligible_cases": len(cases), "applied_edits": sum(row["edit"] is not None for row in cases),
                "counterfact_plus_mean_kl": mean(mean(row["counterfact_plus_kl"]) for row in cases)}
    for stage in ("before", "after"):
        result = {"rewrite": mean(row[stage]["rewrite"]["correct"] for row in cases)}
        result.update({metric: mean(mean(p["correct"] for p in row[stage][metric]) for row in cases)
                       for metric in ("paraphrases", "neighbors", "counterfact_plus")})
        measures[stage] = result
    return measures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    destination, metrics = run_counterfact(dataset_path=args.dataset, model_root=args.models, seed=args.seed, limit=args.cases)
    print(destination)
    print(json.dumps(metrics, indent=2))
