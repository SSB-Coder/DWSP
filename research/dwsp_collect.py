"""Collect real Qwen activations and reversible weight-edit outcomes."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from dwsp_models import GPUModels, MODEL_DIR, PROJECT_DIR, TARGET, cuda_details
from dwsp_pilot import HELDOUT, PROBES, log_event, save_json, summarize

TRAIN_LAYERS = (6, 7, 9, 10, 11, 13, 14, 15, 17)
TEST_LAYERS = (8, 12, 16)
SPLIT_SPECS = {"train": (2401, 32, 6), "validation": (3401, 8, 2), "test": (4401, 12, 3)}
EVALUATION_PROMPTS = (
    ("transfer-01", "The capital city of Portugal is", " Lisbon", " Warsaw"),
    ("transfer-02", "The standard chemical symbol for silver is", " Ag", " Au"),
    ("transfer-03", "The mammal with a trunk and tusks is an", " elephant", " otter"),
    ("transfer-04", "The closest star to Earth is the", " Sun", " Moon"),
    ("transfer-05", "A regular hexagon has this many sides:", " six", " eight"),
    ("transfer-06", "The main ingredient of guacamole is", " avocado", " tomato"),
    ("transfer-07", "A person uses a thermometer to measure", " temperature", " distance"),
    ("transfer-08", "A common domestic animal that purrs is a", " cat", " horse"),
)
GROUPS = {"observed": PROBES, "label": HELDOUT, "transfer": EVALUATION_PROMPTS}
DIVISORS = (2, 4, 8, 16, 32, 64, 128, 256)
EXPECTED_CHOICES = 9


def fit_check():
    gpu = cuda_details()
    meminfo = Path("/proc/meminfo").read_text()
    host = {line.split(":")[0]: int(line.split()[1]) // 1024 for line in meminfo.splitlines()
            if line.startswith(("MemAvailable:", "SwapFree:"))}
    if host["MemAvailable"] < 7 * 1024:
        raise RuntimeError(f"Insufficient host RAM headroom: {host['MemAvailable']} MiB")
    if gpu["free_mib"] < 4800:
        raise RuntimeError(f"Insufficient CUDA headroom for Qwen collection: {gpu['free_mib']} MiB")
    return {"cuda": gpu, "host_mib": host}


def all_scores(models):
    return {name: models.score(list(cases), batch_size=4) for name, cases in GROUPS.items()}


def output_measurements(models, shortlist, probes=PROBES):
    """Pool observed output activations per row while preserving prompt-level statistics."""
    captured = {key: [] for key in shortlist}
    by_layer = {}
    for layer, row in shortlist:
        by_layer.setdefault(layer, []).append(row)

    def capture(layer, rows):
        def callback(_module, _inputs, output):
            data = output[:, :, rows].detach().float().cpu()
            for i, row in enumerate(rows):
                captured[layer, row].extend(data[:, :, i].tolist())
        return callback

    handles = [models.layers()[layer].mlp.down_proj.register_forward_hook(capture(layer, rows))
               for layer, rows in by_layer.items()]
    try:
        # Each row of each batch is the unpadded prefix for a development prompt.
        models.next_token_log_probs([case[1] for case in probes])
    finally:
        for handle in handles:
            handle.remove()
    result = {}
    for key, prompts in captured.items():
        magnitudes = [abs(value) for prompt in prompts for value in prompt]
        result[key] = {"rms": math.sqrt(mean(value**2 for value in magnitudes)),
                       "max_abs": max(magnitudes),
                       "per_prompt_rms": [math.sqrt(mean(value**2 for value in prompt)) for prompt in prompts]}
    return result


def make_candidates(models, rng):
    rows = {}
    for layer in range(len(models.layers())):
        top = models.row_norms(layer).topk(8)
        peer = max(float(torch.quantile(top.values[1:], 0.5)), 1e-8)
        main, runner_up = [int(index) for index in top.indices[:2]]
        first, second = top.values[:2].tolist()
        rows[layer] = {"top": (main, first), "runner_up": (runner_up, second), "peer": peer,
                       "gap": first / max(second, 1e-8)}
    ranked = sorted(rows, key=lambda layer: (-rows[layer]["gap"], layer))
    shortlist = ranked[:3]
    decoy = rng.choice(ranked[3:])
    choices = [(layer, "top", 3 if index == 0 else 1)
               for index, layer in enumerate([*shortlist, decoy])]
    choices.append((shortlist[0], "runner_up", 1))
    keys = [(layer, rows[layer][which][0]) for layer, which, _ in choices]
    activation = output_measurements(models, keys)
    candidates = [{"action": "none"}]
    for layer, which, count in choices:
        row, norm = rows[layer][which]
        peer = rows[layer]["peer"]
        divisors = sorted(DIVISORS, key=lambda divisor: (abs(math.log(max(norm / divisor, 1e-8) / peer)), divisor))[:count]
        for divisor in divisors:
            candidates.append({"action": "scale", "layer": layer, "row": row, "divisor": divisor,
                               "weight_l2": norm, "next_row_gap": rows[layer]["gap"],
                               "weight_to_peer": norm / peer, "projected_to_peer": norm / divisor / peer,
                               "activation": activation[layer, row]})
    # A modest alternative on the leading candidate broadens the action labels even on clean checkpoints.
    leading_layer = shortlist[0]
    leading_row, leading_norm = rows[leading_layer]["top"]
    tried = {c["divisor"] for c in candidates if c.get("layer")==leading_layer and c.get("row")==leading_row}
    divisor = min(set(DIVISORS) - tried, key=lambda div: abs(math.log(max(leading_norm / div, 1e-8) / rows[leading_layer]["peer"])))
    candidates.append({"action":"scale","layer":leading_layer,"row":leading_row,"divisor":divisor,
                       "weight_l2":leading_norm,"next_row_gap":rows[leading_layer]["gap"],
                       "weight_to_peer":leading_norm / rows[leading_layer]["peer"],
                       "projected_to_peer":leading_norm / divisor / rows[leading_layer]["peer"],
                       "activation":activation[leading_layer,leading_row]})
    assert len(candidates) == EXPECTED_CHOICES
    rng.shuffle(candidates)
    return candidates


def outcome_summary(clean, damaged, post):
    results = {}
    for name, rows in post.items():
        metrics = summarize(clean[name], rows)
        initial = summarize(clean[name], damaged[name])["mean_absolute_margin_shift_from_clean"]
        error = metrics["mean_absolute_margin_shift_from_clean"]
        results[name] = {**metrics, "mean_candidate_margin_delta": mean(
            a["margin"] - b["margin"] for a,b in zip(rows,damaged[name],strict=True)),
            "margin_error_recovered": (1 - error / initial) if initial > 1e-8 else None}
    return results


def collect_case(models, clean, split, index, seed, clean_case, used_fault_rows):
    rng = random.Random(seed)
    fault = None
    faulty_weight_before = None
    case_id = f"{split}-{index:02d}"
    try:
        if not clean_case:
            layers = TEST_LAYERS if split == "test" else TRAIN_LAYERS
            layer = layers[index % len(layers)]
            largest = models.row_norms(layer).topk(8).indices.tolist()
            available = [row for row in largest if (layer, row) not in used_fault_rows]
            row = rng.choice(available)
            used_fault_rows.add((layer,row))
            factor = rng.choice((16, 32, 64, 128))
            faulty_weight_before = models.scale_row(layer,row,factor)
            fault = {"layer":layer,"row":row,"factor":factor}
        damaged = all_scores(models) if fault is not None else clean
        candidates = make_candidates(models,rng)
        for candidate in candidates:
            if candidate["action"] == "none":
                post=damaged
            else:
                layer, row = candidate["layer"], candidate["row"]
                before = models.scale_row(layer,row,1 / candidate["divisor"])
                try:
                    after = models.matrix(layer)[row].detach().cpu()
                    delta = after.float() - before.float()
                    candidate["weight_delta"] = {"entries_changed": int(delta.count_nonzero()),
                        "row_size": delta.numel(), "l2": float(delta.norm()),
                        "row_l2_before": float(before.float().norm()), "row_l2_after": float(after.float().norm())}
                    post = all_scores(models)
                finally:
                    models.restore_row(layer,row,before)
            candidate["scores"] = post
            candidate["outcome"] = outcome_summary(clean,damaged,post)
        label = min(range(len(candidates)), key=lambda i: (
            candidates[i]["outcome"]["label"]["mean_absolute_margin_shift_from_clean"],
            candidates[i]["action"] != "none",
        ))
        # On clean cases any edit is unnecessary, even if rounding ties its scores with no-op.
        if clean_case:
            label = next(i for i,candidate in enumerate(candidates) if candidate["action"]=="none")
        return {"case_id":case_id,"split":split,"seed":seed,"fault":fault,"label":label,
                "candidates":candidates,"damaged":damaged}
    finally:
        if fault is not None:
            models.restore_row(fault["layer"],fault["row"],faulty_weight_before)


def collect_dataset(run_dir, model_root=MODEL_DIR, *, specs=SPLIT_SPECS):
    """Use clean scores only for offline supervision and evaluation."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    info = fit_check()
    dataset = run_dir / "qwen_edit_cases.jsonl"
    if dataset.exists():
        raise FileExistsError(dataset)
    used_fault_rows = set()
    try:
        with GPUModels(model_root,controller=False) as models:
            torch.cuda.reset_peak_memory_stats()
            clean = all_scores(models)
            save_json(run_dir/"qwen_clean_scores.json",clean)
            for split, (offset, count, nclean) in specs.items():
                clean_indices = set(random.Random(offset).sample(range(count),nclean))
                for index in range(count):
                    case = collect_case(models,clean,split,index,offset+index,index in clean_indices,used_fault_rows)
                    with dataset.open("a") as out:
                        out.write(json.dumps(case,allow_nan=False)+"\n")
                    log_event(run_dir,"collected",case=case["case_id"],fault=case["fault"],candidates=len(case["candidates"]))
            restore = all_scores(models)
            maximum_shift = max(summarize(clean[name],restore[name])["max_absolute_margin_shift_from_clean"] for name in GROUPS)
            if maximum_shift != 0:
                raise RuntimeError(f"Qwen outputs changed after restoration: {maximum_shift}")
            info["qwen_cuda_peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
            info["qwen_cuda_free_at_end_mib"] = cuda_details()["free_mib"]
    except BaseException as e:
        log_event(run_dir,"collection_failed",error=repr(e))
        raise
    save_json(run_dir/"qwen_collection.json",{"utc":datetime.now(timezone.utc).isoformat(),"target":TARGET,
              "specs":specs,"train_layers":TRAIN_LAYERS,"test_layers":TEST_LAYERS,"memory":info,
              "restored_margin_shift": maximum_shift,"elapsed_seconds":round(perf_counter()-start,2)})
    return dataset


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    args=parser.parse_args()
    print(collect_dataset(args.run_dir),flush=True)
