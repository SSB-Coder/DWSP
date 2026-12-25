"""Collect varied Qwen row-edit cases with independently measured no-edit labels."""

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from dwsp_collect import DIVISORS, fit_check, outcome_summary, output_measurements
from dwsp_models import GPUModels, MODEL_DIR, TARGET, cuda_details
from dwsp_pilot import log_event, save_json

# Laid out before collection. The test split also uses a distinct prompt bank.
FAMILIES = {
    "train": {"amplification": 24, "clean": 10, "attenuation": 7, "outside_projection": 7},
    "validation": {"amplification": 6, "clean": 3, "attenuation": 2, "outside_projection": 2},
    "test": {"amplification": 9, "clean": 5, "attenuation": 3, "outside_projection": 3},
}
SEEDS = {"train": 6101, "validation": 7101, "test": 8101}
LAYERS = {"train": (3, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18),
          "validation": (3, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18),
          "test": (4, 8, 12, 16, 19, 21)}
GROUP_SIZES = {"observed": 4, "label": 4, "guard": 3, "transfer": 5}
MIN_GAIN = 0.03
MIN_RECOVERY = 0.10
MAX_GUARD_DRIFT = 0.035

FACTS = (
    ("The capital of Japan is", "Tokyo", "Seoul"),
    ("A baby cat is called a", "kitten", "puppy"),
    ("The instrument with black and white keys is a", "piano", "flute"),
    ("The freezing point of pure water in Celsius is", "zero", "fifty"),
    ("The largest planet in the solar system is", "Jupiter", "Earth"),
    ("The plural of mouse is", "mice", "mouse"),
    ("The opposite of east is", "west", "north"),
    ("The metal whose symbol is Fe is", "iron", "copper"),
    ("The ocean between Africa and Australia is the", "Indian", "Atlantic"),
    ("The organ that pumps blood is the", "heart", "lung"),
    ("A substance used to season food is", "salt", "sand"),
    ("The number of endpoints on a line segment is", "two", "three"),
    ("The capital of Canada is", "Ottawa", "Toronto"),
    ("A person who cuts and styles hair is a", "hairdresser", "carpenter"),
    ("Earth orbits the", "Sun", "Moon"),
    ("A triangle has three", "sides", "wheels"),
    ("Adult humans normally breathe using their", "lungs", "knees"),
    ("The opposite of loud is", "quiet", "bright"),
    ("The number of days in a week is", "seven", "eight"),
    ("The poultry animal that quacks is a", "duck", "chicken"),
    ("The number of wheels on an ordinary bicycle is", "two", "four"),
    ("A baby dog is called a", "puppy", "kitten"),
    ("The capital of Egypt is", "Cairo", "Athens"),
    ("The gas humans breathe to survive is", "oxygen", "helium"),
    ("A clock is used to tell the", "time", "weather"),
    ("The season following spring is", "summer", "winter"),
    ("The color of ripe bananas is usually", "yellow", "blue"),
    ("The opposite of empty is", "full", "thin"),
    ("The chemical symbol for oxygen is", "O", "N"),
    ("A hexagon has six", "sides", "corners on each side"),
    ("The musician who plays a violin is a", "violinist", "drummer"),
    ("The liquid that turns into ice when frozen is", "water", "sand"),
    ("The capital of Norway is", "Oslo", "Dublin"),
    ("The largest continent is", "Asia", "Europe"),
    ("The tool used to drive a screw is a", "screwdriver", "paintbrush"),
    ("The opposite of upward is", "downward", "forward"),
    ("A honeybee generally has six", "legs", "wings"),
    ("The number immediately after nine is", "ten", "eight"),
    ("A toe is part of the", "foot", "hand"),
    ("A map typically helps people find", "locations", "recipes"),
    ("The planet humans live on is", "Earth", "Venus"),
    ("A square has four equal", "sides", "diagonals"),
    ("The plural of child is", "children", "childs"),
    ("The sound associated with a barking animal is made by a", "dog", "cat"),
    ("A telescope is used to view distant", "objects", "flavors"),
    ("The metal whose symbol is Cu is", "copper", "iron"),
    ("The direction opposite to north is", "south", "east"),
    ("A typical human hand has five", "fingers", "elbows"),
)


def prompt_groups(split, rng):
    """Draw from split-specific banks, with disjoint roles inside each bank."""
    split_index = tuple(FAMILIES).index(split)
    base = split_index * 16
    bank = []
    for index, (prompt, answer, foil) in enumerate(FACTS[base:base + 16]):
        bank.append((f"{split}-fact-{index}", prompt, " " + answer, " " + foil))
    for index in range(32):
        start = index % 8 + 2 + 8 * split_index
        amount = 2 + index // 8
        if index % 2:
            prefix = f"Subtract {amount} from {start}. The result is"
            value = start - amount
        else:
            prefix = f"There are {start} apples, then {amount} more are added. There are now"
            value = start + amount
        bank.append((f"{split}-math-{index}", prefix, f" {value}", f" {value + 1}"))
    random.Random(SEEDS[split]).shuffle(bank)
    # All groups get three times the sample size as a fixed pool. Transfer prompts
    # never appear elsewhere in the same split.
    sets, offset = {}, 0
    for group, size in GROUP_SIZES.items():
        pool = bank[offset:offset + 3 * size]
        sets[group] = tuple(rng.sample(pool, size))
        offset += 3 * size
    return sets


def score_groups(models, groups):
    scores = models.score([prompt for prompts in groups.values() for prompt in prompts], batch_size=5)
    result, offset = {}, 0
    for name, prompts in groups.items():
        result[name] = scores[offset:offset + len(prompts)]
        offset += len(prompts)
    return result


def shortlist(models, rng, probes):
    rows = {}
    for layer in range(len(models.layers())):
        norms = models.row_norms(layer).topk(8)
        keys = norms.indices.tolist()
        sizes = norms.values.tolist()
        rows[layer] = (keys, sizes, max(float(torch.quantile(norms.values[1:], 0.5)), 1e-8))
    by_gap = sorted(rows, key=lambda i: (-rows[i][1][0] / max(rows[i][1][1], 1e-8), i))
    leader, alternative, third = by_gap[:3]
    order = ((leader, 0, 3), (alternative, 0, 1), (third, 0, 1), (leader, 1, 1))
    activation = output_measurements(models, [(layer, rows[layer][0][rank]) for layer, rank, _ in order], probes)
    options = [{"action": "none"}]
    for layer, rank, count in order:
        indices, sizes, peer = rows[layer]
        row, size = indices[rank], sizes[rank]
        choices = sorted(DIVISORS, key=lambda div: (abs(math.log(max(size / div, 1e-8) / peer)), div))[:count]
        for div in choices:
            options.append({"action": "scale", "layer": layer, "row": row, "divisor": div,
                            "weight_l2": size, "weight_to_peer": size / peer, "projected_to_peer": size / div / peer,
                            "activation": activation[layer, row]})
    rng.shuffle(options)
    return options


@torch.no_grad()
def inject_fault(models, family, layer, rng, used):
    if family == "clean":
        return None, None, None
    tensor = rng.choice(("up_proj", "gate_proj")) if family == "outside_projection" else "down_proj"
    weight = getattr(models.layers()[layer].mlp, tensor).weight
    top = torch.linalg.vector_norm(weight, dim=1, dtype=torch.float32).topk(16).indices.tolist()
    candidate_rows = top[:8] if family == "amplification" else top
    candidate_rows = [row for row in candidate_rows if (layer, tensor, row) not in used]
    row = rng.choice(candidate_rows)
    used.add((layer, tensor, row))
    if family == "amplification":
        multiplier = rng.choice((4, 8, 16, 32, 64, 128))
    elif family == "attenuation":
        multiplier = rng.choice((0.5, 0.125, 0.03125, 0.0078125))
    else:
        multiplier = rng.choice((0.5, 2, 4, 8, 16))
    original = weight[row].detach().to("cpu", copy=True)
    weight[row].mul_(multiplier)
    if not bool(weight[row].isfinite().all()):
        weight[row].copy_(original)
        raise ValueError("Nonfinite fault values were rolled back.")
    return {"layer": layer, "tensor": tensor, "row": row, "factor": multiplier}, original, weight


def select_label(options, family):
    none = next(index for index, c in enumerate(options) if c["action"] == "none")
    base = options[none]["outcome"]
    initial = base["label"]["mean_absolute_margin_shift_from_clean"]
    guard_before = base["guard"]["mean_absolute_margin_shift_from_clean"]
    feasible = []
    for index, candidate in enumerate(options):
        if index == none:
            continue
        target = candidate["outcome"]["label"]
        guard = candidate["outcome"]["guard"]
        gains = initial - target["mean_absolute_margin_shift_from_clean"]
        collateral = guard["mean_absolute_margin_shift_from_clean"] - guard_before
        candidate["label_effect"] = {"clean_margin_error_reduced": gains, "added_guard_error": collateral}
        candidate["meets_repair_policy"] = bool(
            family != "clean"
            and gains >= max(MIN_GAIN, MIN_RECOVERY * initial)
            and target["two_choice_accuracy"] >= base["label"]["two_choice_accuracy"]
            and guard["two_choice_accuracy"] >= base["guard"]["two_choice_accuracy"]
            and collateral <= MAX_GUARD_DRIFT
        )
        if candidate["meets_repair_policy"]:
            feasible.append((gains, -collateral, -index))
    if feasible:
        return -max(feasible)[2], "repair"
    return none, "clean" if family == "clean" else "no_help"


def collect_varied_case(models, split, family, layer, case_index, rng, used):
    groups = prompt_groups(split, rng)
    clean = score_groups(models, groups)
    fault, original, matrix = inject_fault(models, family, layer, rng, used)
    try:
        damaged = score_groups(models, groups) if fault else clean
        options = shortlist(models, rng, groups["observed"])
        for candidate in options:
            if candidate["action"] == "none":
                scores = damaged
            else:
                l, row = candidate["layer"], candidate["row"]
                before = models.scale_row(l, row, 1 / candidate["divisor"])
                try:
                    edited = models.matrix(l)[row].detach().cpu().float()
                    delta = edited - before.float()
                    candidate["weight_delta"] = {"entries_changed": int(delta.count_nonzero()), "l2": float(delta.norm()),
                                                 "row_l2_before": float(before.float().norm()), "row_l2_after": float(edited.norm())}
                    scores = score_groups(models, groups)
                finally:
                    models.restore_row(l, row, before)
            candidate["scores"] = scores
            candidate["outcome"] = outcome_summary(clean, damaged, scores)
        label, label_kind = select_label(options, family)
        case = {"case_id": f"{split}-{case_index:02d}", "split": split, "family": family,
                "fault": fault, "label_kind": label_kind, "label": label, "candidates": options,
                "clean": clean, "damaged": damaged}
    finally:
        if fault:
            with torch.no_grad():
                matrix[fault["row"]].copy_(original)
                if not torch.equal(matrix[fault["row"]].cpu(), original):
                    raise RuntimeError("A planted fault did not restore exactly.")
    return case


def collect_varied(run_dir, model_root=MODEL_DIR):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = run_dir / "qwen_edit_cases.jsonl"
    info = fit_check()
    if dataset.exists():
        raise FileExistsError(dataset)
    started = perf_counter()
    used = set()
    labels = {}
    strict_no_gain = {}
    try:
        with GPUModels(model_root, controller=False) as models:
            torch.cuda.reset_peak_memory_stats()
            check_prompts = prompt_groups("test", random.Random(8456))
            reference = score_groups(models, check_prompts)
            for split, counts in FAMILIES.items():
                rng = random.Random(SEEDS[split])
                schedule = [family for family, count in counts.items() for _ in range(count)]
                rng.shuffle(schedule)
                labels[split] = Counter()
                strict_no_gain[split] = 0
                for index, family in enumerate(schedule):
                    layer = LAYERS[split][index % len(LAYERS[split])]
                    case = collect_varied_case(models, split, family, layer, index, rng, used)
                    with dataset.open("a") as ledger:
                        ledger.write(json.dumps(case, allow_nan=False) + "\n")
                    labels[split][case["label_kind"]] += 1
                    if case["label_kind"] == "no_help" and max(
                        c["label_effect"]["clean_margin_error_reduced"] for c in case["candidates"] if c["action"] != "none"
                    ) <= 0:
                        strict_no_gain[split] += 1
                    log_event(run_dir, "varied_case_collected", case=case["case_id"], family=family,
                              label_kind=case["label_kind"], fault=case["fault"])
            after = score_groups(models, check_prompts)
            if reference != after:
                raise RuntimeError("Qwen outputs drifted after restoring the temporary edits.")
            info["qwen_cuda_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except BaseException as error:
        log_event(run_dir, "collection_failed", error=repr(error))
        raise
    save_json(run_dir / "qwen_collection.json", {"utc": datetime.now(timezone.utc).isoformat(),
              "dataset_version": "varied-v2", "target": TARGET, "planned_cases": FAMILIES, "fault_layers": LAYERS,
              "label_counts": labels, "strict_no_gain": strict_no_gain, "memory": info,
              "eligibility_policy": {"minimum_label_gain": MIN_GAIN, "minimum_relative_recovery": MIN_RECOVERY,
                                     "maximum_added_guard_error": MAX_GUARD_DRIFT},
              "restored_outputs_match": True, "elapsed_seconds": round(perf_counter() - started, 2)})
    return dataset
