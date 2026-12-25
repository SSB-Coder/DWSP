"""Pinned model loading and the GPU/tensor interface for the weight-edit pilot."""

import gc
import os
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("DWSP_MODEL_DIR", str(Path.home() / "Models")))
os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from dwsp_omni import CONTROLLER, start_omni

TARGET = {
    "repo": "Qwen/Qwen3.5-2B-Base",
    "revision": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "directory": "Qwen3.5-2B-Base",
}


def largest_entry_changes(before, after, delta, limit=8):
    """Return the actual rounded weight values at the most changed coordinates."""
    magnitudes, positions = delta.flatten().abs().topk(min(limit, delta.numel()))
    original, updated = before.flatten(), after.flatten()
    entries = []
    for magnitude, flat_index in zip(magnitudes.tolist(), positions.tolist(), strict=True):
        if magnitude == 0:
            break
        index = list(divmod(flat_index, delta.shape[1])) if delta.ndim == 2 else [flat_index]
        a, b = float(original[flat_index]), float(updated[flat_index])
        entries.append({"index": index, "before": a, "after": b, "delta": b - a})
    return entries


def cuda_details():
    if not torch.cuda.is_available():
        raise RuntimeError("The pilot requires a CUDA GPU visible to this Jupyter kernel.")
    free, total = torch.cuda.mem_get_info()
    return {
        "name": torch.cuda.get_device_name(),
        "free_mib": free // (1024**2),
        "total_mib": total // (1024**2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
    }


class GPUModels:
    """Keep the target and small controller on the GPU without CPU checkpoint copies."""

    def __init__(self, root=MODEL_DIR, *, controller=True):
        self.details = cuda_details()
        self.dtype = torch.bfloat16 if self.details["native_bf16"] else torch.float16
        self.root = Path(root)
        self.target_path = self.root / TARGET["directory"]
        self._model = None
        self._tokenizer = None
        self._choose = None
        self._controller_context = None
        self.use_controller = controller
        self.controller_details = None
        if not (self.target_path / "config.json").is_file() or not any(self.target_path.glob("*.safetensors")):
            raise FileNotFoundError(f"Incomplete pinned checkpoint: {self.target_path}")

    def __enter__(self):
        if not self.use_controller:
            return self
        checkpoint = self.root / CONTROLLER["directory"] / CONTROLLER["filename"]
        context = start_omni(checkpoint, self.details["name"], PROJECT_DIR / ".cache")
        self._choose, self.controller_details = context.__enter__()
        self._controller_context = context
        return self

    def __exit__(self, *exception):
        try:
            self._model = None
            self._tokenizer = None
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            if self._controller_context is not None:
                self._controller_context.__exit__(*exception)

    def activate(self, role):
        if role != "target":
            raise ValueError(f"Unexpected CUDA model role: {role}")
        if self._model is None:
            free, _ = torch.cuda.mem_get_info()
            checkpoint_size = sum(file.stat().st_size for file in self.target_path.glob("*.safetensors"))
            if free < checkpoint_size + 192 * 1024**2:
                raise RuntimeError(f"Available VRAM is {free // 1024**2} MiB. "
                                   "Qwen requires additional GPU memory for its weights and scoring.")
            self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.target_path, dtype=self.dtype, device_map={"": "cuda:0"},
                local_files_only=True, use_safetensors=True,
            ).eval().requires_grad_(False)
            self._tokenizer = AutoTokenizer.from_pretrained(self.target_path, local_files_only=True)
        return self._model

    def choose(self, state, instruction, options):
        request = {"edit": {"type": "choice", "instructions": instruction, "criteria": options}}
        return request, self._choose(state, request)

    def layers(self):
        return self.activate("target").model.language_model.layers

    def matrix(self, layer):
        return self.layers()[layer].mlp.down_proj.weight

    @torch.no_grad()
    def row_norms(self, layer):
        return torch.linalg.vector_norm(self.matrix(layer), dim=1, dtype=torch.float32).cpu()

    @torch.no_grad()
    def scale_row(self, layer, row, factor):
        weights = self.matrix(layer)
        saved = weights[row].detach().to("cpu", copy=True)
        weights[row].mul_(factor)
        if not bool(torch.isfinite(weights[row]).all()):
            weights[row].copy_(saved)
            raise ValueError("Nonfinite weight update was restored.")
        return saved

    @torch.no_grad()
    def restore_row(self, layer, row, saved):
        weights = self.matrix(layer)
        weights[row].copy_(saved)
        if not torch.equal(weights[row].cpu(), saved):
            raise RuntimeError("The original tensor row failed to restore exactly.")

    @torch.no_grad()
    def next_token_log_probs(self, prefixes):
        model = self.activate("target")
        scores = []
        for prefix in prefixes:
            ids = self._tokenizer(prefix, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            scores.append(logits.log_softmax(dim=-1).cpu())
        return scores

    def distinct_first_tokens(self, expected, foil):
        self.activate("target")
        return self._completion_token(expected) != self._completion_token(foil)

    def _completion_token(self, text):
        return self._tokenizer.encode(text, add_special_tokens=False)[0]

    @torch.no_grad()
    def apply_rank_one(self, layer, prefix, subject, expected, foil, key_position, direction, gain):
        """Build and apply the selected rank-one delta from this case's own activations."""
        model = self.activate("target")
        block = self.layers()[layer]
        projection = block.mlp.down_proj
        encoding = self._tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True,
                                   return_tensors="pt")
        index = -1
        if key_position == "subject":
            start = prefix.index(subject)
            stop = start + len(subject)
            index = max(i for i, (a, b) in enumerate(encoding.offset_mapping[0].tolist())
                        if a < stop and b > start)
        observed = {}

        def capture_key(_, args):
            observed["key"] = args[0][0, index].float().clone()

        def capture_residual(_, args, kwargs):
            residual = args[0] if args else kwargs["hidden_states"]
            observed["residual_norm"] = residual[0, index].float().norm()

        taps = (projection.register_forward_pre_hook(capture_key),
                block.register_forward_pre_hook(capture_residual, with_kwargs=True))
        try:
            model(input_ids=encoding.input_ids.to("cuda"), use_cache=False, logits_to_keep=1)
        finally:
            for tap in taps:
                tap.remove()

        readout = model.get_output_embeddings().weight
        vector = readout[self._completion_token(expected)].float()
        if direction == "contrast":
            vector = vector - readout[self._completion_token(foil)].float()
        key = observed["key"]
        output_shift = vector / vector.norm().clamp_min(1e-8) * (gain * observed["residual_norm"])
        delta = torch.outer(output_shift, key / key.square().sum().clamp_min(1e-8))
        weights = projection.weight
        before = weights.detach().to("cpu", copy=True)
        weights.add_(delta.to(weights.dtype))
        if not bool(weights.isfinite().all()):
            weights.copy_(before)
            raise ValueError("Nonfinite rank-one update was restored.")
        after = weights.detach().cpu().float()
        applied = after - before.float()
        return before, {"shape": list(weights.shape), "requested_rank": 1,
                        "changed_entries": int(applied.count_nonzero()), "entries": weights.numel(),
                        "delta_l2": float(applied.norm()), "delta_max_abs": float(applied.abs().max()),
                        "relative_delta_l2": float(applied.norm() / before.float().norm().clamp_min(1e-8)),
                        "largest_entry_changes": largest_entry_changes(before, after, applied)}

    @torch.no_grad()
    def restore_matrix(self, layer, saved):
        weights = self.matrix(layer)
        weights.copy_(saved)
        if not torch.equal(weights.cpu(), saved):
            raise RuntimeError("The benchmark tensor failed to restore exactly.")

    @torch.no_grad()
    def score(self, cases, *, batch_size=1):
        """Score both completions using mean conditional token log probability."""
        model = self.activate("target")
        tokenizer = self._tokenizer
        output = []
        for offset in range(0, len(cases), batch_size):
            batch = cases[offset:offset + batch_size]
            sequences, prefix_lengths = [], []
            for _, prefix, expected, foil in batch:
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
                for completion in (expected, foil):
                    joined = tokenizer.encode(prefix + completion, add_special_tokens=False)
                    if joined[:len(prefix_ids)] != prefix_ids or len(joined) == len(prefix_ids):
                        raise ValueError(f"Completion changes the prefix token boundary: {prefix!r}")
                    sequences.append(joined)
                    prefix_lengths.append(len(prefix_ids))
            width = max(map(len, sequences))
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            ids = torch.tensor([row + [pad] * (width - len(row)) for row in sequences], device="cuda")
            mask = torch.arange(width, device="cuda")[None, :] < torch.tensor(
                [len(row) for row in sequences], device="cuda"
            )[:, None]
            logits = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).logits
            scores, top_ids = [], []
            for i, (sequence, start) in enumerate(zip(sequences, prefix_lengths, strict=True)):
                rows = logits[i, start - 1:len(sequence) - 1].float()
                tokens = ids[i, start:len(sequence)]
                log_probs = rows.log_softmax(dim=-1).gather(1, tokens[:, None])
                scores.append(float(log_probs.mean()))
                top_ids.append(int(rows[0].argmax()))
            for i, (case_id, prefix, expected, foil) in enumerate(batch):
                positive, negative = scores[2 * i:2 * i + 2]
                output.append({
                    "case": case_id, "prefix": prefix, "expected": expected, "foil": foil,
                    "expected_logp": positive, "foil_logp": negative,
                    "margin": positive - negative, "correct": positive > negative,
                    "top_next_token": tokenizer.decode([top_ids[2 * i]]),
                })
        return output
