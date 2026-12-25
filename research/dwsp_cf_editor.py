"""A small gradient-fitted rank-one editor for Qwen's text MLPs."""

from contextlib import contextmanager
from statistics import mean

import torch
from torch.nn import functional as F

EDITOR_SPECS = ((14, "subject"), (18, "subject"), (20, "end"))
REWRITE_STEPS = 7


def encode_prompt(tokenizer, prefix, subject, completion=None):
    encoded = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
    prefix_ids = encoded.input_ids
    if not prefix_ids:
        raise ValueError("empty benchmark prefix")
    start = prefix.casefold().find(subject.casefold())
    if start < 0:
        subject_pos = len(prefix_ids) - 1
    else:
        end = start + len(subject)
        hits = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end and b > start]
        subject_pos = hits[-1] if hits else len(prefix_ids) - 1
    ids = prefix_ids
    if completion is not None:
        joined = tokenizer.encode(prefix + completion, add_special_tokens=False)
        if joined[:len(prefix_ids)] != prefix_ids or len(joined) <= len(prefix_ids):
            raise ValueError(f"Completion crosses the token boundary for {prefix!r}")
        ids = joined
    return {"input": torch.tensor([ids], device="cuda"), "subject": subject_pos, "end": len(prefix_ids) - 1,
            "prefix_length": len(prefix_ids)}


@torch.no_grad()
def capture_inputs(model, projection, examples):
    observed = []

    def capture(_module, args):
        observed.append(args[0][0].detach().float())

    hook = projection.register_forward_pre_hook(capture)
    try:
        for example in examples:
            model(input_ids=example["input"], use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    return observed


def edit_key(targets, guard):
    """Fit a unit gate on the chosen tokens and a small gate on guard tokens."""
    target = torch.stack(targets)
    magnitude = target.norm(dim=-1).median().clamp_min(1e-6)
    x = torch.cat([target, *guard]) / magnitude
    desired = torch.zeros(len(x), device=x.device)
    desired[:len(target)] = 1
    gram = x @ x.T
    gram.diagonal().add_(0.025)
    return x.T @ torch.linalg.solve(gram, desired) / magnitude


def optimize_edit(models, subject, rewrite_probes, guard_probes, layer, position):
    model = models.activate("target")
    projection = models.layers()[layer].mlp.down_proj
    tokenizer = models._tokenizer
    fitting = [encode_prompt(tokenizer, prefix, subject, new) for _,prefix,new,_ in rewrite_probes]
    guarding = [encode_prompt(tokenizer, prefix, subject) for _,prefix,_,_ in guard_probes]
    samples = capture_inputs(model, projection, [*fitting,*guarding])
    target = [row[example[position]] for row,example in zip(samples[:len(fitting)],fitting,strict=True)]
    guards = [row[-32:] for row in samples[len(fitting):]]
    key = edit_key(target, guards)
    with torch.no_grad():
        gates=[(row@key) for row in samples[:len(fitting)]]
        reference=float(projection(target[0].to(projection.weight.dtype)).float().norm())
    direction=torch.nn.Parameter(torch.zeros(projection.out_features,device=key.device))
    optimizer=torch.optim.Adam([direction],lr=0.09)
    maximum=max(8.0,min(24.0,reference * 2.0))
    losses=[]
    for _ in range(REWRITE_STEPS):
        optimizer.zero_grad(set_to_none=True)
        probe_losses=[]
        for example,gate in zip(fitting,gates,strict=True):
            start=example["prefix_length"]
            indices=torch.arange(start-1,example["input"].shape[1]-1,device=key.device)
            tokens=example["input"][0,start:]

            def add_shift(_module,_inputs,out):
                return out + (gate[None,:,None] * direction[None,None,:]).to(out.dtype)

            tap=projection.register_forward_hook(add_shift)
            try:
                logits=model(input_ids=example["input"],use_cache=False,logits_to_keep=indices).logits[0].float()
                loss=F.cross_entropy(logits,tokens)
                (loss/len(fitting)).backward()
                probe_losses.append(float(loss.detach()))
            finally:
                tap.remove()
        (0.002 * direction.square().mean()).backward()
        optimizer.step()
        with torch.no_grad():
            direction.mul_(torch.clamp(maximum/direction.norm().clamp_min(1e-6),max=1.0))
        losses.append(mean(probe_losses))
    if not bool(direction.isfinite().all()):
        raise ValueError("Edited direction became nonfinite")
    return {"key":key.detach(),"vector":direction.detach().clone(),"layer":layer,"position":position,
            "loss":losses,"key_norm":float(key.norm()),"direction_norm":float(direction.detach().norm()),
            "guard_gate_max":max((float((row@key).abs().max()) for row in guards),default=0.0)}


@contextmanager
def applied_edit(models, edit, strength):
    """Temporarily edit real BF16 weights and require exact rollback."""
    weight=models.matrix(edit["layer"])
    with torch.no_grad():
        before=weight.detach().clone()
        delta=torch.outer(edit["vector"] * strength,edit["key"])
        weight.add_(delta.to(weight.dtype))
        del delta
    try:
        with torch.no_grad():
            applied=weight.float()-before.float()
            if not bool(applied.isfinite().all()):
                raise ValueError("Nonfinite rank-one weights")
            norm=float(applied.norm())
            details={"matrix_shape":list(weight.shape),"entries_changed":int(applied.count_nonzero()),
                     "delta_l2":norm,"delta_max_abs":float(applied.abs().max()),
                     "relative_l2":norm/max(float(before.float().norm()),1e-8)}
            del applied
        yield details
    finally:
        with torch.no_grad():
            weight.copy_(before)
            bits=torch.int16 if weight.element_size()==2 else torch.int32
            if not torch.equal(weight.view(bits),before.view(bits)):
                raise RuntimeError("The edited layer failed exact weight restoration.")
