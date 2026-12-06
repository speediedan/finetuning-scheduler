# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""``expert_tp`` cases (#252): a mixture-of-experts module whose experts are stacked 3D weights, split by
:class:`~finetuning_scheduler.strategies.experts.ExpertTensorParallel` and compared with the same module whole, in
each layout transformers' experts decorator declares (the gate and up projections concatenated or interleaved in
``gate_up_proj``, the stacked weights transposed or not); and a small mixture-of-experts model trained through a
phase schedule, compared with a single-process run and resumed through DCP (pool cases, gloo or NCCL).

The toy experts module sets the decorator's layout flags itself, so these cases need no transformers; the kernel case
uses transformers' own decorator and ``grouped_mm`` kernel when the installed release has them.
"""
import itertools
import os
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import distribute_tensor, DTensor, Replicate, Shard

from finetuning_scheduler import TorchInterface, TuningScheduler
from finetuning_scheduler.core.checkpoint import BestCheckpoint
from finetuning_scheduler.core.exceptions import FTSConfigurationError
from finetuning_scheduler.strategies.experts import ExpertTensorParallel
from finetuning_scheduler.strategies.plan import parallelize_model, shard_model

EXPERTS, HIDDEN, INTERMEDIATE, TOKENS, TOP_K = 4, 16, 16, 10, 2
VOCAB, SEQ = 64, 8
PLAN = {r"experts$": {"style": "expert_tp"}}


def _plan(style: str) -> dict:
    return {r"experts$": {"style": style}}

LAYOUTS = list(itertools.product((True, False), (False, True)))  # (concatenated, transposed)
SCHEDULE = {
    0: {"params": [r"output.weight", r"norm.*"], "max_transition_epoch": 1},
    1: {"params": [r"experts\..*"], "max_transition_epoch": 2, "lr": 0.1},
    2: {"params": [r"router.weight", r"tok_embeddings.weight"], "lr": 0.1},
}


def _layout_name(concatenated: bool, transposed: bool) -> str:
    return f"{'concatenated' if concatenated else 'interleaved'}-{'transposed' if transposed else 'plain'}"


class ToyExperts(nn.Module):
    """Experts stored as transformers stores them, with the layout flags its experts decorator sets."""

    def __init__(self, concatenated: bool = True, transposed: bool = False, intermediate: int = INTERMEDIATE,
                 seed: int = 0, experts: int = EXPERTS, biases: bool = False, **flags: bool) -> None:
        super().__init__()
        self.has_gate, self.has_bias, self.is_concatenated, self.is_transposed = True, biases, concatenated, transposed
        for flag, value in flags.items():
            setattr(self, flag, value)
        self.num_experts = experts  # read by the forward, and by transformers' `grouped_mm` kernel
        self.act_fn = nn.SiLU()  # a child, as transformers' experts modules have
        gen = torch.Generator().manual_seed(seed)
        gate_up = (HIDDEN, 2 * intermediate) if transposed else (2 * intermediate, HIDDEN)
        down = (intermediate, HIDDEN) if transposed else (HIDDEN, intermediate)
        self.gate_up_proj = nn.Parameter(torch.randn(experts, *gate_up, generator=gen) / HIDDEN**0.5)
        self.down_proj = nn.Parameter(torch.randn(experts, *down, generator=gen) / intermediate**0.5)
        if biases:  # one bias row per expert, as transformers stores them
            self.gate_up_proj_bias = nn.Parameter(torch.randn(experts, 2 * intermediate, generator=gen) / 10)
            self.down_proj_bias = nn.Parameter(torch.randn(experts, HIDDEN, generator=gen) / 10)

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1) if self.is_concatenated else (gate_up[..., ::2], gate_up[..., 1::2])
        return self.act_fn(gate) * up

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        biased = self.has_bias and hasattr(self, "down_proj_bias")
        for expert in range(self.num_experts):
            token, slot = torch.where(top_k_index == expert)
            gate_up, down = self.gate_up_proj[expert], self.down_proj[expert]
            h = hidden_states[token] @ (gate_up if self.is_transposed else gate_up.T)
            h = self._apply_gate(h + self.gate_up_proj_bias[expert] if biased else h)
            h = h @ (down if self.is_transposed else down.T)
            h = h + self.down_proj_bias[expert] if biased else h
            out = out.index_add(0, token, h * top_k_weights[token, slot, None])
        return out


class NoWeightsExperts(ToyExperts):
    """A forward that takes no routing weights by that name."""

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,  # type: ignore[override]
                weights: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states, top_k_index, weights)


class Holder(nn.Module):
    def __init__(self, experts: nn.Module) -> None:
        super().__init__()
        self.router = nn.Linear(HIDDEN, EXPERTS, bias=False)
        self.experts = experts

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
        return self.experts(*args)


class ToyMoE(nn.Module):
    """Embedding, a top-$k$ router over the experts, a residual, a norm and the logits."""

    def __init__(self, seed: int, concatenated: bool = True, transposed: bool = False) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.tok_embeddings = nn.Embedding(VOCAB, HIDDEN)
        self.router = nn.Linear(HIDDEN, EXPERTS, bias=False)
        self.experts = ToyExperts(concatenated, transposed, seed=seed)
        self.norm = nn.LayerNorm(HIDDEN)
        self.output = nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.tok_embeddings(tokens)
        flat = h.reshape(-1, HIDDEN)
        weights, index = self.router(flat).softmax(-1).topk(TOP_K, dim=-1)
        h = h + self.experts(flat, index, weights).view_as(h)
        return self.output(self.norm(h))


def _routed(seed: int = 1) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(TOKENS, HIDDEN, generator=gen)
    index = torch.stack([torch.randperm(EXPERTS, generator=gen)[:TOP_K] for _ in range(TOKENS)])
    weights = torch.rand(TOKENS, TOP_K, generator=gen).softmax(-1)
    probe = torch.randn(TOKENS, HIDDEN, generator=gen)
    return hidden, index, weights, probe


def _full(t: torch.Tensor) -> torch.Tensor:
    return t.full_tensor() if isinstance(t, DTensor) else t


def _run(holder: Holder, routed: tuple, device: torch.device, place=lambda t: t) -> dict[str, torch.Tensor]:
    hidden, index, weights, probe = (t.to(device) for t in routed)
    x, w = place(hidden.clone()).requires_grad_(True), place(weights.clone()).requires_grad_(True)
    out = holder(x, place(index), w)
    (out * probe).sum().backward()
    grads = {f"{n}.grad": _full(p.grad).detach().cpu() for n, p in holder.experts.named_parameters()}
    return {"output": out.detach().cpu(), "hidden_grad": _full(x.grad).cpu(), "weights_grad": _full(w.grad).cpu(),
            **grads}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def layouts(ctx, swap_layout: bool = False, style: str = "expert_tp", biases: bool = False,
            roll_weights: bool = False) -> dict:
    """Per layout: the split module's output, its inputs' gradients and its weights' whole gradients, each as its
    largest distance from the whole module's relative to the whole module's largest magnitude; whether each split
    weight's ``full_tensor()`` is the whole weight, and its placement.

    ``swap_layout`` is ``expert_tp``'s positive control: the split reads the packed weight as though its layout were
    the other one, which must move the output. ``roll_weights`` is ``expert_parallel``'s: the split run pairs each
    token's routing weights with the wrong slots, the error a dispatch that returned results out of order would make,
    which must move the output too. ``biases`` gives every expert a bias row (``expert_parallel`` only).
    """
    record, check = {}, ExpertTensorParallel.check
    if swap_layout:
        ExpertTensorParallel.check = lambda self, *a, **k: (*check(self, *a, **k)[:2],  # type: ignore[method-assign]
                                                             not check(self, *a, **k)[2])
    try:
        for concatenated, transposed in LAYOUTS:
            placed = Holder(ToyExperts(concatenated, transposed, biases=biases)).to(ctx.device)
            whole = Holder(ToyExperts(concatenated, transposed, biases=biases)).to(ctx.device)
            parallelize_model(placed, ctx.mesh(), _plan(style))
            exact = {n: bool(torch.equal(_full(p).detach(), dict(whole.experts.named_parameters())[n].detach()))
                     for n, p in placed.experts.named_parameters()}
            placements = {n: repr(p.placements[0]) for n, p in placed.experts.named_parameters()
                          if isinstance(p, DTensor)}
            routed = _routed()
            moved = (*routed[:2], routed[2].roll(1, dims=-1), routed[3]) if roll_weights else routed
            split, ref = _run(placed, moved, ctx.device), _run(whole, routed, ctx.device)
            record[_layout_name(concatenated, transposed)] = {
                "rel": {n: _rel(v, ref[n]) for n, v in split.items()}, "exact": exact, "placements": placements}
    finally:
        ExpertTensorParallel.check = check  # type: ignore[method-assign]
    return record


def dtensor_inputs(ctx, style: str) -> dict:
    """Hidden states, expert indices and routing weights that arrive as ``DTensor``\\ s, replicated or split by
    token (as a style that keeps its output distributed passes them on): the module's output, every input's whole
    gradient and the weights' gradients, each as its distance from the whole module's on plain inputs."""
    record = {}
    for name, placement in {"replicated": Replicate(), "split": Shard(0)}.items():
        placed, whole = Holder(ToyExperts()).to(ctx.device), Holder(ToyExperts()).to(ctx.device)
        parallelize_model(placed, ctx.mesh(), _plan(style))
        split = _run(placed, _routed(), ctx.device, place=lambda t: distribute_tensor(t, ctx.mesh(), [placement]))
        ref = _run(whole, _routed(), ctx.device)
        record[name] = {n: _rel(v, ref[n]) for n, v in split.items()}
    return record


def source_rank(ctx) -> dict:
    """Ranks holding different weights: by default every rank ends with the mesh's rank 0's, as PyTorch's styles
    distribute them; with ``src_data_rank = None`` each keeps its own slice."""
    from torch.distributed.tensor.parallel import parallelize_module

    out = {}
    for src in (0, None):
        holder = Holder(ToyExperts(seed=ctx.rank)).to(ctx.device)  # a different module on each rank
        mine = {n: p.detach().clone() for n, p in holder.experts.named_parameters()}
        rank0 = {n: t.clone() for n, t in mine.items()}
        for t in rank0.values():
            torch.distributed.broadcast(t, src=0)
        parallelize_module(holder, ctx.mesh(), {"experts": ExpertTensorParallel()}, src_data_rank=src)
        if src == 0:
            out["rank0"] = all(torch.equal(_full(p).detach(), rank0[n]) for n, p in holder.experts.named_parameters())
        else:
            chunk = INTERMEDIATE // ctx.world_size
            own = torch.cat([mine["gate_up_proj"].narrow(1, s + ctx.rank * chunk, chunk) for s in (0, INTERMEDIATE)],
                            dim=1)
            out["own"] = bool(torch.equal(holder.experts.gate_up_proj.to_local(), own) and torch.equal(
                holder.experts.down_proj.to_local(), mine["down_proj"].narrow(2, ctx.rank * chunk, chunk)))
    return out


def meta(ctx, style: str = "expert_tp") -> dict:
    """A module on the meta device is split without communication, each rank's slices of the declared shapes."""
    with torch.device("meta"):
        holder = Holder(ToyExperts())
    parallelize_model(holder, ctx.mesh(), _plan(style))
    return {n: (tuple(p.shape), tuple(p.to_local().shape), p.device.type)
            for n, p in holder.experts.named_parameters()}


def _refused(ctx, holder: nn.Module, plan: dict) -> str:
    try:
        parallelize_model(holder, ctx.mesh(), plan)
    except FTSConfigurationError as err:
        return str(err)
    return "NOT REFUSED"


def refusals(ctx) -> dict:
    """What the style refuses, by name, and that a refusal leaves the model as it was."""
    def holder(cls=ToyExperts, **kw) -> Holder:
        return Holder(cls(**kw)).to(ctx.device)

    out = {
        "not_experts": _refused(ctx, holder(), {"router": {"style": "expert_tp"}}),
        "children": _refused(ctx, holder(), {r"experts.*": {"style": "expert_tp"}}),
        "bias": _refused(ctx, holder(has_bias=True), PLAN),
        "post_norm": _refused(ctx, holder(has_post_expert_norm=True), PLAN),
        "no_gate": _refused(ctx, holder(has_gate=False), PLAN),
        "indivisible": _refused(ctx, holder(intermediate=INTERMEDIATE + 1), PLAN),
        "inputs": _refused(ctx, holder(NoWeightsExperts), PLAN),
        "misdeclared": _refused(ctx, holder(is_transposed=True), PLAN),
        "option": _refused(ctx, holder(), {r"experts$": {"style": "expert_tp", "use_local_output": False}}),
    }
    mixed = holder(has_bias=True)
    out["mixed"] = _refused(ctx, mixed, {"router": {"style": "colwise"}, **PLAN})
    out["untouched"] = not any(isinstance(p, DTensor) for p in mixed.parameters())
    return out


def kernels(ctx, style: str = "expert_tp") -> dict:
    """Transformers' own experts decorator and kernels, where the installed release has them: the module's eager
    forward and ``grouped_mm``, split and whole, per layout."""
    try:
        from transformers.integrations.moe import use_experts_implementation
    except ImportError:
        return {"skipped": "transformers has no experts decorator"}
    from types import SimpleNamespace

    record = {}
    for (concatenated, transposed), kernel in itertools.product(LAYOUTS, ("eager", "grouped_mm")):

        @use_experts_implementation(is_concatenated=concatenated, is_transposed=transposed)
        class Experts(ToyExperts):
            def __init__(self, config: SimpleNamespace) -> None:
                super().__init__(concatenated, transposed)

        config = SimpleNamespace(_experts_implementation=kernel)
        placed, whole = Holder(Experts(config)).to(ctx.device), Holder(Experts(config)).to(ctx.device)
        parallelize_model(placed, ctx.mesh(), _plan(style))
        routed = _routed()
        try:
            split, ref = _run(placed, routed, ctx.device), _run(whole, routed, ctx.device)
        except (RuntimeError, NotImplementedError) as err:  # a kernel this device does not run, split or whole
            record[f"{_layout_name(concatenated, transposed)}-{kernel}"] = {"error": type(err).__name__}
            continue
        record[f"{_layout_name(concatenated, transposed)}-{kernel}"] = {n: _rel(v, ref[n]) for n, v in split.items()}
    return record


def _data(epochs: int, steps: int, batch: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed + 1)
    return torch.randint(0, VOCAB, (epochs, steps, batch, SEQ + 1), generator=gen)


def _tuning_scheduler(model: nn.Module, ckpt_dir: str | None) -> TuningScheduler:
    checkpoint = BestCheckpoint(ckpt_dir, "val_loss") if ckpt_dir else None
    fts = TuningScheduler(model, SCHEDULE, optimizer=partial(torch.optim.SGD, lr=0.1), transition=None,
                          interface=TorchInterface(model), checkpoint=checkpoint, restore_best=bool(ckpt_dir))
    fts.setup()
    return fts


def _params(model: nn.Module) -> dict:
    return {n: _full(p).detach().float().cpu().flatten().tolist() for n, p in model.named_parameters()}


def _train(fts: TuningScheduler, model: nn.Module, data: torch.Tensor, device: torch.device, epochs: int,
           val: list | None, path: list | None = None, losses: list | None = None) -> list:
    path = list(path or [])
    for epoch in fts.epochs(epochs):
        path.append((epoch, fts.curr_depth, sorted(n for n, p in model.named_parameters() if p.requires_grad)))
        for step in range(data.shape[1]):
            tokens = data[epoch, step].to(device)
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens[:, 1:].reshape(-1))
            loss.backward()
            if losses is not None:
                losses.append(float(loss))
            fts.optimizer.step()
            fts.optimizer.zero_grad()
        fts.epoch_end({"val_loss": val[epoch]} if val else None)
    return path


def _planned_moe(ctx, seed: int, concatenated: bool, transposed: bool, style: str = "expert_tp") -> nn.Module:
    return parallelize_model(ToyMoE(seed, concatenated, transposed).to(ctx.device), ctx.mesh(), _plan(style))


def with_data_parallelism(ctx, style: str) -> dict[str, int]:
    """Compare both mesh axes against the same model trained on the combined batch."""
    mesh = ctx.mesh((2, 2), ("data_parallel", "experts"))
    model = ToyMoE(seed=112).to(ctx.device)
    reference = ToyMoE(seed=112).to(ctx.device)
    parallelize_model(model, mesh["experts"], _plan(style))
    shard_model(model, mesh["data_parallel"], {"experts": {}})
    shards = {name: param.numel() // param.to_local().numel() for name, param in model.experts.named_parameters()}

    # Distinct inputs on each replica make the expected gradients depend on the data-parallel reduction.
    tokens = torch.tensor([[[1, 2, 3], [3, 4, 5]], [[6, 7, 8], [8, 9, 10]]], device=ctx.device)
    replica = mesh.get_local_rank("data_parallel")
    actual = model(tokens[replica])
    expected = reference(tokens.flatten(0, 1)).unflatten(0, tokens.shape[:2])
    torch.testing.assert_close(actual, expected[replica])
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(_full(param.grad), reference.get_parameter(name).grad,
                                   msg=lambda failure: f"{name}: {failure}")
    return shards


def scheduled(ctx, concatenated: bool = True, transposed: bool = False, epochs: int = 3, steps: int = 2,
              batch: int = 4, seed: int = 7, ckpt_dir: str | None = None, val: list | None = None,
              style: str = "expert_tp") -> dict:
    """The toy model with its experts split, trained through the schedule; each rank sees the whole batch."""
    model = _planned_moe(ctx, seed, concatenated, transposed, style)
    fts, losses = _tuning_scheduler(model, ckpt_dir), []
    path = _train(fts, model, _data(epochs, steps, batch, seed), ctx.device, epochs, val, losses=losses)
    return {"path": path, "params": _params(model), "restored": fts.restored_count, "losses": losses,
            "split": sorted(n for n, p in model.named_parameters() if isinstance(p, DTensor))}


def reference(concatenated: bool = True, transposed: bool = False, epochs: int = 3, steps: int = 2, batch: int = 4,
              seed: int = 7, ckpt_dir: str | None = None, val: list | None = None) -> dict:
    """The single-process run :func:`scheduled` is compared against."""
    model = ToyMoE(seed, concatenated, transposed)
    fts, losses = _tuning_scheduler(model, ckpt_dir), []
    path = _train(fts, model, _data(epochs, steps, batch, seed), torch.device("cpu"), epochs, val, losses=losses)
    return {"path": path, "params": _params(model), "restored": fts.restored_count, "losses": losses}


def scheduled_resume(ctx, ckpt_dir: str, concatenated: bool = True, transposed: bool = False, epochs: int = 3,
                     split: int = 2, steps: int = 2, batch: int = 4, seed: int = 7, val: list | None = None,
                     style: str = "expert_tp") -> dict:
    """Train ``split`` epochs, save through DCP, load into a fresh split model and tuning scheduler, and finish."""
    data = _data(epochs, steps, batch, seed)
    first_model = _planned_moe(ctx, seed, concatenated, transposed, style)
    first = _tuning_scheduler(first_model, os.path.join(ckpt_dir, "best"))
    path = _train(first, first_model, data, ctx.device, split, val)
    saved = first.save(os.path.join(ckpt_dir, "resume"))
    saved_params = _params(first_model)
    model = _planned_moe(ctx, seed + 100, concatenated, transposed, style)  # other weights: the load overwrites
    fts = _tuning_scheduler(model, os.path.join(ckpt_dir, "best"))
    fts.load(saved)
    path = _train(fts, model, data, ctx.device, epochs, val, path=path)
    return {"path": path, "params": _params(model), "saved_is_dir": os.path.isdir(saved), "saved_params": saved_params}


def load_whole(path: str, concatenated: bool = True, transposed: bool = False) -> dict:
    """The model state a :func:`scheduled_resume` checkpoint holds, loaded through DCP into a whole model in this
    (non-distributed) process."""
    import torch.distributed.checkpoint as dcp

    model = ToyMoE(0, concatenated, transposed)
    state = {"model": model.state_dict()}
    dcp.load(state, checkpoint_id=path)
    model.load_state_dict(state["model"])
    return _params(model)


class NoIndexExperts(ToyExperts):
    """A forward that takes the experts' indices by another name."""

    def forward(self, hidden_states: torch.Tensor, index: torch.Tensor,  # type: ignore[override]
                top_k_weights: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states, index, top_k_weights)


class SharedScaleExperts(ToyExperts):
    """A parameter shared by every expert, which a split along the expert dimension cannot hold."""

    def __init__(self, **kw: object) -> None:
        super().__init__(**kw)  # type: ignore[arg-type]
        self.scale = nn.Parameter(torch.ones(HIDDEN))


def routing_edges(ctx) -> dict:
    """``expert_parallel`` where the exchange is uneven: every token routed to the first rank's experts (the other
    rank receives none), and a single token (the first rank holds no rows).

    Per case, the split module's distance from the whole module (output, inputs' and weights' gradients), and whether
    each expert no token reached has a zero gradient, split and whole.
    """
    record = {}
    local = EXPERTS // ctx.world_size
    hidden, index, weights, probe = _routed()
    cases = {"one_rank_experts": (hidden, index % local, weights, probe),
             "one_token": (hidden[:1], index[:1], weights[:1], probe[:1])}
    for name, routed in cases.items():
        placed = Holder(ToyExperts(biases=True)).to(ctx.device)
        whole = Holder(ToyExperts(biases=True)).to(ctx.device)
        parallelize_model(placed, ctx.mesh(), _plan("expert_parallel"))
        split, ref = _run(placed, routed, ctx.device), _run(whole, routed, ctx.device)
        unused = sorted(set(range(EXPERTS)) - set(routed[1].flatten().tolist()))
        record[name] = {
            "rel": {n: _rel(v, ref[n]) if ref[n].abs().max() > 0 else float((v - ref[n]).abs().max())
                    for n, v in split.items()},
            "unused": unused,
            "unused_zero": all(float(split["down_proj.grad"][e].abs().max()) == 0.0
                               and float(ref["down_proj.grad"][e].abs().max()) == 0.0 for e in unused),
        }
    return record


def ep_refusals(ctx) -> dict:
    """What ``expert_parallel`` refuses, by name, and that a refusal leaves the model as it was."""
    plan = _plan("expert_parallel")

    def holder(cls=ToyExperts, **kw) -> Holder:
        return Holder(cls(**kw)).to(ctx.device)

    none = holder()
    none.experts.num_experts = None
    out = {
        "not_experts": _refused(ctx, holder(), {"router": {"style": "expert_parallel"}}),
        "children": _refused(ctx, holder(), {r"experts.*": {"style": "expert_parallel"}}),
        "inputs": _refused(ctx, holder(NoIndexExperts), plan),
        "num_experts": _refused(ctx, none, plan),
        "shared": _refused(ctx, holder(SharedScaleExperts), plan),
        "indivisible": _refused(ctx, holder(experts=EXPERTS - 1), plan),
        "option": _refused(ctx, holder(), {r"experts$": {"style": "expert_parallel", "use_local_output": False}}),
    }
    mixed = holder(SharedScaleExperts)
    out["mixed"] = _refused(ctx, mixed, {"router": {"style": "colwise"}, **plan})
    out["untouched"] = not any(isinstance(p, DTensor) for p in mixed.parameters())
    return out
