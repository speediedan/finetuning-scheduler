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
r"""
Fine-Tuning Scheduler Expert Parallel Styles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Parallel styles for mixture-of-experts modules that store their experts as stacked 3D parameters of one module, as
transformers' experts decorator (``use_experts_implementation``) declares them: ``gate_up_proj`` of shape
$(E, 2I, d)$ and ``down_proj`` of shape $(E, d, I)$, or each transposed, for $E$ experts of intermediate dimension $I$.
PyTorch's ``ColwiseParallel`` and ``RowwiseParallel`` split only ``nn.Linear`` and ``nn.Embedding`` modules, so a
tensor-parallel plan cannot otherwise split these weights, although on such models they hold most of each layer.

A plan names :class:`ExpertTensorParallel` as ``{style: expert_tp}`` (:func:`~finetuning_scheduler.strategies.plan.
parallelize_model`). Key it with a trailing ``$`` when the key is a regular expression: an experts module has
children (its activation) that the expression would also select.

.. warning:: This is an experimental API and may change in a future release.
"""
import functools
import inspect
from typing import Any, cast

import torch
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor, Partial, Replicate, Shard
from torch.distributed.tensor.parallel import ParallelStyle

from finetuning_scheduler.core.exceptions import FTSConfigurationError

__all__ = ["ExpertTensorParallel"]

# the forward arguments the style makes whole on every rank: the tokens' hidden states and their routing weights
_EXPERT_INPUTS = ("hidden_states", "top_k_weights")
# the layout flags transformers' experts decorator sets on the module
_EXPERT_LAYOUT = ("has_gate", "has_bias", "is_transposed", "is_concatenated")
# layouts the style cannot split, by the flag that declares them; `has_post_expert_norm` is set only by transformers
# releases that offer such a norm, so a module without the flag has none
_EXPERT_UNSPLITTABLE = {
    "has_bias": "a bias, which the summed output would add once per rank",
    "has_post_expert_norm": "a norm after each expert, which reads the whole of that expert's output",
}


class _SumInputGradient(torch.autograd.Function):
    """The identity forward, and a backward that sums the input's gradient across ranks: each rank's gradient
    covers only the slice of every expert that rank computes."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        total = grads[0].contiguous().clone()
        torch.distributed.all_reduce(total, group=ctx.group)
        return total, None


class _SumOutput(torch.autograd.Function):
    """A forward that sums the ranks' partial outputs, and the identity backward: the summed output's gradient is
    the same on every rank."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, group: Any) -> torch.Tensor:
        total = x.contiguous().clone()
        torch.distributed.all_reduce(total, group=group)
        return total

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grads[0], None


class ExpertTensorParallel(ParallelStyle):
    """Expert tensor parallelism for a mixture-of-experts module whose experts are stacked 3D weights: each rank
    holds the same slice of every expert's intermediate dimension, computes its part of every routed token's
    output, and one all-reduce at the module's output makes the output whole. This is transformers'
    ``moe_tp_experts``.

    The module's inputs (the hidden states and the routing weights) are whole on every rank and their gradients are
    summed across ranks, so everything outside the module (attention, the router) stays whole and trains as it would
    in one process. ``gate_up_proj`` packs the gate and up projections; each rank holds its slice of both, in the
    layout the module declares (``is_concatenated``, ``is_transposed``), so the module's own gating separates them as
    it would the whole weight, and the parameter's ``full_tensor()`` is the packed weight. A concatenated
    ``[gate; up]`` is a ``_StridedShard`` with two sections, an interleaved one a contiguous ``Shard``.

    The module's forward runs on this rank's slices as plain tensors, so any implementation of it (an eager loop, or
    transformers' ``grouped_mm`` kernel) works unchanged. As for PyTorch's styles, the weights are distributed from
    the mesh rank ``src_data_rank`` (0 by default), or, with ``src_data_rank = None``, each rank keeps its own slice
    of the weights it already holds; a module on the meta device is split without communication.
    """

    def check(self, module: nn.Module, world_size: int, name: str | None = None) -> tuple[int, int, bool]:
        """The dimension of ``gate_up_proj`` that holds the gate and up projections, the dimension of ``down_proj``
        that reads them, and whether the two are concatenated (rather than interleaved).

        Args:
            module: The experts module.
            world_size: The number of ranks that split it.
            name: The module's name, for messages.

        Raises:
            FTSConfigurationError: If the module does not declare its layout as transformers' experts decorator does
                (``use_experts_implementation``), with stacked ``gate_up_proj`` and ``down_proj`` weights and a
                forward that takes ``hidden_states`` and ``top_k_weights``; declares biases, a norm after each expert or
                no gate; or has an intermediate dimension ``world_size`` ranks cannot split evenly.
        """
        where = f"`tp_plan` gives '{name or type(module).__name__}' ({type(module).__name__}) the style 'expert_tp'"
        params = dict(module.named_parameters(recurse=False))
        if any(not hasattr(module, f) for f in _EXPERT_LAYOUT) or not {"gate_up_proj", "down_proj"} <= set(params):
            raise FTSConfigurationError(
                f"{where}, which splits only an experts module that stores its experts as stacked `gate_up_proj` and "
                "`down_proj` weights and declares their layout as transformers' experts decorator does "
                f"({', '.join(f'`{f}`' for f in _EXPERT_LAYOUT)}). Leave it out of the plan, and end a regular "
                "expression key with `$` so that it does not also select the experts module's children."
            )
        accepted = set(inspect.signature(module.forward).parameters)
        if missing := [n for n in _EXPERT_INPUTS if n not in accepted]:
            raise FTSConfigurationError(
                f"{where}, which makes its inputs {' and '.join(_EXPERT_INPUTS)} whole on every rank, but its forward "
                f"takes no {' or '.join(missing)}. Leave it out of the plan."
            )
        declared = [why for flag, why in _EXPERT_UNSPLITTABLE.items() if getattr(module, flag, False)]
        declared += [] if module.has_gate else ["no gate, so it holds no packed `gate_up_proj` to split"]
        if declared:
            raise FTSConfigurationError(
                f"{where}, but the module declares {'; '.join(declared)}. The style does not split such experts: "
                "leave the module out of the plan."
            )
        out_dim, in_dim = (2, 1) if module.is_transposed else (1, 2)
        gate_up, down = params["gate_up_proj"], params["down_proj"]
        if gate_up.dim() != 3 or down.dim() != 3 or gate_up.shape[out_dim] != 2 * down.shape[in_dim]:
            raise FTSConfigurationError(
                f"{where}, but its `gate_up_proj` {tuple(gate_up.shape)} and `down_proj` {tuple(down.shape)} are not "
                f"stacked expert weights of the layout it declares (`is_transposed={module.is_transposed}`)."
            )
        if down.shape[in_dim] % world_size:
            raise FTSConfigurationError(
                f"{where}, but its experts' intermediate dimension ({down.shape[in_dim]}) is not divisible by the "
                f"{world_size} ranks. Use a tensor-parallel mesh whose size divides it, or leave the module out of the "
                "plan."
            )
        return out_dim, in_dim, bool(module.is_concatenated)

    def _apply(self, module: nn.Module, device_mesh: Any) -> nn.Module:
        """Replace the module's expert weights with ``DTensor``\\ s split over ``device_mesh`` and its forward with
        one that runs the module on this rank's slices and sums its output across ranks."""
        from torch.distributed.tensor.placement_types import _StridedShard

        out_dim, in_dim, concatenated = self.check(module, device_mesh.size())
        # [gate; up]: this rank's slice of each, so two strided sections; [gate_0, up_0, gate_1, up_1, ...]: a
        # contiguous slice keeps each pair together
        packed = _StridedShard(out_dim, split_factor=2) if concatenated else Shard(out_dim)
        for attr, placement in (("gate_up_proj", packed), ("down_proj", Shard(in_dim))):
            whole = cast(nn.Parameter, getattr(module, attr))
            split = distribute_tensor(whole.data, device_mesh, [placement], src_data_rank=self.src_data_rank)
            setattr(module, attr, nn.Parameter(split, requires_grad=whole.requires_grad))
        self._install_forward(module, device_mesh.get_group())
        return module

    @staticmethod
    def _install_forward(module: nn.Module, group: Any) -> None:
        original = module.forward
        signature = inspect.signature(original)

        def whole(x: Any) -> Any:
            if isinstance(x, DTensor):  # its gradient is each rank's partial one, which the DTensor sums
                return x.redistribute(placements=[Replicate()]).to_local(grad_placements=[Partial()])
            return _SumInputGradient.apply(x, group) if isinstance(x, torch.Tensor) else x

        @functools.wraps(original)
        def forward(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            for n in _EXPERT_INPUTS:
                if n in bound.arguments:
                    bound.arguments[n] = whole(bound.arguments[n])
            params: dict[str, Any] = module._parameters
            split = {n: params[n] for n in ("gate_up_proj", "down_proj")}
            # local tensors stand in for the parameters for the call; `to_local` passes their gradients back
            params.update({n: p.to_local() for n, p in split.items()})
            try:
                output = original(*bound.args, **bound.kwargs)
            finally:
                params.update(split)
            return _SumOutput.apply(output, group)

        module.forward = forward
