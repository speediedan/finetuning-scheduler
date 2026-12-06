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
"""The ``expert_parallel`` parallel style (#252) on two ranks: whole experts split along the expert dimension, each
routed token sent to the rank holding its expert and computing what the whole module computes, in each layout and
with per-expert biases; the uneven exchanges (a rank that receives nothing, a rank that holds no tokens); the meta
device; the refusals; transformers' kernels; and a phase schedule trained, restored and resumed over split
experts."""
import pytest

from tests.dist_cases import fts_expert_tp as ep
from tests.helpers.dist_pool import assert_ranks_agree, dist_pool_fixture
from tests.helpers.runif import RunIf

gloo_pool = dist_pool_fixture(world_size=2, backend="gloo")
GLOO = RunIf(skip_windows=True, skip_mac_os=True)
VAL = [1.0, 0.8, 0.9]  # the epoch-1 boundary restores epoch 0's best, the epoch-2 boundary epoch 1's
TOL = 1e-5
STYLE = "expert_parallel"


def _close(a: dict, b: dict, tol: float) -> bool:
    return a.keys() == b.keys() and all(
        max(abs(u - v) for u, v in zip(a[k], b[k])) <= tol * (1 + max(abs(v) for v in b[k])) for k in a)


@GLOO
@pytest.mark.parametrize("biases", (False, True), ids=("no-bias", "bias"))
def test_split_experts_compute_what_the_whole_module_computes(gloo_pool, biases):
    """In every layout, with and without per-expert biases, every parameter is split along the expert dimension
    (``full_tensor()`` is the whole parameter), and the split module's output, its inputs' gradients and its
    parameters' gradients match the whole module's."""
    record = assert_ranks_agree(gloo_pool.run(ep.layouts, style=STYLE, biases=biases))
    assert set(record) == {ep._layout_name(c, t) for c, t in ep.LAYOUTS}
    for name, case in record.items():
        assert all(case["exact"].values()), (name, case["exact"])
        assert max(case["rel"].values()) <= TOL, (name, case["rel"])
        expected = {"gate_up_proj", "down_proj"} | ({"gate_up_proj_bias", "down_proj_bias"} if biases else set())
        assert set(case["placements"]) == expected
        assert all(p == "Shard(dim=0)" for p in case["placements"].values()), (name, case["placements"])


@GLOO
def test_misplaced_routing_weights_move_the_output(gloo_pool):
    """The positive control: the split run pairs each token's routing weights with the wrong slots, the error a
    dispatch returning results out of order would make, so the comparison above can fail."""
    record = assert_ranks_agree(gloo_pool.run(ep.layouts, style=STYLE, roll_weights=True))
    for name, case in record.items():
        assert case["rel"]["output"] > 1e-2, (name, case["rel"])


@GLOO
def test_uneven_exchanges(gloo_pool):
    """Every token routed to one rank's experts (the other rank receives none), and fewer tokens than ranks (a rank
    holds none): the split module still matches the whole one, and an expert no token reached has no gradient."""
    record = assert_ranks_agree(gloo_pool.run(ep.routing_edges))
    assert set(record) == {"one_rank_experts", "one_token"}
    for name, case in record.items():
        assert max(case["rel"].values()) <= TOL, (name, case["rel"])
        assert case["unused"] and case["unused_zero"], (name, case)


@GLOO
def test_a_meta_module_is_split_without_communication(gloo_pool):
    shapes = assert_ranks_agree(gloo_pool.run(ep.meta, style=STYLE))
    half = ep.EXPERTS // 2
    assert shapes == {"gate_up_proj": ((ep.EXPERTS, 2 * ep.INTERMEDIATE, ep.HIDDEN),
                                       (half, 2 * ep.INTERMEDIATE, ep.HIDDEN), "meta"),
                      "down_proj": ((ep.EXPERTS, ep.HIDDEN, ep.INTERMEDIATE), (half, ep.HIDDEN, ep.INTERMEDIATE),
                                    "meta")}


@GLOO
def test_refusals_name_what_was_met_and_leave_the_model_whole(gloo_pool):
    out = assert_ranks_agree(gloo_pool.run(ep.ep_refusals))
    expected = {
        "not_experts": "'router' (Linear) the style 'expert_parallel'",
        "children": "'experts.act_fn' (SiLU)",
        "inputs": "its forward takes no top_k_index",
        "num_experts": "reads the module's `num_experts`, but the module has None",
        "shared": "`scale` (16,) is not stacked that way",
        "indivisible": f"its {ep.EXPERTS - 1} experts are not divisible by the 2 ranks",
        "option": "has an option its style 'expert_parallel' does not take",
        "mixed": "`scale` (16,) is not stacked that way",
    }
    for key, needle in expected.items():
        assert needle in out[key], (key, out[key])
    assert out["untouched"]


@GLOO
def test_distributed_inputs_compute_what_plain_ones_do(gloo_pool):
    """Inputs that arrive as ``DTensor``\\ s, replicated or split by token, give the output and the gradients the
    whole module gives on plain inputs."""
    record = assert_ranks_agree(gloo_pool.run(ep.dtensor_inputs, style=STYLE))
    assert set(record) == {"replicated", "split"}
    for name, rel in record.items():
        assert max(rel.values()) <= TOL, (name, rel)


@GLOO
def test_transformers_kernels_on_split_experts(gloo_pool):
    """Transformers' own experts decorator, eager and ``grouped_mm``, each reading the local expert count."""
    record = assert_ranks_agree(gloo_pool.run(ep.kernels, style=STYLE))
    if "skipped" in record:
        pytest.skip(record["skipped"])
    assert len(record) == 2 * len(ep.LAYOUTS)
    ran = {k: v for k, v in record.items() if "error" not in v}
    assert any(k.endswith("eager") for k in ran), record
    for name, rel in ran.items():
        assert max(rel.values()) <= TOL, (name, rel)


@GLOO
def test_schedule_over_split_experts_matches_a_single_process_run(gloo_pool, tmp_path):
    """Trained through the phase schedule with its experts split along the expert dimension, restoring the best at
    each boundary through DCP, the model follows the single-process run's phases, losses and final parameters."""
    results = gloo_pool.run(ep.scheduled, ckpt_dir=str(tmp_path / "split"), val=VAL, style=STYLE)
    agreed = assert_ranks_agree([{k: v for k, v in r.items() if k != "params"} for r in results])
    ref = ep.reference(ckpt_dir=str(tmp_path / "ref"), val=VAL)
    assert agreed["split"] == ["experts.down_proj", "experts.gate_up_proj"]
    assert agreed["path"] == ref["path"]
    assert agreed["restored"] == ref["restored"] == 2
    assert agreed["losses"] == pytest.approx(ref["losses"], rel=1e-4)
    assert _close(results[0]["params"], ref["params"], tol=1e-4)


@GLOO
def test_schedule_over_split_experts_resumes_through_dcp(gloo_pool, tmp_path):
    """Saved through DCP and loaded into a fresh split model, a run ends where an uninterrupted one does, and the
    checkpoint loads into a whole model in one process as saved."""
    results = gloo_pool.run(ep.scheduled_resume, ckpt_dir=str(tmp_path / "resumed"), val=VAL, style=STYLE)
    assert results[0]["saved_is_dir"]
    assert ep.load_whole(str(tmp_path / "resumed" / "resume")) == results[0]["saved_params"]
    whole = gloo_pool.run(ep.scheduled, ckpt_dir=str(tmp_path / "whole"), val=VAL, style=STYLE)
    assert assert_ranks_agree([r["path"] for r in results]) == assert_ranks_agree([r["path"] for r in whole])
    assert _close(results[0]["params"], whole[0]["params"], tol=1e-5)
