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
"""The ``expert_tp`` parallel style (#252) on two ranks: each layout split exactly as declared and computing what
the whole module computes, the weights' source rank, the meta device, the refusals, transformers' kernels, and a
phase schedule trained, restored and resumed over split experts."""
import pytest

from tests.dist_cases import fts_expert_tp as ep
from tests.helpers.dist_pool import assert_ranks_agree, dist_pool_fixture
from tests.helpers.runif import RunIf

gloo_pool = dist_pool_fixture(world_size=2, backend="gloo")
GLOO = RunIf(skip_windows=True, skip_mac_os=True)
VAL = [1.0, 0.8, 0.9]  # the epoch-1 boundary restores epoch 0's best, the epoch-2 boundary epoch 1's
TOL = 1e-5


def _close(a: dict, b: dict, tol: float) -> bool:
    return a.keys() == b.keys() and all(
        max(abs(u - v) for u, v in zip(a[k], b[k])) <= tol * (1 + max(abs(v) for v in b[k])) for k in a)


@GLOO
def test_each_layout_computes_what_the_whole_module_computes(gloo_pool):
    """In every layout the split weights' ``full_tensor()`` is the whole weight, and the split module's output, its
    inputs' gradients and its weights' gradients match the whole module's; a concatenated ``gate_up_proj`` is a
    two-section ``_StridedShard``, an interleaved one a contiguous ``Shard``."""
    record = assert_ranks_agree(gloo_pool.run(ep.layouts))
    assert set(record) == {ep._layout_name(c, t) for c, t in ep.LAYOUTS}
    for name, case in record.items():
        assert all(case["exact"].values()), (name, case["exact"])
        assert max(case["rel"].values()) <= TOL, (name, case["rel"])
        packed = case["placements"]["gate_up_proj"]
        assert ("_StridedShard" in packed) == name.startswith("concatenated"), (name, packed)
        assert "Shard" in case["placements"]["down_proj"]


@GLOO
def test_reading_the_other_layout_moves_the_output(gloo_pool):
    """The positive control: split as though the packed weight had the other layout, the module computes something
    else, so the comparison above can fail."""
    record = assert_ranks_agree(gloo_pool.run(ep.layouts, swap_layout=True))
    for name, case in record.items():
        assert case["rel"]["output"] > 1e-2, (name, case["rel"])


@GLOO
def test_distributed_inputs_compute_what_plain_ones_do(gloo_pool):
    """Inputs that arrive as ``DTensor``\\ s, replicated or split by token, give the output and the gradients the
    whole module gives on plain inputs."""
    record = assert_ranks_agree(gloo_pool.run(ep.dtensor_inputs, style="expert_tp"))
    assert set(record) == {"replicated", "split"}
    for name, rel in record.items():
        assert max(rel.values()) <= TOL, (name, rel)


@GLOO
def test_weights_come_from_the_source_rank(gloo_pool):
    """Ranks holding different weights end with the mesh's rank 0's by default, and keep their own slices with
    ``src_data_rank = None``."""
    for result in gloo_pool.run(ep.source_rank):
        assert result == {"rank0": True, "own": True}


@GLOO
def test_a_meta_module_is_split_without_communication(gloo_pool):
    shapes = assert_ranks_agree(gloo_pool.run(ep.meta))
    half = ep.INTERMEDIATE // 2
    assert shapes == {"gate_up_proj": ((ep.EXPERTS, 2 * ep.INTERMEDIATE, ep.HIDDEN), (ep.EXPERTS, 2 * half, ep.HIDDEN),
                                       "meta"),
                      "down_proj": ((ep.EXPERTS, ep.HIDDEN, ep.INTERMEDIATE), (ep.EXPERTS, ep.HIDDEN, half), "meta")}


@GLOO
def test_refusals_name_what_was_met_and_leave_the_model_whole(gloo_pool):
    out = assert_ranks_agree(gloo_pool.run(ep.refusals))
    expected = {
        "not_experts": "splits only an experts module",
        "children": "end a regular expression key with `$`",
        "bias": "a bias",
        "post_norm": "a norm after each expert",
        "no_gate": "no gate",
        "indivisible": f"intermediate dimension ({ep.INTERMEDIATE + 1}) is not divisible by the 2 ranks",
        "inputs": "takes no top_k_weights",
        "misdeclared": "are not stacked expert weights of the layout it declares (`is_transposed=True`)",
        "option": "has an option its style 'expert_tp' does not take",
        "mixed": "a bias",
    }
    for case, fragment in expected.items():
        assert fragment in out[case], (case, out[case])
    assert out["untouched"]


@GLOO
def test_transformers_kernels_on_split_experts(gloo_pool):
    """Transformers' own experts decorator, its eager forward and its ``grouped_mm`` kernel, split and whole."""
    record = assert_ranks_agree(gloo_pool.run(ep.kernels))
    if "skipped" in record:
        pytest.skip(record["skipped"])
    assert len(record) == 2 * len(ep.LAYOUTS)
    for name, rel in record.items():
        assert "error" not in rel and max(rel.values()) <= TOL, (name, rel)


@GLOO
@pytest.mark.parametrize("concatenated, transposed", ep.LAYOUTS,
                         ids=[ep._layout_name(c, t) for c, t in ep.LAYOUTS])
def test_schedule_over_split_experts_matches_a_single_process_run(gloo_pool, tmp_path, concatenated, transposed):
    """Trained through the phase schedule with its experts split, restoring the best at each boundary through DCP,
    the model follows the single-process run's phases, losses and final parameters; only the experts' weights are
    split."""
    results = gloo_pool.run(ep.scheduled, concatenated=concatenated, transposed=transposed,
                            ckpt_dir=str(tmp_path / "split"), val=VAL)
    agreed = assert_ranks_agree([{k: v for k, v in r.items() if k != "params"} for r in results])
    ref = ep.reference(concatenated=concatenated, transposed=transposed, ckpt_dir=str(tmp_path / "ref"), val=VAL)
    assert agreed["split"] == ["experts.down_proj", "experts.gate_up_proj"]
    assert agreed["path"] == ref["path"]
    assert agreed["restored"] == ref["restored"] == 2
    assert agreed["losses"] == pytest.approx(ref["losses"], rel=1e-4)
    assert _close(results[0]["params"], ref["params"], tol=1e-4)


@GLOO
def test_schedule_over_split_experts_resumes_through_dcp(gloo_pool, tmp_path):
    """Saved through DCP and loaded into a fresh split model, a run ends where an uninterrupted one does."""
    results = gloo_pool.run(ep.scheduled_resume, ckpt_dir=str(tmp_path / "resumed"), val=VAL)
    assert results[0]["saved_is_dir"]
    # the checkpoint holds each packed weight in its own layout, so a whole model in one process loads it as saved
    assert ep.load_whole(str(tmp_path / "resumed" / "resume")) == results[0]["saved_params"]
    whole = gloo_pool.run(ep.scheduled, ckpt_dir=str(tmp_path / "whole"), val=VAL)
    assert assert_ranks_agree([r["path"] for r in results]) == assert_ranks_agree([r["path"] for r in whole])
    assert _close(results[0]["params"], whole[0]["params"], tol=1e-5)
