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
"""Parity for both expert styles with FSDP2 on a separate data-parallel mesh dimension."""

import pytest

from tests.dist_cases import fts_expert_tp as ep
from tests.helpers.dist_pool import assert_ranks_agree, dist_pool_fixture
from tests.helpers.runif import RunIf

gloo_pool = dist_pool_fixture(world_size=4, backend="gloo")


@RunIf(skip_windows=True, skip_mac_os=True)
@pytest.mark.parametrize("style", ["expert_tp", "expert_parallel"])
def test_expert_style_with_data_parallelism(gloo_pool, style):
    """Both expert weights are split over both axes, with full-model output and gradient parity."""
    shards = assert_ranks_agree(gloo_pool.run(ep.with_data_parallelism, style=style))
    assert shards == {"gate_up_proj": 4, "down_proj": 4}
