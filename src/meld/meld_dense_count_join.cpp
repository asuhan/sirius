/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "meld/meld_dense_count_join.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "meld/meld_unit.hpp"
#include "sirius/exception.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/table/table_view.hpp>

#include <cucascade/memory/memory_space.hpp>

#include <cstdint>
#include <vector>

namespace sirius::meld {

std::string meld_dense_count_join::get_name() const
{
  return _unit ? "MELD_DENSE_COUNT_JOIN" : op::sirius_physical_dense_count_join::get_name();
}

std::unique_ptr<op::operator_data> meld_dense_count_join::execute(
  op::operator_data const& input_data, ::cuda::stream_ref stream)
{
  if (!_unit) { return op::sirius_physical_dense_count_join::execute(input_data, stream); }
  nvtx_scoped_range nvtx_range{"meld_dense_count_join::execute"};
  auto const& input          = dynamic_cast<op::dense_count_join_input const&>(input_data);
  auto const batches         = input.get_read_only_batches();
  auto const preserved_count = input.preserved_count();
  if (batches.size() != preserved_count + input.counted_count()) {
    throw sirius::internal_exception(
      "meld_dense_count_join: {} materialized batches do not match the {} supplied inputs",
      batches.size(),
      preserved_count + input.counted_count());
  }
  auto* space = batches.front().get_memory_space();
  auto mr     = space->get_default_allocator();

  std::vector<cudf::table_view> preserved;
  std::vector<cudf::table_view> counted;
  int64_t preserved_null_keys = 0;
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const view = sirius::get_cudf_table_view(batches[i]);
    if (i < preserved_count) {
      preserved_null_keys +=
        view.column(static_cast<cudf::size_type>(preserved_key_idx())).null_count();
      preserved.push_back(view);
    } else {
      counted.push_back(view);
    }
  }
  claim_null_group(input, preserved_null_keys);

  std::unique_ptr<cudf::table> no_preserved;
  if (preserved.empty()) {
    no_preserved = sirius::make_empty_table(children[0]->get_types());
    preserved.push_back(no_preserved->view());
  }
  // Meld reads a join's build in one piece.
  std::unique_ptr<cudf::table> build;
  if (counted.size() != 1) {
    build   = counted.empty() ? sirius::make_empty_table(children[1]->get_types())
                              : cudf::concatenate(counted, stream, mr);
    counted = {build->view()};
  }
  auto answer = _unit->run_all(preserved, counted.front(), stream, mr);
  std::vector<std::shared_ptr<::cucascade::data_batch>> results;
  results.push_back(sirius::make_data_batch(std::move(answer), *space, stream, batch_telemetry()));
  return std::make_unique<op::pipelineable_operator_data>(std::move(results));
}

}  // namespace sirius::meld
