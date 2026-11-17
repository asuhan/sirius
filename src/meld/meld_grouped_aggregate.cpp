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

#include "meld/meld_grouped_aggregate.hpp"

#include "data/data_batch_utils.hpp"
#include "meld/meld_unit.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>

#include <cuda/memory_resource>

#include <numeric>
#include <utility>
#include <vector>

namespace sirius::meld {

namespace {

/// The group columns of @p pairs, the first @p num_keys, and the set of each group's non-NULL
/// values of the column after them, as the partial COLLECT_SET of a COUNT(DISTINCT) holds them.
std::unique_ptr<cudf::table> collect_sets(cudf::table_view const& pairs,
                                          std::size_t num_keys,
                                          ::cuda::stream_ref stream,
                                          ::cuda::mr::device_resource_ref mr)
{
  std::vector<cudf::size_type> keys(num_keys);
  std::iota(keys.begin(), keys.end(), 0);
  cudf::groupby::groupby grouped(pairs.select(keys), cudf::null_policy::INCLUDE);
  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = pairs.column(static_cast<cudf::size_type>(num_keys));
  requests[0].aggregations.push_back(
    cudf::make_collect_set_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
  auto [groups, results] = grouped.aggregate(requests, stream, mr);
  auto columns           = groups->release();
  columns.push_back(std::move(results[0].results[0]));
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace

// The aggregate's layout is derived from its expressions in its constructor, which are not kept,
// so the base is built of none and given the layout the aggregate derived.
//
// The base cannot be move-constructed instead: sirius_physical_operator declares a destructor and
// holds a mutex and an atomic, and sirius_physical_grouped_aggregate an atomic of its own. So each
// field is moved here, and a field added to sirius_physical_grouped_aggregate has to be added here
// too, or it is dropped; cudf_aggregate_input_max_abs and cudf_aggregate_is_wide_integer_sum, which
// the planner sets after construction, are such fields. Gathering the fields from grouping_sets
// to has_count_distinct into a struct the aggregate inherits from would let them be moved at once.
meld_grouped_aggregate::meld_grouped_aggregate(op::sirius_physical_grouped_aggregate&& aggregate,
                                               std::shared_ptr<meld_unit const> unit)
  : op::sirius_physical_grouped_aggregate(
      std::move(aggregate.types), {}, {}, aggregate.estimated_cardinality),
    _unit(std::move(unit))
{
  grouping_sets                      = std::move(aggregate.grouping_sets);
  grouping_set_keys                  = std::move(aggregate.grouping_set_keys);
  grouping_functions                 = std::move(aggregate.grouping_functions);
  group_idx                          = std::move(aggregate.group_idx);
  cudf_aggregates                    = std::move(aggregate.cudf_aggregates);
  cudf_aggregate_idx                 = std::move(aggregate.cudf_aggregate_idx);
  cudf_aggregate_struct_col_indices  = std::move(aggregate.cudf_aggregate_struct_col_indices);
  cudf_aggregate_input_max_abs       = std::move(aggregate.cudf_aggregate_input_max_abs);
  cudf_aggregate_is_wide_integer_sum = std::move(aggregate.cudf_aggregate_is_wide_integer_sum);
  aggregate_slots                    = std::move(aggregate.aggregate_slots);
  local_types                        = std::move(aggregate.local_types);
  has_avg                            = aggregate.has_avg;
  has_count_distinct                 = aggregate.has_count_distinct;
  children                           = std::move(aggregate.children);
}

std::string meld_grouped_aggregate::get_name() const { return "MELD_GROUPED_AGGREGATE"; }

std::optional<quent::DynamicAttributes> meld_grouped_aggregate::telemetry_attributes() const
{
  return _unit->telemetry_attributes();
}

std::unique_ptr<op::operator_data> meld_grouped_aggregate::execute(
  const op::operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"meld_grouped_aggregate::execute"};
  auto answer = _unit->execute(input_data, stream, batch_telemetry());
  if (!has_count_distinct) { return answer; }
  auto const& pairs = dynamic_cast<op::pipelineable_operator_data const&>(*answer);
  std::vector<std::shared_ptr<cucascade::data_batch>> sets;
  for (auto const& batch : pairs.get_read_only_batches()) {
    auto* space = batch.get_memory_space();
    sets.push_back(make_data_batch(
      collect_sets(
        get_cudf_table_view(batch), group_idx.size(), stream, space->get_default_allocator()),
      *space,
      stream,
      batch_telemetry()));
  }
  return std::make_unique<op::pipelineable_operator_data>(std::move(sets));
}

}  // namespace sirius::meld
