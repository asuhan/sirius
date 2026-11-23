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

#include "meld/meld_units_pass.hpp"

#include "cudf/cudf_utils.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "log/logging.hpp"
#include "meld/meld_dense_count_join.hpp"
#include "meld/meld_filter.hpp"
#include "meld/meld_grouped_aggregate.hpp"
#include "meld/meld_nested_loop_join.hpp"
#include "meld/meld_operator.hpp"
#include "meld/meld_plan_writer.hpp"
#include "meld/meld_projection.hpp"
#include "meld/meld_ungrouped_aggregate.hpp"
#include "meld/meld_unit.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_dense_count_join.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace sirius::meld {

namespace {

using op::SiriusPhysicalOperatorType;

/// Whether @p op's batches are its declared columns, in their native carriers and all there.
bool plain(op::sirius_physical_operator const& op)
{
  return !op.has_physical_overrides() && op.get_alternate_physical_types().empty() &&
         op.deferred_output().empty();
}

/// What a Sirius aggregate computes per batch: the columns it groups by and its partials.
struct partial_aggregate {
  meld_chain::aggregation aggregation;
  /// The partial's types, the keys' first.
  duckdb::vector<sirius::logical_type> types;
};

std::optional<partial_aggregate> partial_of(
  op::sirius_physical_ungrouped_aggregate const& aggregate, std::string& why)
{
  std::vector<ast::aggregate const*> aggregates;
  for (auto const& expression : aggregate.aggregates) {
    if (!expression->holds<ast::aggregate>()) {
      why = "it computes something other than aggregates";
      return std::nullopt;
    }
    aggregates.push_back(&expression->get<ast::aggregate>());
  }
  auto partials = partials_of(aggregates, why);
  if (!partials) { return std::nullopt; }
  return partial_aggregate{{{}, std::move(*partials)}, aggregate.get_local_output_types()};
}

/// What @p aggregate, counting the distinct values of a column in each group, computes per batch:
/// the distinct pairs of a group and a value, which meld_grouped_aggregate collects into the set
/// of each group's values.
std::optional<partial_aggregate> distinct_pairs_of(
  op::sirius_physical_grouped_aggregate const& aggregate, std::string& why)
{
  if (aggregate.has_grouping_sets()) {
    why = "it computes grouping sets";
    return std::nullopt;
  }
  auto const& struct_columns = aggregate.cudf_aggregate_struct_col_indices;
  if (aggregate.cudf_aggregates.size() != 1 ||
      aggregate.cudf_aggregates.front() != cudf::aggregation::Kind::COLLECT_SET ||
      (!struct_columns.empty() && !struct_columns.front().empty())) {
    why =
      "Meld does not support counting distinct values beside other aggregates or of several "
      "columns";
    return std::nullopt;
  }
  auto const num_keys = aggregate.group_idx.size();
  if (aggregate.types.size() != num_keys + 1 ||
      aggregate.types.back().id() != sirius::type_id::LIST) {
    why = "it answers its counts itself, rather than the sets of values a merge counts";
    return std::nullopt;
  }
  partial_aggregate partial;
  for (std::size_t i = 0; i < num_keys; ++i) {
    partial.aggregation.keys.push_back(static_cast<std::uint32_t>(aggregate.group_idx[i]));
    partial.types.push_back(aggregate.types[i]);
  }
  auto const counted = aggregate.cudf_aggregate_idx.front();
  partial.aggregation.keys.push_back(static_cast<std::uint32_t>(counted));
  partial.types.push_back(aggregate.children.front()->types[counted]);
  return partial;
}

std::optional<partial_aggregate> partial_of(op::sirius_physical_grouped_aggregate const& aggregate,
                                            std::string& why)
{
  using kind = meld_chain::partial::kind;
  if (aggregate.has_count_distinct) { return distinct_pairs_of(aggregate, why); }
  if (aggregate.has_grouping_sets()) {
    why = "it computes grouping sets";
    return std::nullopt;
  }
  for (auto const& slot : aggregate.aggregate_slots) {
    if (!std::holds_alternative<op::plain_slot>(slot) &&
        !std::holds_alternative<op::avg_slot>(slot)) {
      why = "Meld only supports COUNT, SUM, MIN, MAX and AVG";
      return std::nullopt;
    }
  }
  partial_aggregate partial;
  for (auto key : aggregate.group_idx) {
    partial.aggregation.keys.push_back(static_cast<std::uint32_t>(key));
  }
  for (std::size_t i = 0; i < aggregate.cudf_aggregates.size(); ++i) {
    auto const column = static_cast<std::uint32_t>(aggregate.cudf_aggregate_idx[i]);
    switch (aggregate.cudf_aggregates[i]) {
      case cudf::aggregation::Kind::COUNT_ALL:
        partial.aggregation.partials.push_back({kind::count_star});
        break;
      case cudf::aggregation::Kind::COUNT_VALID:
        partial.aggregation.partials.push_back({kind::count, column});
        break;
      case cudf::aggregation::Kind::SUM:
        partial.aggregation.partials.push_back({kind::sum, column});
        break;
      case cudf::aggregation::Kind::MIN:
        partial.aggregation.partials.push_back({kind::min, column});
        break;
      case cudf::aggregation::Kind::MAX:
        partial.aggregation.partials.push_back({kind::max, column});
        break;
      default: why = "Meld does not support one of its cuDF aggregations"; return std::nullopt;
    }
  }
  partial.types = aggregate.local_types;
  return partial;
}

/// Whether both sides of @p join are plain, saying why not in @p why.
bool sides_plain(op::sirius_physical_operator const& join, std::string& why)
{
  for (auto const& side : join.children) {
    if (!plain(*side)) {
      why = "a side of it holds its columns in other carriers, or defers some";
      return false;
    }
  }
  return true;
}

/// The join Meld runs in place of @p join, or nothing, saying why in @p why.
std::optional<meld_chain::batch_join> join_of(op::sirius_physical_hash_join const& join,
                                              std::string& why)
{
  using kind = meld_chain::join_kind;
  meld_chain::batch_join pairing;
  switch (join.join_type) {
    case duckdb::JoinType::INNER: pairing.kind = kind::inner; break;
    case duckdb::JoinType::LEFT: pairing.kind = kind::left; break;
    case duckdb::JoinType::SEMI: pairing.kind = kind::semi; break;
    case duckdb::JoinType::ANTI: pairing.kind = kind::anti; break;
    case duckdb::JoinType::MARK: pairing.kind = kind::mark; break;
    case duckdb::JoinType::RIGHT: pairing.kind = kind::right; break;
    case duckdb::JoinType::RIGHT_SEMI: pairing.kind = kind::right_semi; break;
    case duckdb::JoinType::RIGHT_ANTI: pairing.kind = kind::right_anti; break;
    default:
      why = "Meld does not support a " + duckdb::JoinTypeToString(join.join_type) + " join";
      return std::nullopt;
  }
  if (join.kept_build_streaming()) {
    throw internal_exception("the planner chose a kept build for a {} join under meld_units",
                             duckdb::JoinTypeToString(join.join_type));
  }
  // The planner keeps such a join from recording under meld_units (whole_preserved_sides).
  if (join.can_record_matches() || join.right_may_stream()) {
    why = "it records which rows of a side it keeps matched across batches, as Meld does not";
    return std::nullopt;
  }
  // A MARK mixing null-safe keys with another is a correlated IN, ANY or ALL, whose NULL rule
  // holds within each group of build rows sharing the probe row's correlation keys.
  auto const null_safe = [](auto const& condition) {
    return condition.comparison == sirius::comparison_type::not_distinct_from;
  };
  if (pairing.kind == kind::mark &&
      std::any_of(join.conditions.begin(), join.conditions.end(), null_safe) &&
      !std::all_of(join.conditions.begin(), join.conditions.end(), null_safe)) {
    why = "Meld does not support a correlated MARK join";
    return std::nullopt;
  }
  if (!sides_plain(join, why)) { return std::nullopt; }
  auto const& build_types = join.children[1]->types;
  pairing.build_types.assign(build_types.begin(), build_types.end());
  for (auto const& condition : join.conditions) {
    pairing.conditions.push_back(&condition);
  }
  // A join names both sides' columns whether or not its kind yields them.
  if (pairing.kind != kind::right_semi && pairing.kind != kind::right_anti) {
    for (auto column : join.lhs_output_columns.col_idxs) {
      pairing.probe_columns.push_back(static_cast<std::uint32_t>(column));
    }
  }
  if (pairing.kind == kind::inner || pairing.kind == kind::left || pairing.kind == kind::right ||
      pairing.kind == kind::right_semi || pairing.kind == kind::right_anti) {
    for (auto column : join.rhs_output_columns.col_idxs) {
      pairing.build_columns.push_back(static_cast<std::uint32_t>(column));
    }
  }
  return pairing;
}

std::optional<meld_chain::batch_join> join_of(op::sirius_physical_nested_loop_join const& join,
                                              std::string& why)
{
  if (join.join_type != duckdb::JoinType::INNER) {
    why =
      "Meld does not support a " + duckdb::JoinTypeToString(join.join_type) + " nested loop join";
    return std::nullopt;
  }
  // A cross product's task is a slice of its left batch, which a unit would answer whole.
  if (join.conditions.empty()) {
    why = "Meld does not support a cross product";
    return std::nullopt;
  }
  if (!sides_plain(join, why)) { return std::nullopt; }
  meld_chain::batch_join pairing;
  pairing.by_key          = false;
  auto const& build_types = join.children[1]->types;
  pairing.build_types.assign(build_types.begin(), build_types.end());
  for (auto const& condition : join.conditions) {
    pairing.conditions.push_back(&condition);
  }
  for (auto column : join.left_output_col_idxs) {
    pairing.probe_columns.push_back(static_cast<std::uint32_t>(column));
  }
  for (auto column : join.right_output_col_idxs) {
    pairing.build_columns.push_back(static_cast<std::uint32_t>(column));
  }
  return pairing;
}

/// The left join Meld runs @p join as, of the preserved batches to the counted ones by the key
/// @p key compares, before it counts the pairs, or nothing, saying why in @p why.
std::optional<meld_chain::batch_join> join_of(op::sirius_physical_dense_count_join const& join,
                                              sirius::join_condition const& key,
                                              std::string& why)
{
  if (!sides_plain(join, why)) { return std::nullopt; }
  meld_chain::batch_join pairing;
  pairing.kind            = meld_chain::join_kind::left;
  auto const& build_types = join.children[1]->types;
  pairing.build_types.assign(build_types.begin(), build_types.end());
  pairing.conditions.push_back(&key);
  pairing.probe_columns.push_back(static_cast<std::uint32_t>(join.preserved_key_idx()));
  if (auto counted = join.counted_value_idx()) {
    pairing.build_columns.push_back(static_cast<std::uint32_t>(*counted));
  }
  return pairing;
}

/// The Meld unit running @p chain, bottom up from the operator above @p source, over each of the
/// source's batches, and then @p aggregate if there is one. It answers at @p answer_types, or a
/// column at its entry in @p alternate_types. A unit for @p join, which @p source, a join, then
/// pairs by, runs the chain over what it yields.
std::unique_ptr<meld_unit> unit_for(
  std::optional<meld_chain::aggregation> aggregate,
  duckdb::vector<sirius::logical_type> const& answer_types,
  std::vector<op::sirius_physical_operator*> const& chain,
  op::sirius_physical_operator const& source,
  std::string& why,
  std::optional<meld_chain::batch_join> join                         = std::nullopt,
  std::vector<std::optional<cudf::data_type>> const& alternate_types = {})
{
  meld_chain links;
  if (join) {
    links.join         = std::move(*join);
    auto const& probed = source.children[0]->types;
    links.input_types.assign(probed.begin(), probed.end());
  } else {
    links.input_types.assign(source.types.begin(), source.types.end());
  }
  // The columns a filter keeps, which Meld is told as a projection of them.
  std::vector<std::vector<std::unique_ptr<ast::node>>> kept_columns;
  auto const* input_types = &source.types;
  for (auto const* step : chain) {
    if (step->type == SiriusPhysicalOperatorType::FILTER) {
      auto const& filter = static_cast<op::sirius_physical_filter const&>(*step);
      links.steps.emplace_back(meld_chain::filter{filter.expression.get()});
      if (auto const* kept = std::get_if<std::vector<cudf::size_type>>(&filter.output_columns)) {
        auto& references = kept_columns.emplace_back();
        meld_chain::projection projection;
        for (auto column : *kept) {
          references.push_back(std::make_unique<ast::node>(
            ast::reference(static_cast<std::uint32_t>(column), (*input_types)[column])));
          projection.expressions.push_back(references.back().get());
        }
        links.steps.emplace_back(std::move(projection));
      }
    } else {
      auto const& projection = static_cast<op::sirius_physical_projection const&>(*step);
      meld_chain::projection projected;
      for (auto const& expression : projection.select_list) {
        projected.expressions.push_back(expression.get());
      }
      links.steps.emplace_back(std::move(projected));
    }
    input_types = &step->types;
  }
  links.aggregate = std::move(aggregate);

  auto plan = write_meld_plan(links, why);
  if (!plan) { return nullptr; }
  // After the plan is written, so that what Meld does not support is the reason given.
  for (auto const* step : chain) {
    if (!plain(*step)) {
      why = "an operator below it holds its columns in other carriers";
      return nullptr;
    }
  }
  if (!plain(source)) {
    why = "what it reads holds its columns in other carriers, or defers some";
    return nullptr;
  }
  auto unit = meld_unit::check(plan->text, plan->column_names, plan->build_column_names, why);
  if (!unit) { return nullptr; }

  std::vector<cudf::data_type> wanted_types;
  for (auto const& type : answer_types) {
    auto cudf_type = get_cudf_type(type);
    if (!cudf_type) {
      why = "Sirius has no cuDF type for its column " + type.to_string();
      return nullptr;
    }
    wanted_types.push_back(*cudf_type);
  }
  auto const& answered = unit->answer_types();
  if (answered.size() != wanted_types.size()) {
    why = "Meld answers at other types than Sirius's";
    return nullptr;
  }
  for (std::size_t column = 0; column < answered.size(); ++column) {
    if (answered[column] != wanted_types[column] &&
        (column >= alternate_types.size() || answered[column] != alternate_types[column])) {
      why = "Meld answers at other types than Sirius's";
      return nullptr;
    }
  }
  return unit;
}

/// What the pass learned while placing units: the operators it took out of the plan for Meld, why
/// it left others with Sirius, and the projections it left passing on the columns of a Meld
/// projection below them.
struct pass_state {
  std::vector<placement> absorbed;
  std::unordered_map<op::sirius_physical_operator const*, std::string> refused;
  std::unordered_set<op::sirius_physical_operator const*> passing_on;
  /// The aggregates whose partials the joins below them answer, until they leave the plan.
  std::unordered_set<op::sirius_physical_operator const*> fused;
};

bool is_filter_or_projection(op::sirius_physical_operator const& op)
{
  return (op.type == SiriusPhysicalOperatorType::FILTER ||
          op.type == SiriusPhysicalOperatorType::PROJECTION) &&
         op.children.size() == 1;
}

bool is_scan(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::TABLE_SCAN ||
         op.type == SiriusPhysicalOperatorType::GPU_SCAN;
}

/// Filters and projections over what a unit reads, bottom up, the order Meld runs them in.
struct chain {
  std::vector<op::sirius_physical_operator*> steps;
  /// What the unit reads the batches of: a table scan, a CTE's scan, a join or what passes on its
  /// batches, a count join, or, for a unit answering rows, the merge of an aggregate's partials, or
  /// the dynamic filter a join applies to one of these.
  op::sirius_physical_operator* source = nullptr;
};

bool is_hash_join(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::HASH_JOIN && op.children.size() == 2;
}

bool is_nested_loop_join(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN && op.children.size() == 2;
}

bool is_merge(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::MERGE_GROUP_BY ||
         op.type == SiriusPhysicalOperatorType::MERGE_AGGREGATE;
}

/// Where @p op holds what it passes on the batches of to the operator above it, a CTE its second
/// child, or nothing.
duckdb::unique_ptr<op::sirius_physical_operator>* passed_on_holder(op::sirius_physical_operator& op)
{
  if (op.type == SiriusPhysicalOperatorType::CTE && op.children.size() == 2) {
    return &op.children[1];
  }
  return nullptr;
}

/// What @p op passes on the batches of to the operator above it, or nothing.
op::sirius_physical_operator* passes_on(op::sirius_physical_operator& op)
{
  auto* holder = passed_on_holder(op);
  return holder ? holder->get() : nullptr;
}

/// What makes the batches @p op passes on, @p op itself unless it passes on another's.
op::sirius_physical_operator& rows_of(op::sirius_physical_operator& op)
{
  auto* at = &op;
  while (auto* next = passes_on(*at)) {
    at = next;
  }
  return *at;
}

bool is_join(op::sirius_physical_operator const& op)
{
  return is_hash_join(op) || is_nested_loop_join(op);
}

/// Whether a unit can read the batches of @p op.
bool readable(op::sirius_physical_operator& op, bool from_merges)
{
  if (op.type == SiriusPhysicalOperatorType::DYNAMIC_FILTER) {
    return op.children.size() == 1 && plain(*op.children.front()) &&
           readable(*op.children.front(), from_merges);
  }
  return is_scan(op) || is_join(rows_of(op)) ||
         op.type == SiriusPhysicalOperatorType::DENSE_COUNT_JOIN ||
         op.type == SiriusPhysicalOperatorType::CTE_SCAN || (from_merges && is_merge(op));
}

/// The filters and projections from @p top down to what a unit can read below them, or nothing
/// where they end in something else. @p top may be what is read itself.
std::optional<chain> chain_from(op::sirius_physical_operator& top, bool from_merges)
{
  chain found;
  auto* below = &top;
  while (is_filter_or_projection(*below)) {
    found.steps.push_back(below);
    below = below->children.front().get();
  }
  if (!readable(*below, from_merges)) { return std::nullopt; }
  std::reverse(found.steps.begin(), found.steps.end());
  found.source = below;
  return found;
}

/// The filters and projections above a join, bottom up, and what passes on its batches between
/// them.
struct join_steps {
  std::vector<op::sirius_physical_operator*> steps;
  /// Where each step is held, in the same order.
  std::vector<duckdb::unique_ptr<op::sirius_physical_operator>*> holders;
  std::vector<op::sirius_physical_operator*> passing;
  op::sirius_physical_operator* join = nullptr;
};

/// The join under the filters and projections from @p top down, through the CTEs passing on its
/// batches between them, and those, or nothing where they end in something else. @p holder holds
/// @p top, where anything does.
std::optional<join_steps> join_below(op::sirius_physical_operator& top,
                                     duckdb::unique_ptr<op::sirius_physical_operator>* holder)
{
  join_steps found;
  auto* below = &top;
  while (true) {
    if (is_filter_or_projection(*below)) {
      found.steps.push_back(below);
      found.holders.push_back(holder);
      holder = &below->children.front();
    } else if (auto* passed = passed_on_holder(*below)) {
      found.passing.push_back(below);
      holder = passed;
    } else {
      break;
    }
    below = holder->get();
  }
  if (!is_join(*below)) { return std::nullopt; }
  std::reverse(found.steps.begin(), found.steps.end());
  std::reverse(found.holders.begin(), found.holders.end());
  found.join = below;
  return found;
}

/// Takes @p absorbed, the operators between @p host and @p source, out of the plan, so that
/// @p host reads the batches of @p source.
void absorb(op::sirius_physical_operator& host,
            std::vector<op::sirius_physical_operator*> const& absorbed,
            op::sirius_physical_operator& source,
            pass_state& state)
{
  for (auto const* step : absorbed) {
    state.absorbed.push_back({step->type, {}});
  }
  if (!absorbed.empty()) {
    auto taken            = std::move(absorbed.front()->children.front());
    host.children.front() = std::move(taken);
  }
  if (source.type == SiriusPhysicalOperatorType::GPU_SCAN) {
    static_cast<op::scan::sirius_gpu_scan_operator&>(source).pass_compressed_batches();
  }
}

/// Puts a @p Meld_operator running @p unit in place of the @p Operator in @p slot.
template <typename Meld_operator, typename Operator>
void replace(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
             std::unique_ptr<meld_unit> unit,
             pass_state& state)
{
  slot =
    duckdb::make_uniq<Meld_operator>(std::move(static_cast<Operator&>(*slot)), std::move(unit));
}

/// Hands the aggregate in @p slot and the filters and projections between it and its scan to Meld,
/// where Meld takes them, putting a @p Meld_aggregate in its place.
template <typename Meld_aggregate, typename Aggregate>
void place_aggregate(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                     char const* what,
                     pass_state& state)
{
  auto& aggregate = static_cast<Aggregate&>(*slot);
  auto chain      = chain_from(*aggregate.children.front(), /*from_merges=*/false);
  if (!chain) {
    state.refused[&aggregate] = "its input is not filters and projections over a table scan";
    return;
  }
  std::string why;
  std::unique_ptr<meld_unit> unit;
  if (auto partial = partial_of(aggregate, why)) {
    // A wide integer SUM's partials may be either of two carriers, which Meld can answer in.
    if (aggregate.has_physical_overrides() || !aggregate.deferred_output().empty()) {
      why = "it holds its columns in other carriers";
    } else {
      unit = unit_for(std::move(partial->aggregation),
                      partial->types,
                      chain->steps,
                      *chain->source,
                      why,
                      std::nullopt,
                      aggregate.get_alternate_physical_types());
    }
  }
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] {} stays with Sirius: {}", what, why);
    state.refused[&aggregate] = why;
    for (auto const* step : chain->steps) {
      state.refused[step] = "the aggregate above it stays with Sirius";
    }
    return;
  }
  SIRIUS_LOG_INFO(
    "[meld] {} and the {} operator(s) below it run in Meld", what, chain->steps.size());
  absorb(aggregate, chain->steps, *chain->source, state);
  replace<Meld_aggregate, Aggregate>(slot, std::move(unit), state);
}

/// The Meld unit answering the rows @p top, a filter or projection, keeps, having taken the
/// filters and projections between it and what it reads out of the plan, or null where Meld does
/// not take them.
std::unique_ptr<meld_unit> rows_unit(op::sirius_physical_operator& top, pass_state& state)
{
  auto chain = chain_from(top, /*from_merges=*/true);
  if (!chain) { return nullptr; }
  std::string why;
  auto unit = unit_for(std::nullopt, top.types, chain->steps, *chain->source, why);
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] the rows of a {} stay with Sirius: {}",
                     op::SiriusPhysicalOperatorToString(top.type),
                     why);
    state.refused[&top] = why;
    for (auto const* step : chain->steps) {
      if (step != &top) { state.refused[step] = "the operator above it stays with Sirius"; }
    }
    return nullptr;
  }
  SIRIUS_LOG_INFO("[meld] the rows of {} operator(s) are answered in Meld", chain->steps.size());
  std::vector<op::sirius_physical_operator*> absorbed(chain->steps.begin(), chain->steps.end() - 1);
  absorb(top, absorbed, *chain->source, state);
  return unit;
}

/// Hands the filter or projection in @p slot and those between it and what it reads to Meld, where
/// Meld takes them, putting a Meld filter or projection answering its rows in its place.
void place_rows(duckdb::unique_ptr<op::sirius_physical_operator>& slot, pass_state& state)
{
  auto unit = rows_unit(*slot, state);
  if (!unit) { return; }
  if (slot->type == SiriusPhysicalOperatorType::FILTER) {
    replace<meld_filter, op::sirius_physical_filter>(slot, std::move(unit), state);
  } else {
    replace<meld_projection, op::sirius_physical_projection>(slot, std::move(unit), state);
  }
}

/// Hands @p root, the operator the result collector reads, and the filters and projections
/// between it and what it reads to Meld, where Meld takes them. The collector holds @p root itself,
/// so a projection stays, passing on the columns of the Meld projection that takes its place below
/// it.
void place_root_rows(op::sirius_physical_operator& root, pass_state& state)
{
  if (auto joined = join_below(root, nullptr)) {
    state.refused[joined->join] = "Meld does not support a join whose rows go to the result";
  }
  if (!is_filter_or_projection(root)) { return; }
  if (root.type != SiriusPhysicalOperatorType::PROJECTION) {
    if (chain_from(root, /*from_merges=*/true)) {
      state.refused[&root] = "Meld does not support a filter at the root";
    }
    return;
  }
  auto unit = rows_unit(root, state);
  if (!unit) { return; }
  auto& projection = static_cast<op::sirius_physical_projection&>(root);
  auto const types = projection.types;
  auto meld        = duckdb::make_uniq<meld_projection>(std::move(projection), std::move(unit));
  projection.types = types;
  duckdb::vector<std::unique_ptr<ast::node>> passed_on;
  for (std::size_t column = 0; column < types.size(); ++column) {
    passed_on.push_back(std::make_unique<ast::node>(
      ast::reference(static_cast<std::uint32_t>(column), types[column])));
  }
  projection.select_list = std::move(passed_on);
  projection.children.clear();
  projection.children.push_back(std::move(meld));
  state.passing_on.insert(&projection);
}

/// What @p consumer, the operator reading a join, computes per batch where it is a grouped
/// aggregate that Meld can compute in the join's unit.
std::optional<partial_aggregate> fusible_partial_of(op::sirius_physical_operator const& consumer)
{
  if (consumer.type != SiriusPhysicalOperatorType::HASH_GROUP_BY) { return std::nullopt; }
  auto const& aggregate = static_cast<op::sirius_physical_grouped_aggregate const&>(consumer);
  if (aggregate.has_count_distinct || aggregate.has_physical_overrides() ||
      !aggregate.deferred_output().empty()) {
    return std::nullopt;
  }
  std::string why;
  return partial_of(aggregate, why);
}

/// Why a nested loop or count join the planner made without meld_units stays with Sirius.
constexpr char const* planned_without_meld_units = "it was planned without meld_units";

void give_unit(op::sirius_physical_hash_join& join, std::unique_ptr<meld_unit> unit)
{
  join.meld = std::move(unit);
}

void give_unit(meld_nested_loop_join& join, std::unique_ptr<meld_unit> unit)
{
  join.set_unit(std::move(unit));
}

/// What a join's unit answers: the rows of its steps, or the partials of the aggregate above them.
enum class join_placement { refused, rows, partials };

/// Hands @p join and @p found's steps to Meld, where Meld takes them, to answer the rows the last
/// of them keeps, or, where Meld takes them with them, @p partials, those of the grouped aggregate
/// reading them, in @p alternate_types where it says. Each step's holder then holds what it read.
template <typename Join>
join_placement place_join(Join& join,
                          join_steps const& found,
                          std::optional<partial_aggregate> partials,
                          std::vector<std::optional<cudf::data_type>> const& alternate_types,
                          pass_state& state)
{
  auto const& steps = found.steps;
  auto const what   = op::SiriusPhysicalOperatorToString(join.type);
  std::string why;
  auto pairing = join_of(join, why);
  std::unique_ptr<meld_unit> unit;
  if (pairing && partials) {
    std::string apart;
    unit = unit_for(
      partials->aggregation, partials->types, steps, join, apart, pairing, alternate_types);
    if (!unit) {
      SIRIUS_LOG_DEBUG("[meld] the aggregate above a {} runs apart from it: {}", what, apart);
    }
  }
  auto const placed = unit ? join_placement::partials : join_placement::rows;
  if (!unit && pairing) {
    unit = unit_for(std::nullopt,
                    steps.empty() ? join.types : steps.back()->types,
                    steps,
                    join,
                    why,
                    std::move(pairing));
  }
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] a {} stays with Sirius: {}", what, why);
    state.refused[&join] = why;
    return join_placement::refused;
  }
  SIRIUS_LOG_INFO("[meld] a {} and the {} operator(s) above it run in Meld{}",
                  what,
                  steps.size(),
                  placed == join_placement::partials ? ", with the aggregate above them" : "");
  give_unit(join, std::move(unit));
  for (auto const* step : steps) {
    state.absorbed.push_back({step->type, {}});
  }
  if (placed == join_placement::partials) {
    join.types = partials->types;
    join.set_alternate_physical_types(alternate_types);
  } else if (!steps.empty()) {
    join.types = steps.back()->types;
  }
  // Bottom up, so that the holders of the steps still to go stay in the plan.
  for (std::size_t i = 0; i < steps.size(); ++i) {
    auto taken        = std::move(steps[i]->children.front());
    *found.holders[i] = std::move(taken);
  }
  return placed;
}

/// Hands @p join to Meld, where Meld takes it, to answer each task with the pairs of its left join
/// counted by the preserved key.
void place_count_join(meld_dense_count_join& join, pass_state& state)
{
  auto const reference = [&join](std::size_t side, std::size_t column) {
    return std::make_unique<ast::node>(
      ast::reference(static_cast<std::uint32_t>(column), join.children[side]->types[column]));
  };
  sirius::join_condition const key{reference(0, join.preserved_key_idx()),
                                   reference(1, join.counted_key_idx()),
                                   sirius::comparison_type::equal};
  std::string why;
  std::unique_ptr<meld_unit> unit;
  if (auto pairing = join_of(join, key, why)) {
    using kind = meld_chain::partial::kind;
    meld_chain::aggregation count;
    count.keys.push_back(0);
    count.partials.push_back(join.counted_value_idx() ? meld_chain::partial{kind::count, 1}
                                                      : meld_chain::partial{kind::count_star});
    unit = unit_for(std::move(count), join.types, {}, join, why, std::move(pairing));
  }
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] a DENSE_COUNT_JOIN stays with Sirius: {}", why);
    state.refused[&join] = why;
    return;
  }
  SIRIUS_LOG_INFO("[meld] a DENSE_COUNT_JOIN runs in Meld");
  join.set_unit(std::move(unit));
}

bool is_aggregate(SiriusPhysicalOperatorType type)
{
  return type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE ||
         type == SiriusPhysicalOperatorType::HASH_GROUP_BY;
}

/// Whether a unit answering rows is placed in front of @p consumer.
bool takes_rows(SiriusPhysicalOperatorType consumer)
{
  switch (consumer) {
    case SiriusPhysicalOperatorType::PARTITION:
    case SiriusPhysicalOperatorType::CONCAT:
    case SiriusPhysicalOperatorType::CTE:
    case SiriusPhysicalOperatorType::ORDER_BY:
    case SiriusPhysicalOperatorType::TOP_N: return true;
    default: return false;
  }
}

/// Places a unit answering rows in @p slot, an input of @p consumer, or says why not.
void place_input(op::sirius_physical_operator const& consumer,
                 duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                 pass_state& state)
{
  if (!is_filter_or_projection(consumer)) {
    if (auto joined = join_below(*slot, &slot)) {
      auto& join = *joined->join;
      // Not through a CTE, which passes on the join's rows to others than the aggregate.
      auto partials = joined->passing.empty() ? fusible_partial_of(consumer) : std::nullopt;
      auto const alternate_types = partials ? consumer.get_alternate_physical_types()
                                            : std::vector<std::optional<cudf::data_type>>{};
      auto placed                = join_placement::refused;
      if (is_hash_join(join)) {
        placed = place_join(static_cast<op::sirius_physical_hash_join&>(join),
                            *joined,
                            std::move(partials),
                            alternate_types,
                            state);
      } else if (auto* nested = dynamic_cast<meld_nested_loop_join*>(&join)) {
        placed = place_join(*nested, *joined, std::move(partials), alternate_types, state);
      } else {
        state.refused[&join] = planned_without_meld_units;
      }
      if (placed == join_placement::partials) { state.fused.insert(&consumer); }
      if (placed != join_placement::refused) {
        for (auto* passing : joined->passing) {
          passing->types = join.types;
        }
        return;
      }
    }
  }
  if (!is_filter_or_projection(*slot)) { return; }
  if (takes_rows(consumer.type)) {
    place_rows(slot, state);
  } else if (!is_filter_or_projection(consumer) && !is_aggregate(consumer.type) &&
             chain_from(*slot, /*from_merges=*/true)) {
    state.refused[slot.get()] =
      "Meld does not support feeding a " + op::SiriusPhysicalOperatorToString(consumer.type);
  }
}

void place(op::sirius_physical_operator& op, pass_state& state)
{
  if (op.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    auto& plan = static_cast<op::sirius_physical_result_collector&>(op).plan;
    place(plan, state);
    place_root_rows(plan, state);
  }
  // What a CTE passes on is placed with the operators above it.
  for (auto& child : op.children) {
    place(*child.get(), state);
    // An aggregate whose partials the join below it answers is taken out of the plan.
    if (state.fused.erase(child.get())) {
      state.absorbed.push_back({child->type, {}});
      auto join = std::move(child->children.front());
      child     = std::move(join);
    } else if (child->children.size() == 1) {
      if (child->type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE) {
        place_aggregate<meld_ungrouped_aggregate, op::sirius_physical_ungrouped_aggregate>(
          child, "an ungrouped aggregate", state);
      } else if (child->type == SiriusPhysicalOperatorType::HASH_GROUP_BY) {
        place_aggregate<meld_grouped_aggregate, op::sirius_physical_grouped_aggregate>(
          child, "a grouped aggregate", state);
      }
    }
    if (child.get() != passes_on(op)) { place_input(op, child, state); }
  }
  if (op.type == SiriusPhysicalOperatorType::DENSE_COUNT_JOIN && op.children.size() == 2) {
    if (auto* join = dynamic_cast<meld_dense_count_join*>(&op)) {
      place_count_join(*join, state);
    } else {
      state.refused[&op] = planned_without_meld_units;
    }
  }
}

bool is_meld_kind(SiriusPhysicalOperatorType type)
{
  switch (type) {
    case SiriusPhysicalOperatorType::FILTER:
    case SiriusPhysicalOperatorType::PROJECTION:
    case SiriusPhysicalOperatorType::HASH_JOIN:
    case SiriusPhysicalOperatorType::NESTED_LOOP_JOIN:
    case SiriusPhysicalOperatorType::CROSS_PRODUCT:
    case SiriusPhysicalOperatorType::DENSE_COUNT_JOIN:
    case SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE:
    case SiriusPhysicalOperatorType::HASH_GROUP_BY:
    case SiriusPhysicalOperatorType::PERFECT_HASH_GROUP_BY: return true;
    default: return false;
  }
}

bool runs_in_meld(op::sirius_physical_operator const& op)
{
  if (op.type == SiriusPhysicalOperatorType::HASH_JOIN) {
    return static_cast<op::sirius_physical_hash_join const&>(op).meld != nullptr;
  }
  if (op.type == SiriusPhysicalOperatorType::NESTED_LOOP_JOIN) {
    auto const* join = dynamic_cast<meld_nested_loop_join const*>(&op);
    return join != nullptr && join->has_unit();
  }
  if (op.type == SiriusPhysicalOperatorType::DENSE_COUNT_JOIN) {
    auto const* join = dynamic_cast<meld_dense_count_join const*>(&op);
    return join != nullptr && join->has_unit();
  }
  return dynamic_cast<meld_operator const*>(&op) != nullptr;
}

/// Adds what became of @p op and of the operators below it to @p placements.
void survey(op::sirius_physical_operator const& op,
            pass_state const& state,
            std::vector<placement>& placements)
{
  if (is_meld_kind(op.type) && !state.passing_on.contains(&op)) {
    std::string why;
    if (!runs_in_meld(op)) {
      auto found = state.refused.find(&op);
      why        = found != state.refused.end() ? found->second : "Meld is not offered it";
      // Meld's notes below the first line name its IR, which the debug log has.
      why = why.substr(0, why.find('\n'));
    }
    placements.push_back({op.type, std::move(why)});
  }
  if (op.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    survey(static_cast<op::sirius_physical_result_collector const&>(op).plan, state, placements);
  }
  for (auto const& child : op.children) {
    survey(*child, state, placements);
  }
}

std::mutex latest_mutex;
std::vector<placement> latest;

}  // namespace

void add_meld_units_option(duckdb::DBConfig& config)
{
  config.AddExtensionOption(
    "meld_units",
    "Hand an aggregate, grouped or not, a join, or the rows a partition, sort or the result reads, "
    "and the filters and projections between it and what it reads to Meld, which runs them as one "
    "unit over each batch on the GPU, where Meld takes them. Off by default",
    duckdb::LogicalType::BOOLEAN,
    duckdb::Value::BOOLEAN(false));
}

bool meld_units_on(duckdb::ClientContext& context)
{
  duckdb::Value meld_units;
  return context.TryGetCurrentSetting("meld_units", meld_units) && !meld_units.IsNull() &&
         meld_units.GetValue<bool>();
}

std::vector<placement> place_meld_units(op::sirius_physical_operator& plan)
{
  pass_state state;
  place(plan, state);
  if (!state.fused.empty()) {
    throw internal_exception("an aggregate the join below it answers for is still in the plan");
  }
  auto placements = std::move(state.absorbed);
  survey(plan, state, placements);
  std::lock_guard lock(latest_mutex);
  latest = placements;
  return placements;
}

std::vector<placement> latest_placements()
{
  std::lock_guard lock(latest_mutex);
  return latest;
}

}  // namespace sirius::meld
