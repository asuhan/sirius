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

// sirius::meld::write_meld_plan over Sirius expression trees: plans Meld checks and runs, and what
// the writer does not hand to Meld.

#include "catch.hpp"
#include "cudf/bitmask_buffer.hpp"
#include "meld/meld_plan_writer.hpp"
#include "meld/meld_unit.hpp"
#include "sirius/exception.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using sirius::logical_type;
using sirius::type_id;
namespace ast = sirius::ast;

logical_type const f64 = logical_type::make(type_id::DOUBLE);

std::unique_ptr<ast::node> ref(std::uint32_t column, logical_type type = f64)
{
  return std::make_unique<ast::node>(ast::reference(column, std::move(type)));
}

std::unique_ptr<ast::node> literal(double value)
{
  return std::make_unique<ast::node>(ast::constant(sirius::value{value}, f64));
}

std::unique_ptr<ast::node> less_than(std::unique_ptr<ast::node> left,
                                     std::unique_ptr<ast::node> right)
{
  ast::comparison cmp;
  cmp.op    = sirius::comparison_type::lt;
  cmp.left  = std::move(left);
  cmp.right = std::move(right);
  return std::make_unique<ast::node>(std::move(cmp));
}

ast::aggregate aggregate(sirius::aggregate_id id, std::unique_ptr<ast::node> argument)
{
  auto return_type = argument ? f64 : logical_type::make(type_id::BIGINT);
  std::vector<std::unique_ptr<ast::node>> arguments;
  if (argument) { arguments.push_back(std::move(argument)); }
  return ast::aggregate(id, std::move(arguments), return_type, false, {});
}

using partial = sirius::meld::meld_chain::partial;
using kind    = partial::kind;

/// SELECT sum(y), count(*), min(x), max(y) WHERE x < 24 OR y < 0.125, over (x, y), with a
/// projection that swaps the columns between.
struct filtered_aggregates {
  std::unique_ptr<ast::node> filter;
  std::unique_ptr<ast::node> first  = ref(1);
  std::unique_ptr<ast::node> second = ref(0);

  filtered_aggregates()
  {
    ast::conjunction either;
    either.op = ast::conjunction::kind::op_or;
    either.children.push_back(less_than(ref(0), literal(24.0)));
    either.children.push_back(less_than(ref(1), literal(0.125)));
    filter = std::make_unique<ast::node>(std::move(either));
  }

  [[nodiscard]] sirius::meld::meld_chain chain() const
  {
    sirius::meld::meld_chain chain;
    chain.input_types = {f64, f64};
    chain.steps.emplace_back(sirius::meld::meld_chain::filter{filter.get()});
    chain.steps.emplace_back(sirius::meld::meld_chain::projection{{first.get(), second.get()}});
    chain.aggregate = {{}, {{kind::sum, 1}, {kind::count_star}, {kind::min, 1}, {kind::max, 0}}};
    return chain;
  }
};

/// WHERE quantity < 24 AND discount BETWEEN 0.0625 AND 0.125, then price * discount, over
/// (quantity, price, discount).
struct q6 {
  std::unique_ptr<ast::node> filter;
  std::unique_ptr<ast::node> product;
  ast::aggregate sum   = aggregate(sirius::aggregate_id::sum, ref(0));
  ast::aggregate count = aggregate(sirius::aggregate_id::count_star, nullptr);
  ast::aggregate avg   = aggregate(sirius::aggregate_id::avg, ref(0));

  q6()
  {
    ast::between range;
    range.input = ref(2);
    range.lower = literal(0.0625);
    range.upper = literal(0.125);
    ast::conjunction both;
    both.op = ast::conjunction::kind::op_and;
    both.children.push_back(less_than(ref(0), literal(24.0)));
    both.children.push_back(std::make_unique<ast::node>(std::move(range)));
    filter = std::make_unique<ast::node>(std::move(both));

    std::vector<std::unique_ptr<ast::node>> factors;
    factors.push_back(ref(1));
    factors.push_back(ref(2));
    product = std::make_unique<ast::node>(
      ast::function_call(sirius::function_id::mul, std::move(factors), f64));
  }

  [[nodiscard]] sirius::meld::meld_chain chain() const
  {
    sirius::meld::meld_chain chain;
    chain.input_types = {f64, f64, f64};
    chain.steps.emplace_back(sirius::meld::meld_chain::filter{filter.get()});
    chain.steps.emplace_back(sirius::meld::meld_chain::projection{{product.get()}});
    std::string why;
    auto partials = sirius::meld::partials_of({&sum, &count, &avg}, why);
    INFO(why);
    REQUIRE(partials);
    chain.aggregate = {{}, std::move(*partials)};
    return chain;
  }
};

std::unique_ptr<cudf::column> longs(std::vector<std::optional<std::int64_t>> const& values)
{
  auto stream = cudf::get_default_stream();
  std::vector<std::int64_t> data;
  std::vector<cudf::bitmask_type> mask(
    cudf::bitmask_allocation_size_bytes(values.size()) / sizeof(cudf::bitmask_type), 0);
  cudf::size_type nulls = 0;
  for (std::size_t row = 0; row < values.size(); ++row) {
    data.push_back(values[row].value_or(0));
    if (values[row]) {
      mask[row / 32] |= cudf::bitmask_type{1} << (row % 32);
    } else {
      ++nulls;
    }
  }
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          static_cast<cudf::size_type>(values.size()),
                                          cudf::mask_state::UNALLOCATED,
                                          stream);
  cudaMemcpy(column->mutable_view().data<std::int64_t>(),
             data.data(),
             data.size() * sizeof(std::int64_t),
             cudaMemcpyHostToDevice);
  auto device_mask =
    cudf::create_null_mask(column->size(), cudf::mask_state::UNINITIALIZED, stream);
  cudaMemcpy(device_mask.data(),
             mask.data(),
             mask.size() * sizeof(cudf::bitmask_type),
             cudaMemcpyHostToDevice);
  column->set_null_mask(std::move(device_mask), nulls);
  stream.sync();
  return column;
}

/// A column's values on the host, std::nullopt where they are NULL.
template <typename T>
std::vector<std::optional<T>> host_values(cudf::column_view const& column)
{
  std::vector<T> data(column.size());
  cudaMemcpy(data.data(), column.data<T>(), data.size() * sizeof(T), cudaMemcpyDeviceToHost);
  std::vector<cudf::bitmask_type> mask(
    cudf::bitmask_allocation_size_bytes(column.size() + column.offset()) /
    sizeof(cudf::bitmask_type));
  if (column.nullable()) {
    cudaMemcpy(mask.data(),
               column.null_mask(),
               mask.size() * sizeof(cudf::bitmask_type),
               cudaMemcpyDeviceToHost);
  }
  std::vector<std::optional<T>> values;
  for (cudf::size_type row = 0; row < column.size(); ++row) {
    auto const bit = row + column.offset();
    bool const valid =
      !column.nullable() || (mask[bit / 32] >> (bit % 32) & cudf::bitmask_type{1}) != 0;
    values.push_back(valid ? std::optional<T>(data[row]) : std::nullopt);
  }
  return values;
}

std::unique_ptr<cudf::column> doubles(std::vector<double> const& values)
{
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT64},
                                          static_cast<cudf::size_type>(values.size()));
  cudaMemcpy(column->mutable_view().data<double>(),
             values.data(),
             values.size() * sizeof(double),
             cudaMemcpyHostToDevice);
  return column;
}

/// A DECIMAL(15,2) column of @p unscaled values, as cuDF holds one: 64 bits at scale -2.
std::unique_ptr<cudf::column> decimals(std::vector<std::int64_t> const& unscaled)
{
  auto column = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                              static_cast<cudf::size_type>(unscaled.size()));
  cudaMemcpy(column->mutable_view().data<std::int64_t>(),
             unscaled.data(),
             unscaled.size() * sizeof(std::int64_t),
             cudaMemcpyHostToDevice);
  return column;
}

/// A null mask with a bit set for each row @p valid says holds a value, and how many do not.
std::pair<sirius::bitmask_buffer, cudf::size_type> null_mask_of(std::vector<bool> const& valid)
{
  std::vector<cudf::bitmask_type> mask(
    cudf::bitmask_allocation_size_bytes(valid.size()) / sizeof(cudf::bitmask_type), 0);
  cudf::size_type nulls = 0;
  for (std::size_t row = 0; row < valid.size(); ++row) {
    if (valid[row]) {
      mask[row / 32] |= cudf::bitmask_type{1} << (row % 32);
    } else {
      ++nulls;
    }
  }
  auto stream      = cudf::get_default_stream();
  auto device_mask = cudf::create_null_mask(
    static_cast<cudf::size_type>(valid.size()), cudf::mask_state::UNINITIALIZED, stream);
  cudaMemcpy(device_mask.data(),
             mask.data(),
             mask.size() * sizeof(cudf::bitmask_type),
             cudaMemcpyHostToDevice);
  stream.sync();
  return {std::move(device_mask), nulls};
}

/// A strings column as cuDF holds one: 32-bit offsets into its chars, NULL where @p values is.
std::unique_ptr<cudf::column> strings(std::vector<std::optional<std::string>> const& values)
{
  auto stream = cudf::get_default_stream();
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  std::vector<bool> valid;
  for (auto const& text : values) {
    chars += text.value_or("");
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
    valid.push_back(text.has_value());
  }
  auto offsets_column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                                  static_cast<cudf::size_type>(offsets.size()));
  cudaMemcpy(offsets_column->mutable_view().data<std::int32_t>(),
             offsets.data(),
             offsets.size() * sizeof(std::int32_t),
             cudaMemcpyHostToDevice);
  rmm::device_buffer chars_buffer(chars.data(), chars.size(), stream);
  auto [mask, nulls] = null_mask_of(valid);
  stream.sync();
  return cudf::make_strings_column(static_cast<cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(chars_buffer),
                                   nulls,
                                   std::move(mask));
}

std::vector<std::optional<std::string>> host_strings(cudf::column_view const& column)
{
  auto stream = cudf::get_default_stream();
  cudf::strings_column_view strings(column);
  auto offsets = host_values<std::int32_t>(strings.offsets());
  std::string chars(static_cast<std::size_t>(strings.chars_size(stream)), '\0');
  cudaMemcpy(chars.data(), strings.chars_begin(stream), chars.size(), cudaMemcpyDeviceToHost);
  std::vector<cudf::bitmask_type> mask(
    cudf::bitmask_allocation_size_bytes(column.size() + column.offset()) /
    sizeof(cudf::bitmask_type));
  if (column.nullable()) {
    cudaMemcpy(mask.data(),
               column.null_mask(),
               mask.size() * sizeof(cudf::bitmask_type),
               cudaMemcpyDeviceToHost);
  }
  std::vector<std::optional<std::string>> values;
  for (cudf::size_type row = 0; row < column.size(); ++row) {
    auto const bit = row + column.offset();
    bool const valid =
      !column.nullable() || (mask[bit / 32] >> (bit % 32) & cudf::bitmask_type{1}) != 0;
    auto const first = static_cast<std::size_t>(*offsets[bit]);
    auto const last  = static_cast<std::size_t>(*offsets[bit + 1]);
    values.push_back(valid ? std::optional(chars.substr(first, last - first)) : std::nullopt);
  }
  return values;
}

/// A DATE column of days from 1970-01-01, as cuDF holds one, NULL where @p days is.
std::unique_ptr<cudf::column> dates(std::vector<std::optional<std::int32_t>> const& days)
{
  std::vector<std::int32_t> data;
  std::vector<bool> valid;
  for (auto const& day : days) {
    data.push_back(day.value_or(0));
    valid.push_back(day.has_value());
  }
  auto column = cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                            static_cast<cudf::size_type>(days.size()));
  cudaMemcpy(column->mutable_view().data<std::int32_t>(),
             data.data(),
             data.size() * sizeof(std::int32_t),
             cudaMemcpyHostToDevice);
  auto [mask, nulls] = null_mask_of(valid);
  column->set_null_mask(std::move(mask), nulls);
  return column;
}

template <typename T>
T scalar_at(cudf::column_view const& column)
{
  REQUIRE(column.size() == 1);
  REQUIRE_FALSE(column.has_nulls());
  T value;
  cudaMemcpy(&value, column.data<T>(), sizeof(T), cudaMemcpyDeviceToHost);
  return value;
}

}  // namespace

TEST_CASE("write_meld_plan writes a filter, a projection and aggregates that Meld runs",
          "[meld_plan_writer]")
{
  filtered_aggregates query;
  std::string why;
  auto plan = sirius::meld::write_meld_plan(query.chain(), why);
  INFO(why);
  REQUIRE(plan);
  CHECK(plan->column_names == std::vector<std::string>{"c0", "c1"});

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  auto const f64_type = cudf::data_type{cudf::type_id::FLOAT64};
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{
          f64_type, cudf::data_type{cudf::type_id::INT64}, f64_type, f64_type});

  auto x = doubles({1.0, 30.0, 2.5, 40.0});
  auto y = doubles({16.0, 0.0625, 32.0, 64.0});
  cudf::table_view batch({x->view(), y->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  // Rows 0, 1 and 2 pass; row 3 has neither. After the swap, sum and min read x, max reads y.
  CHECK(scalar_at<double>(answer->view().column(0)) == 1.0 + 30.0 + 2.5);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 3);
  CHECK(scalar_at<double>(answer->view().column(2)) == 1.0);
  CHECK(scalar_at<double>(answer->view().column(3)) == 32.0);
}

TEST_CASE("write_meld_plan writes a NOT that Meld runs", "[meld_plan_writer]")
{
  ast::unary_op negation;
  negation.op    = ast::unary_op::kind::op_not;
  negation.child = less_than(ref(0), literal(24.0));
  ast::node filter(std::move(negation));
  sirius::meld::meld_chain chain;
  chain.input_types = {f64};
  chain.steps.emplace_back(sirius::meld::meld_chain::filter{&filter});
  chain.aggregate = {{}, {{kind::sum, 0}, {kind::count_star}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);

  auto x = doubles({1.0, 30.0, 2.5, 40.0});
  cudf::table_view batch({x->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(scalar_at<double>(answer->view().column(0)) == 30.0 + 40.0);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 2);
}

TEST_CASE("write_meld_plan writes an IS NULL and an IS NOT NULL that Meld runs",
          "[meld_plan_writer]")
{
  // The sum of x and the count of the rows whose k is NULL, or is not.
  auto const i64 = logical_type::make(type_id::BIGINT);
  auto k         = longs({1, std::nullopt, 3, std::nullopt});
  auto x         = doubles({1.0, 20.0, 3.0, 40.0});
  cudf::table_view batch({k->view(), x->view()});
  auto run = [&](ast::unary_op::kind test) {
    ast::unary_op tested;
    tested.op    = test;
    tested.child = ref(0, i64);
    ast::node filter(std::move(tested));
    sirius::meld::meld_chain chain;
    chain.input_types = {i64, f64};
    chain.steps.emplace_back(sirius::meld::meld_chain::filter{&filter});
    chain.aggregate = {{}, {{kind::sum, 1}, {kind::count_star}}};
    std::string why;
    auto plan = sirius::meld::write_meld_plan(chain, why);
    INFO(why);
    REQUIRE(plan);
    auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
    INFO(plan->text);
    INFO(why);
    REQUIRE(unit);
    auto answer =
      unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    return std::pair{scalar_at<double>(answer->view().column(0)),
                     scalar_at<std::int64_t>(answer->view().column(1))};
  };
  CHECK(run(ast::unary_op::kind::op_is_null) == std::pair{20.0 + 40.0, std::int64_t{2}});
  CHECK(run(ast::unary_op::kind::op_is_not_null) == std::pair{1.0 + 3.0, std::int64_t{2}});
}

TEST_CASE("write_meld_plan writes a Q6 of doubles that Meld runs", "[meld_plan_writer]")
{
  q6 query;
  std::string why;
  auto plan = sirius::meld::write_meld_plan(query.chain(), why);
  INFO(why);
  REQUIRE(plan);
  CHECK(plan->column_names == std::vector<std::string>{"c0", "c1", "c2"});

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  // SUM, COUNT(*), and AVG as its SUM and its COUNT, as Sirius's partials are.
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::FLOAT64},
                                     cudf::data_type{cudf::type_id::INT64},
                                     cudf::data_type{cudf::type_id::FLOAT64},
                                     cudf::data_type{cudf::type_id::INT64}});

  auto quantity = doubles({1.0, 30.0, 2.5, 4.0, 8.0});
  auto price    = doubles({16.0, 2.0, 32.0, 64.0, 128.0});
  auto discount = doubles({0.0625, 0.125, 0.125, 0.25, 0.09375});
  cudf::table_view batch({quantity->view(), price->view(), discount->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  // Rows 0, 2 and 4 pass; row 1 has too many, row 3 too much off.
  double const kept_sum = 16.0 * 0.0625 + 32.0 * 0.125 + 128.0 * 0.09375;
  CHECK(scalar_at<double>(answer->view().column(0)) == kept_sum);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 3);
  CHECK(scalar_at<double>(answer->view().column(2)) == kept_sum);
  CHECK(scalar_at<std::int64_t>(answer->view().column(3)) == 3);
}

TEST_CASE("write_meld_plan writes a Q6 of decimals that Meld runs", "[meld_plan_writer]")
{
  // WHERE quantity < 24 AND discount BETWEEN 0.05 AND 0.07, then sum(price * discount), over
  // (quantity, price, discount) of DECIMAL(15,2), as DuckDB binds TPC-H's Q6.
  auto const money   = logical_type::make_decimal(15, 2);
  auto const product = logical_type::make_decimal(30, 4);
  auto decimal       = [&](std::int64_t unscaled) {
    return std::make_unique<ast::node>(
      ast::constant(sirius::value{sirius::decimal64{unscaled, 2}}, money));
  };
  ast::between range;
  range.input = ref(2, money);
  range.lower = decimal(5);
  range.upper = decimal(7);
  ast::conjunction both;
  both.op = ast::conjunction::kind::op_and;
  both.children.push_back(less_than(ref(0, money), decimal(2400)));
  both.children.push_back(std::make_unique<ast::node>(std::move(range)));
  ast::node filter(std::move(both));
  std::vector<std::unique_ptr<ast::node>> factors;
  factors.push_back(ref(1, money));
  factors.push_back(ref(2, money));
  ast::node revenue(ast::function_call(sirius::function_id::mul, std::move(factors), product));

  sirius::meld::meld_chain chain;
  chain.input_types = {money, money, money};
  chain.steps.emplace_back(sirius::meld::meld_chain::filter{&filter});
  chain.steps.emplace_back(sirius::meld::meld_chain::projection{{&revenue}});
  chain.aggregate = {{}, {{kind::sum, 0}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  // The sum of DECIMAL(30,4) is a DECIMAL(38,4), which cuDF holds in 128 bits at scale -4.
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::DECIMAL128, -4}});

  auto quantity = decimals({1700, 3600, 800, 2800, 200});
  auto price    = decimals({1795455, 4598316, 1021096, 3962034, 261842});
  auto discount = decimals({6, 9, 5, 7, 5});
  cudf::table_view batch({quantity->view(), price->view(), discount->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  // Rows 0, 2 and 4 pass; rows 1 and 3 have too many. The total is exact.
  CHECK(scalar_at<__int128_t>(answer->view().column(0)) ==
        __int128_t{1795455} * 6 + __int128_t{1021096} * 5 + __int128_t{261842} * 5);
}

TEST_CASE("write_meld_plan says why it refuses a decimal literal of another scale than its type",
          "[meld_plan_writer]")
{
  auto const money  = logical_type::make_decimal(15, 2);
  auto const filter = less_than(
    ref(0, money),
    std::make_unique<ast::node>(ast::constant(sirius::value{sirius::decimal64{24, 1}}, money)));
  sirius::meld::meld_chain chain;
  chain.input_types = {money};
  chain.steps.emplace_back(sirius::meld::meld_chain::filter{filter.get()});
  chain.aggregate = {{}, {{kind::sum, 0}}};
  std::string why;
  CHECK_FALSE(sirius::meld::write_meld_plan(chain, why));
  CHECK(why.find("decimal literal of scale 1") != std::string::npos);
}

TEST_CASE("write_meld_plan writes a decimal product capped at 38 digits that Meld checks",
          "[meld_plan_writer]")
{
  // SELECT 100.00 * x, over x of DECIMAL(38,4): DuckDB caps the product's 43 digits at 38.
  auto const wide = logical_type::make_decimal(38, 4);
  std::vector<std::unique_ptr<ast::node>> factors;
  factors.push_back(std::make_unique<ast::node>(
    ast::constant(sirius::value{sirius::decimal32{10000, 2}}, logical_type::make_decimal(5, 2))));
  factors.push_back(ref(0, wide));
  ast::node scaled(ast::function_call(
    sirius::function_id::mul, std::move(factors), logical_type::make_decimal(38, 6)));
  sirius::meld::meld_chain chain;
  chain.input_types = {wide};
  chain.steps.emplace_back(sirius::meld::meld_chain::projection{{&scaled}});
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::DECIMAL128, -6}});

  auto const stream = cudf::get_default_stream();
  auto run_over     = [&](std::vector<__int128_t> const& unscaled) {
    auto x = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL128, -4},
                                           static_cast<cudf::size_type>(unscaled.size()));
    cudaMemcpy(x->mutable_view().data<__int128_t>(),
               unscaled.data(),
               unscaled.size() * sizeof(__int128_t),
               cudaMemcpyHostToDevice);
    cudf::table_view batch({x->view()});
    return unit->run(batch, stream, cudf::get_current_device_resource_ref());
  };
  __int128_t const ten_to_32 = __int128_t{10000000000000000} * 10000000000000000;

  // 32 digits times 100.00 is 36, which fit.
  auto answer = run_over({123456, -(ten_to_32 - 1)});
  CHECK(
    host_values<__int128_t>(answer->view().column(0)) ==
    std::vector<std::optional<__int128_t>>{__int128_t{123456} * 10000, -(ten_to_32 - 1) * 10000});

  // 38 digits times 100.00 come to 42, which do not, and DuckDB raises the overflow.
  CHECK_THROWS_AS(run_over({1, ten_to_32 * 100000}), sirius::not_implemented_exception);
}

TEST_CASE("write_meld_plan writes integer arithmetic that Meld checks", "[meld_plan_writer]")
{
  // SELECT x + y, x * y, over INTEGERs x and y.
  auto const integer = logical_type::make(type_id::INTEGER);
  auto arithmetic    = [&](sirius::function_id id) {
    std::vector<std::unique_ptr<ast::node>> operands;
    operands.push_back(ref(0, integer));
    operands.push_back(ref(1, integer));
    return ast::node(ast::function_call(id, std::move(operands), integer));
  };
  ast::node sum     = arithmetic(sirius::function_id::add);
  ast::node product = arithmetic(sirius::function_id::mul);
  sirius::meld::meld_chain chain;
  chain.input_types = {integer, integer};
  chain.steps.emplace_back(sirius::meld::meld_chain::projection{{&sum, &product}});
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  auto const i32_type = cudf::data_type{cudf::type_id::INT32};
  CHECK(unit->answer_types() == std::vector<cudf::data_type>{i32_type, i32_type});

  auto const stream = cudf::get_default_stream();
  auto run_over     = [&](std::vector<std::optional<std::int64_t>> const& xs,
                      std::vector<std::optional<std::int64_t>> const& ys) {
    auto x = cudf::cast(longs(xs)->view(), i32_type, stream);
    auto y = cudf::cast(longs(ys)->view(), i32_type, stream);
    cudf::table_view batch({x->view(), y->view()});
    return unit->run(batch, stream, cudf::get_current_device_resource_ref());
  };

  // Up to the limits of an INTEGER, and a NULL that would overflow were it a value.
  auto answer = run_over({2147483646, -46341, std::nullopt}, {1, 46340, 2147483647});
  CHECK(host_values<std::int32_t>(answer->view().column(0)) ==
        std::vector<std::optional<std::int32_t>>{2147483647, -1, std::nullopt});
  CHECK(host_values<std::int32_t>(answer->view().column(1)) ==
        std::vector<std::optional<std::int32_t>>{2147483646, -2147441940, std::nullopt});

  // One past, and DuckDB raises the overflow.
  CHECK_THROWS_AS(run_over({1, 2147483647}, {1, 1}), sirius::not_implemented_exception);
  CHECK_THROWS_AS(run_over({1, 65536}, {1, 65536}), sirius::not_implemented_exception);
}

TEST_CASE("write_meld_plan does not hand Meld a sum of BIGINT", "[meld_plan_writer]")
{
  sirius::meld::meld_chain chain;
  chain.input_types = {logical_type::make(type_id::BIGINT)};
  chain.aggregate   = {{}, {{kind::sum, 0}}};
  std::string why;
  CHECK_FALSE(sirius::meld::write_meld_plan(chain, why));
  CHECK(why.find("BIGINT") != std::string::npos);
}

TEST_CASE("write_meld_plan does not hand Meld a physical carrier", "[meld_plan_writer]")
{
  ast::cast restore;
  restore.child       = ref(0, logical_type::make(type_id::SMALLINT));
  restore.target_type = logical_type::make(type_id::INTEGER);
  restore.kind        = ast::cast_kind::carrier_restore;
  ast::node restored(std::move(restore));
  sirius::meld::meld_chain chain;
  chain.input_types = {logical_type::make(type_id::SMALLINT)};
  chain.steps.emplace_back(sirius::meld::meld_chain::projection{{&restored}});
  chain.aggregate = {{}, {{kind::count_star}}};
  std::string why;
  CHECK_FALSE(sirius::meld::write_meld_plan(chain, why));
  CHECK(why.find("carrier") != std::string::npos);
}

TEST_CASE("write_meld_plan writes a grouped aggregate that Meld runs", "[meld_plan_writer]")
{
  // SELECT k, sum(x), count(*), max(x) WHERE x < 24 GROUP BY k, over (x, k).
  auto filter = less_than(ref(0), literal(24.0));
  sirius::meld::meld_chain chain;
  chain.input_types = {f64, logical_type::make(type_id::BIGINT)};
  chain.steps.emplace_back(sirius::meld::meld_chain::filter{filter.get()});
  chain.aggregate = {{1}, {{kind::sum, 0}, {kind::count_star}, {kind::max, 0}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  auto const f64_type = cudf::data_type{cudf::type_id::FLOAT64};
  auto const i64_type = cudf::data_type{cudf::type_id::INT64};
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{i64_type, f64_type, i64_type, f64_type});

  auto x = doubles({1.0, 2.0, 4.0, 8.0, 30.0, 16.0, 0.5});
  auto k = longs({7, 3, 7, std::nullopt, 3, std::nullopt, 7});
  cudf::table_view batch({x->view(), k->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  // Row 4 has too much; the NULL keys are a group of their own.
  struct group {
    double sum;
    std::int64_t count;
    double max;
    bool operator==(group const&) const = default;
  };
  auto keys   = host_values<std::int64_t>(answer->view().column(0));
  auto sums   = host_values<double>(answer->view().column(1));
  auto counts = host_values<std::int64_t>(answer->view().column(2));
  auto maxes  = host_values<double>(answer->view().column(3));
  std::map<std::optional<std::int64_t>, group> groups;
  for (std::size_t row = 0; row < keys.size(); ++row) {
    REQUIRE(sums[row]);
    REQUIRE(counts[row]);
    REQUIRE(maxes[row]);
    groups[keys[row]] = {*sums[row], *counts[row], *maxes[row]};
  }
  CHECK(groups == std::map<std::optional<std::int64_t>, group>{
                    {7, {5.5, 3, 4.0}}, {3, {2.0, 1, 2.0}}, {std::nullopt, {24.0, 2, 16.0}}});
}

TEST_CASE("write_meld_plan writes a grouped sum of integers that adds up in 64 bits",
          "[meld_plan_writer]")
{
  // SELECT k, sum(x) GROUP BY k, over (x, k), x an INTEGER.
  sirius::meld::meld_chain chain;
  chain.input_types = {logical_type::make(type_id::INTEGER), logical_type::make(type_id::BIGINT)};
  chain.aggregate   = {{1}, {{kind::sum, 0}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  auto const i64_type = cudf::data_type{cudf::type_id::INT64};
  CHECK(unit->answer_types() == std::vector<cudf::data_type>{i64_type, i64_type});

  auto const stream = cudf::get_default_stream();
  auto x            = cudf::cast(longs({2000000000, 2000000000, std::nullopt, 5})->view(),
                      cudf::data_type{cudf::type_id::INT32},
                      stream);
  auto k            = longs({1, 1, 1, 2});
  cudf::table_view batch({x->view(), k->view()});
  auto answer = unit->run(batch, stream, cudf::get_current_device_resource_ref());

  auto keys = host_values<std::int64_t>(answer->view().column(0));
  auto sums = host_values<std::int64_t>(answer->view().column(1));
  std::map<std::optional<std::int64_t>, std::optional<std::int64_t>> groups;
  for (std::size_t row = 0; row < keys.size(); ++row) {
    groups[keys[row]] = sums[row];
  }
  CHECK(groups == std::map<std::optional<std::int64_t>, std::optional<std::int64_t>>{
                    {1, 4000000000}, {2, 5}});
}

TEST_CASE("write_meld_plan writes a grouping of no measures that Meld runs", "[meld_plan_writer]")
{
  // The distinct pairs of k and x, over (x, k), that a COUNT(DISTINCT x) GROUP BY k counts.
  sirius::meld::meld_chain chain;
  chain.input_types = {logical_type::make(type_id::BIGINT), logical_type::make(type_id::BIGINT)};
  chain.aggregate   = {{1, 0}, {}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  auto const i64_type = cudf::data_type{cudf::type_id::INT64};
  CHECK(unit->answer_types() == std::vector<cudf::data_type>{i64_type, i64_type});

  auto x = longs({10, 10, std::nullopt, 20, 30, std::nullopt});
  auto k = longs({1, 1, 1, 2, 1, 1});
  cudf::table_view batch({x->view(), k->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  auto keys   = host_values<std::int64_t>(answer->view().column(0));
  auto values = host_values<std::int64_t>(answer->view().column(1));
  std::set<std::pair<std::optional<std::int64_t>, std::optional<std::int64_t>>> pairs;
  for (std::size_t row = 0; row < keys.size(); ++row) {
    pairs.insert({keys[row], values[row]});
  }
  CHECK(keys.size() == 4);
  CHECK(pairs == std::set<std::pair<std::optional<std::int64_t>, std::optional<std::int64_t>>>{
                   {1, 10}, {1, 30}, {1, std::nullopt}, {2, 20}});
}

TEST_CASE("write_meld_plan does not hand Meld a floating point key", "[meld_plan_writer]")
{
  sirius::meld::meld_chain chain;
  chain.input_types = {f64};
  chain.aggregate   = {{0}, {{kind::count_star}}};
  std::string why;
  CHECK_FALSE(sirius::meld::write_meld_plan(chain, why));
  CHECK(why.find("floating point key") != std::string::npos);
}

TEST_CASE("write_meld_plan writes a grouping by strings that Meld runs", "[meld_plan_writer]")
{
  // SELECT flag, status, sum(x) GROUP BY flag, status, over (x, flag, status).
  auto const varchar = logical_type::make(type_id::VARCHAR);
  sirius::meld::meld_chain chain;
  chain.input_types = {f64, varchar, varchar};
  chain.aggregate   = {{1, 2}, {{kind::sum, 0}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);

  auto x      = doubles({1.0, 2.0, 4.0, 8.0, 16.0, 32.0});
  auto flag   = strings({"A", "N", "A", std::nullopt, "N", "longer than eight"});
  auto status = strings({"F", "O", "F", "O", "F", "F"});
  cudf::table_view batch({x->view(), flag->view(), status->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  using key  = std::pair<std::optional<std::string>, std::optional<std::string>>;
  auto flags = host_strings(answer->view().column(0));
  auto stats = host_strings(answer->view().column(1));
  auto sums  = host_values<double>(answer->view().column(2));
  std::map<key, double> groups;
  for (std::size_t row = 0; row < flags.size(); ++row) {
    REQUIRE(sums[row]);
    groups[{flags[row], stats[row]}] = *sums[row];
  }
  CHECK(groups == std::map<key, double>{{{"A", "F"}, 5.0},
                                        {{"N", "O"}, 2.0},
                                        {{"N", "F"}, 16.0},
                                        {{std::nullopt, "O"}, 8.0},
                                        {{"longer than eight", "F"}, 32.0}});
}

TEST_CASE("meld_unit reads strings cuDF holds through 64-bit offsets", "[meld_plan_writer]")
{
  auto const varchar = logical_type::make(type_id::VARCHAR);
  sirius::meld::meld_chain chain;
  chain.input_types = {f64, varchar};
  chain.aggregate   = {{1}, {{kind::sum, 0}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(why);
  REQUIRE(unit);

  // The rows the batch reads start past where 32-bit offsets reach, after a first row whose
  // characters are left uninitialized.
  auto stream                       = cudf::get_default_stream();
  std::int64_t const base           = std::int64_t{1} << 31;
  std::vector<std::int64_t> offsets = {0, base + 1, base + 2, base + 4};
  auto offsets_column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                                  static_cast<cudf::size_type>(offsets.size()));
  cudaMemcpy(offsets_column->mutable_view().data<std::int64_t>(),
             offsets.data(),
             offsets.size() * sizeof(std::int64_t),
             cudaMemcpyHostToDevice);
  std::string const chars = "XANO";
  rmm::device_buffer chars_buffer(static_cast<std::size_t>(base) + chars.size(), stream);
  stream.sync();
  cudaMemcpy(static_cast<char*>(chars_buffer.data()) + base,
             chars.data(),
             chars.size(),
             cudaMemcpyHostToDevice);
  stream.sync();
  auto flag =
    cudf::make_strings_column(3,
                              std::move(offsets_column),
                              std::move(chars_buffer),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream));
  auto x = doubles({64.0, 1.0, 2.0});
  // Past the first row, so that the offsets are read from where the batch starts in them.
  auto const batch =
    cudf::slice(cudf::table_view(std::vector<cudf::column_view>{x->view(), flag->view()}), {1, 3})
      .front();
  auto answer = unit->run(batch, stream, cudf::get_current_device_resource_ref());

  auto flags = host_strings(answer->view().column(0));
  auto sums  = host_values<double>(answer->view().column(1));
  std::map<std::optional<std::string>, double> groups;
  for (std::size_t row = 0; row < flags.size(); ++row) {
    REQUIRE(sums[row]);
    groups[flags[row]] = *sums[row];
  }
  CHECK(groups == std::map<std::optional<std::string>, double>{{"A", 1.0}, {"NO", 2.0}});
}

TEST_CASE("write_meld_plan writes rows of strings that Meld answers", "[meld_plan_writer]")
{
  // SELECT flag, x * x WHERE x < 20, over (x, flag).
  auto const varchar = logical_type::make(type_id::VARCHAR);
  auto filter        = less_than(ref(0), literal(20.0));
  auto flag_of       = ref(1, varchar);
  std::vector<std::unique_ptr<ast::node>> factors;
  factors.push_back(ref(0));
  factors.push_back(ref(0));
  auto square = std::make_unique<ast::node>(
    ast::function_call(sirius::function_id::mul, std::move(factors), f64));
  sirius::meld::meld_chain chain;
  chain.input_types = {f64, varchar};
  chain.steps.emplace_back(sirius::meld::meld_chain::filter{filter.get()});
  chain.steps.emplace_back(sirius::meld::meld_chain::projection{{flag_of.get(), square.get()}});
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  CHECK(plan->text.find("meld.aggregate") == std::string::npos);

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::STRING},
                                     cudf::data_type{cudf::type_id::FLOAT64}});

  auto x    = doubles({1.0, 2.0, 4.0, 8.0, 16.0, 32.0});
  auto flag = strings({"A", "N", "longer than eight", std::nullopt, "N", "F"});
  cudf::table_view batch({x->view(), flag->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  using row    = std::pair<std::optional<std::string>, std::optional<double>>;
  auto flags   = host_strings(answer->view().column(0));
  auto squares = host_values<double>(answer->view().column(1));
  REQUIRE(flags.size() == squares.size());
  std::multiset<row> rows;
  for (std::size_t at = 0; at < flags.size(); ++at) {
    rows.insert({flags[at], squares[at]});
  }
  CHECK(rows ==
        std::multiset<row>{
          {"A", 1.0}, {"N", 4.0}, {"longer than eight", 16.0}, {std::nullopt, 64.0}, {"N", 256.0}});
}

TEST_CASE("write_meld_plan writes rows of BOOLEANs that Meld answers", "[meld_plan_writer]")
{
  // SELECT k < 3, over (k), past the eight rows a byte of Meld's bits holds.
  auto const i64 = logical_type::make(type_id::BIGINT);
  ast::comparison below;
  below.op    = sirius::comparison_type::lt;
  below.left  = ref(0, i64);
  below.right = std::make_unique<ast::node>(ast::constant(sirius::value{std::int64_t{3}}, i64));
  ast::node less{std::move(below)};
  sirius::meld::meld_chain chain;
  chain.input_types = {i64};
  chain.steps.emplace_back(sirius::meld::meld_chain::projection{{&less}});
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);

  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  CHECK(unit->answer_types() ==
        std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::BOOL8}});

  auto k = longs({1, 5, std::nullopt, 2, 3, 0, 9, 4, 1, std::nullopt, 7, 2});
  cudf::table_view batch({k->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  std::multiset<std::optional<bool>> marks;
  for (auto mark : host_values<std::uint8_t>(answer->view().column(0))) {
    marks.insert(mark ? std::optional<bool>(*mark != 0) : std::nullopt);
  }
  CHECK(
    marks ==
    std::multiset<std::optional<bool>>{
      true, false, std::nullopt, true, false, true, false, false, true, std::nullopt, false, true});
}

TEST_CASE("meld_unit reads a BOOLEAN column of a batch, which cuDF holds a byte a row",
          "[meld_plan_writer]")
{
  // The sum of x and the count of the rows whose flag is true.
  auto const boolean = logical_type::make(type_id::BOOLEAN);
  ast::node filter(ast::reference{0U, boolean});
  sirius::meld::meld_chain chain;
  chain.input_types = {boolean, f64};
  chain.steps.emplace_back(sirius::meld::meld_chain::filter{&filter});
  chain.aggregate = {{}, {{kind::sum, 1}, {kind::count_star}}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);

  std::vector<std::uint8_t> const flags = {1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1};
  std::vector<bool> const valid         = {
    true, true, true, true, true, false, true, true, true, true, false, true, true};
  auto stream = cudf::get_default_stream();
  auto flag   = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::BOOL8},
                                            static_cast<cudf::size_type>(flags.size()));
  cudaMemcpy(
    flag->mutable_view().data<std::uint8_t>(), flags.data(), flags.size(), cudaMemcpyHostToDevice);
  auto [mask, nulls] = null_mask_of(valid);
  flag->set_null_mask(std::move(mask), nulls);
  auto x =
    doubles({1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0});
  // Past the first three rows, so that the flags start within a byte of the bits Meld reads, and
  // past the eight rows a byte holds.
  auto const batch =
    cudf::slice(cudf::table_view(std::vector<cudf::column_view>{flag->view(), x->view()}), {3, 13})
      .front();
  auto answer = unit->run(batch, stream, cudf::get_current_device_resource_ref());
  CHECK(scalar_at<double>(answer->view().column(0)) == 8.0 + 64.0 + 256.0 + 2048.0 + 4096.0);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 5);
}

TEST_CASE("write_meld_plan writes an inner join that Meld runs", "[meld_plan_writer]")
{
  // SELECT x, y, x + y FROM batch JOIN build ON batch.k = build.k AND x < y, over (k, x) and
  // (k, y).
  auto const i64 = logical_type::make(type_id::BIGINT);
  sirius::join_condition same_key{ref(0, i64), ref(0, i64), sirius::comparison_type::equal};
  sirius::join_condition below{ref(1), ref(1), sirius::comparison_type::lt};
  std::vector<std::unique_ptr<ast::node>> terms;
  terms.push_back(ref(0));
  terms.push_back(ref(1));
  auto x_of  = ref(0);
  auto y_of  = ref(1);
  auto total = std::make_unique<ast::node>(
    ast::function_call(sirius::function_id::add, std::move(terms), f64));
  sirius::meld::meld_chain chain;
  chain.input_types = {i64, f64};
  chain.join        = {
    sirius::meld::meld_chain::join_kind::inner, {i64, f64}, {&same_key, &below}, {1}, {1}};
  chain.steps.emplace_back(
    sirius::meld::meld_chain::projection{{x_of.get(), y_of.get(), total.get()}});
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);

  auto unit =
    sirius::meld::meld_unit::check(plan->text, plan->column_names, plan->build_column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);

  auto probe_keys = longs({1, 2, 2, 3, std::nullopt, 5});
  auto x          = doubles({10.0, 20.0, 30.0, 40.0, 50.0, 60.0});
  auto build_keys = longs({2, 3, 3, std::nullopt, 7});
  auto y          = doubles({25.0, 45.0, 35.0, 99.0, 1.0});
  cudf::table_view batch({probe_keys->view(), x->view()});
  cudf::table_view build({build_keys->view(), y->view()});
  auto answer =
    unit->run(batch, build, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  using row = std::tuple<std::optional<double>, std::optional<double>, std::optional<double>>;
  auto xs   = host_values<double>(answer->view().column(0));
  auto ys   = host_values<double>(answer->view().column(1));
  auto sums = host_values<double>(answer->view().column(2));
  REQUIRE(xs.size() == ys.size());
  REQUIRE(xs.size() == sums.size());
  std::multiset<row> rows;
  for (std::size_t at = 0; at < xs.size(); ++at) {
    rows.insert({xs[at], ys[at], sums[at]});
  }
  CHECK(rows == std::multiset<row>{{20.0, 25.0, 45.0}, {40.0, 45.0, 85.0}});

  rmm::mr::limiting_resource_adaptor buffer{
    ::cuda::mr::any_device_resource{cudf::get_current_device_resource_ref()}, 1};
  CHECK_THROWS_AS(
    unit->build(build, cudf::get_default_stream(), ::cuda::mr::device_resource_ref{buffer}),
    rmm::out_of_memory);
}

TEST_CASE("write_meld_plan writes the joins beside the inner one that Meld runs",
          "[meld_plan_writer]")
{
  // The batch (k, x) against the build (k, y), on k = k or on k IS NOT DISTINCT FROM k.
  using join_kind = sirius::meld::meld_chain::join_kind;
  using rows      = std::multiset<std::pair<std::optional<double>, std::optional<double>>>;
  auto const i64  = logical_type::make(type_id::BIGINT);
  sirius::join_condition equal{ref(0, i64), ref(0, i64), sirius::comparison_type::equal};
  sirius::join_condition not_distinct{
    ref(0, i64), ref(0, i64), sirius::comparison_type::not_distinct_from};

  auto probe_keys = longs({1, 2, std::nullopt, 4});
  auto x          = doubles({10.0, 20.0, 30.0, 40.0});
  auto build_keys = longs({1, 1, 4, 5, std::nullopt});
  auto y          = doubles({100.0, 101.0, 400.0, 500.0, 900.0});
  cudf::table_view batch({probe_keys->view(), x->view()});
  cudf::table_view build({build_keys->view(), y->view()});

  // The batch's x, and the build's y or the mark, of what @p kind yields on @p condition.
  auto run = [&](join_kind kind, sirius::join_condition const& condition) {
    bool const yields_x = kind != join_kind::right_semi && kind != join_kind::right_anti;
    bool const yields_y = kind == join_kind::left || kind == join_kind::right ||
                          kind == join_kind::right_semi || kind == join_kind::right_anti;
    sirius::meld::meld_chain chain;
    chain.input_types = {i64, f64};
    chain.join        = {kind,
                         {i64, f64},
                         {&condition},
                  yields_x ? std::vector<std::uint32_t>{1} : std::vector<std::uint32_t>{},
                  yields_y ? std::vector<std::uint32_t>{1} : std::vector<std::uint32_t>{}};
           std::string why;
    auto plan = sirius::meld::write_meld_plan(chain, why);
    INFO(why);
    REQUIRE(plan);
    auto unit =
      sirius::meld::meld_unit::check(plan->text, plan->column_names, plan->build_column_names, why);
    INFO(plan->text);
    INFO(why);
    REQUIRE(unit);
    auto answer =
      unit->run(batch, build, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    auto const rows_answered = static_cast<std::size_t>(answer->num_rows());
    std::vector<std::optional<double>> xs(rows_answered);
    std::vector<std::optional<double>> second(rows_answered);
    if (yields_x) { xs = host_values<double>(answer->view().column(0)); }
    if (yields_y) {
      second = host_values<double>(answer->view().column(yields_x ? 1 : 0));
    } else if (kind == join_kind::mark) {
      CHECK(unit->answer_types().back() == cudf::data_type{cudf::type_id::BOOL8});
      auto marks = host_values<std::uint8_t>(answer->view().column(1));
      for (std::size_t at = 0; at < marks.size(); ++at) {
        if (marks[at]) { second[at] = *marks[at]; }
      }
    }
    rows answered;
    for (std::size_t at = 0; at < xs.size(); ++at) {
      answered.insert({xs[at], second[at]});
    }
    return answered;
  };

  CHECK(run(join_kind::semi, equal) == rows{{10.0, std::nullopt}, {40.0, std::nullopt}});
  CHECK(run(join_kind::anti, equal) == rows{{20.0, std::nullopt}, {30.0, std::nullopt}});
  CHECK(
    run(join_kind::left, equal) ==
    rows{{10.0, 100.0}, {10.0, 101.0}, {20.0, std::nullopt}, {30.0, std::nullopt}, {40.0, 400.0}});
  // A NULL is not distinct from a NULL, so the third row matches the build's last.
  CHECK(run(join_kind::semi, not_distinct) ==
        rows{{10.0, std::nullopt}, {30.0, std::nullopt}, {40.0, std::nullopt}});
  CHECK(run(join_kind::mark, not_distinct) ==
        rows{{10.0, 1.0}, {20.0, 0.0}, {30.0, 1.0}, {40.0, 1.0}});
  // NOT IN's NULLs: a row matching nothing compared NULL against the build's NULL key.
  CHECK(run(join_kind::mark, equal) ==
        rows{{10.0, 1.0}, {20.0, std::nullopt}, {30.0, std::nullopt}, {40.0, 1.0}});
  // The right kinds keep the build's rows instead.
  CHECK(
    run(join_kind::right, equal) ==
    rows{
      {10.0, 100.0}, {10.0, 101.0}, {40.0, 400.0}, {std::nullopt, 500.0}, {std::nullopt, 900.0}});
  CHECK(run(join_kind::right_semi, equal) ==
        rows{{std::nullopt, 100.0}, {std::nullopt, 101.0}, {std::nullopt, 400.0}});
  CHECK(run(join_kind::right_semi, not_distinct) == rows{{std::nullopt, 100.0},
                                                         {std::nullopt, 101.0},
                                                         {std::nullopt, 400.0},
                                                         {std::nullopt, 900.0}});
  CHECK(run(join_kind::right_anti, equal) == rows{{std::nullopt, 500.0}, {std::nullopt, 900.0}});
  CHECK(run(join_kind::right_anti, not_distinct) == rows{{std::nullopt, 500.0}});
}

TEST_CASE("write_meld_plan writes a join condition of IS DISTINCT FROM that Meld runs",
          "[meld_plan_writer]")
{
  // The batch (k, x) against the build (k, y), on k = k AND x IS DISTINCT FROM y, which a NULL
  // against a value holds of, where x <> y would be NULL.
  auto const i64 = logical_type::make(type_id::BIGINT);
  sirius::join_condition same_key{ref(0, i64), ref(0, i64), sirius::comparison_type::equal};
  sirius::join_condition distinct{ref(1, i64), ref(1, i64), sirius::comparison_type::distinct_from};
  auto probe_keys = longs({1, 1, 2, 3});
  auto x          = longs({10, std::nullopt, 20, 30});
  auto build_keys = longs({1, 1, 2, 3});
  auto y          = longs({10, std::nullopt, std::nullopt, 30});
  cudf::table_view batch({probe_keys->view(), x->view()});
  cudf::table_view build({build_keys->view(), y->view()});

  sirius::meld::meld_chain chain;
  chain.input_types = {i64, i64};
  chain.join        = {
    sirius::meld::meld_chain::join_kind::semi, {i64, i64}, {&same_key, &distinct}, {1}, {}};
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit =
    sirius::meld::meld_unit::check(plan->text, plan->column_names, plan->build_column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);
  auto answer =
    unit->run(batch, build, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  auto const kept = host_values<std::int64_t>(answer->view().column(0));
  CHECK(std::multiset<std::optional<std::int64_t>>(kept.begin(), kept.end()) ==
        std::multiset<std::optional<std::int64_t>>{10, std::nullopt, 20});
}

TEST_CASE("write_meld_plan does not hand Meld a join it would not hash", "[meld_plan_writer]")
{
  sirius::join_condition same{ref(0), ref(0), sirius::comparison_type::equal};
  sirius::meld::meld_chain chain;
  chain.input_types = {f64};
  chain.join        = {sirius::meld::meld_chain::join_kind::inner, {f64}, {&same}, {0}, {0}};
  std::string why;
  CHECK_FALSE(sirius::meld::write_meld_plan(chain, why));
  CHECK(why == "Meld hashes a join on integer, date and decimal keys only");
}

TEST_CASE("write_meld_plan writes the string and date predicates of TPC-H that Meld runs",
          "[meld_plan_writer]")
{
  // Over (type, comment, date, price), the sum of the price where each of these holds, as
  // DuckDB binds them in Q2, Q9, Q12, Q13, Q14, Q16, Q22 and Q7-Q9. A CASE without an ELSE is
  // NULL where no WHEN holds.
  auto const varchar = logical_type::make(type_id::VARCHAR);
  auto const bigint  = logical_type::make(type_id::BIGINT);
  auto const boolean = logical_type::make(type_id::BOOLEAN);
  auto text          = [&](std::string value) {
    return std::make_unique<ast::node>(ast::constant(sirius::value{std::move(value)}, varchar));
  };
  auto integer = [&](std::int64_t value) {
    return std::make_unique<ast::node>(ast::constant(sirius::value{value}, bigint));
  };
  auto function = [&](sirius::function_id id,
                      std::vector<std::unique_ptr<ast::node>> arguments,
                      logical_type type) {
    return std::make_unique<ast::node>(
      ast::function_call(id, std::move(arguments), std::move(type)));
  };
  auto args = [](auto... arguments) {
    std::vector<std::unique_ptr<ast::node>> list;
    (list.push_back(std::move(arguments)), ...);
    return list;
  };
  auto matches = [&](sirius::function_id id, std::uint32_t column, std::string pattern) {
    return function(id, args(ref(column, varchar), text(std::move(pattern))), boolean);
  };
  auto in_list = [&](
                   std::unique_ptr<ast::node> probe, std::vector<std::string> listed, bool not_in) {
    ast::in_list list;
    list.probe   = std::move(probe);
    list.negated = not_in;
    for (auto& value : listed) {
      list.values.push_back(text(std::move(value)));
    }
    return std::make_unique<ast::node>(std::move(list));
  };
  auto price_where = [&](std::unique_ptr<ast::node> condition, bool otherwise_zero) {
    std::vector<ast::case_expr::when_then> cases;
    cases.push_back({std::move(condition), ref(3)});
    return std::make_unique<ast::node>(
      ast::case_expr(std::move(cases), otherwise_zero ? literal(0.0) : nullptr, f64));
  };
  auto substring = [&](std::uint32_t column, std::int64_t offset, std::int64_t count) {
    return function(sirius::function_id::substring,
                    args(ref(column, varchar), integer(offset), integer(count)),
                    varchar);
  };
  ast::comparison in_1995;
  in_1995.op = sirius::comparison_type::equal;
  in_1995.left =
    function(sirius::function_id::year, args(ref(2, logical_type::make(type_id::DATE))), bigint);
  in_1995.right = integer(1995);

  std::vector<std::unique_ptr<ast::node>> projections;
  projections.push_back(price_where(matches(sirius::function_id::prefix, 0, "PROMO"), true));
  projections.push_back(
    price_where(matches(sirius::function_id::like, 1, "%special%requests%"), true));
  projections.push_back(price_where(matches(sirius::function_id::suffix, 0, "BRASS"), false));
  projections.push_back(price_where(matches(sirius::function_id::contains, 1, "green"), true));
  projections.push_back(price_where(std::make_unique<ast::node>(std::move(in_1995)), true));
  projections.push_back(
    price_where(in_list(ref(0, varchar), {"PROMO BRUSHED BRASS", "STANDARD"}, true), true));
  projections.push_back(price_where(matches(sirius::function_id::not_like, 1, "special%"), true));
  projections.push_back(price_where(in_list(substring(0, 1, 5), {"PROMO", "ECONO"}, false), true));
  projections.push_back(price_where(in_list(substring(1, 1, 2),
                                            {"\xC3\xBC"
                                             "b"},
                                            false),
                                    true));

  sirius::meld::meld_chain chain;
  chain.input_types = {varchar, varchar, logical_type::make(type_id::DATE), f64};
  sirius::meld::meld_chain::projection projected;
  for (auto const& projection : projections) {
    projected.expressions.push_back(projection.get());
  }
  chain.steps.emplace_back(std::move(projected));
  chain.aggregate.emplace();
  for (std::uint32_t column = 0; column < projections.size(); ++column) {
    chain.aggregate->partials.push_back({kind::sum, column});
  }
  std::string why;
  auto plan = sirius::meld::write_meld_plan(chain, why);
  INFO(why);
  REQUIRE(plan);
  auto unit = sirius::meld::meld_unit::check(plan->text, plan->column_names, why);
  INFO(plan->text);
  INFO(why);
  REQUIRE(unit);

  // 1995-01-01, 1994-12-31, 1995-12-31, 1996-02-29 and 1995-06-15.
  auto type    = strings({"PROMO BRUSHED BRASS",
                          "STANDARD POLISHED TIN",
                          "PROMO PLATED STEEL",
                          std::nullopt,
                          "ECONOMY BRASS",
                          "STANDARD"});
  auto comment = strings({"special requests",
                          "forest green",
                          "requests special",
                          "carefully special packages requests",
                          std::nullopt,
                          "\xC3\xBC"
                          "ber green"});
  auto date    = dates({9131, 9130, 9495, 9555, std::nullopt, 9296});
  auto price   = doubles({1.0, 2.0, 4.0, 8.0, 16.0, 32.0});
  cudf::table_view batch({type->view(), comment->view(), date->view(), price->view()});
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  // Row 3's type and row 4's comment and date are NULL, which match nothing, NOT IN included.
  std::vector<double> const expected{
    1 + 4, 1 + 8, 1 + 16, 2 + 32, 1 + 4 + 32, 2 + 4 + 16, 2 + 4 + 8 + 32, 1 + 4 + 16, 32};
  REQUIRE(answer->num_columns() == static_cast<cudf::size_type>(expected.size()));
  for (std::size_t column = 0; column < expected.size(); ++column) {
    INFO("measure " << column);
    CHECK(scalar_at<double>(answer->view().column(column)) == expected[column]);
  }
}

TEST_CASE("partials_of does not hand Meld a DISTINCT aggregate", "[meld_plan_writer]")
{
  std::vector<std::unique_ptr<ast::node>> arguments;
  arguments.push_back(ref(0));
  ast::aggregate count(sirius::aggregate_id::count,
                       std::move(arguments),
                       logical_type::make(type_id::BIGINT),
                       true,
                       {});
  std::string why;
  CHECK_FALSE(sirius::meld::partials_of({&count}, why));
  CHECK(why.find("DISTINCT") != std::string::npos);
}

TEST_CASE("partials_of does not hand Meld an ordered aggregate", "[meld_plan_writer]")
{
  // min(x ORDER BY y): the key y trails the argument x.
  std::vector<std::unique_ptr<ast::node>> arguments;
  arguments.push_back(ref(0));
  arguments.push_back(ref(1));
  ast::aggregate min(
    sirius::aggregate_id::min, std::move(arguments), f64, false, {ast::order_modifier{}});
  std::string why;
  CHECK_FALSE(sirius::meld::partials_of({&min}, why));
  CHECK(why.find("ordered") != std::string::npos);
}
