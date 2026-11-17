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

#pragma once

#include "op/sirius_physical_dense_count_join.hpp"

#include <cuda/stream>

#include <memory>
#include <string>

namespace sirius::meld {

class meld_unit;

/**
 * @brief A count join the planner makes under meld_units, whose tasks a Meld unit answers once the
 * meld_units pass gives it one, in place of both strategies, as a left join of the preserved
 * batches to the counted ones counted by the preserved key.
 *
 * The planner makes it rather than the pass, since the planner binds its partition inputs, which
 * the exchange holds on to, before the pass runs. Without a unit it is the count join it derives
 * from.
 */
class meld_dense_count_join final : public op::sirius_physical_dense_count_join {
 public:
  using op::sirius_physical_dense_count_join::sirius_physical_dense_count_join;

  /// Has @p unit answer each task's partitions, each whole.
  void set_unit(std::shared_ptr<meld_unit const> unit) noexcept { _unit = std::move(unit); }

  [[nodiscard]] bool has_unit() const noexcept { return _unit != nullptr; }

  std::string get_name() const override;

  std::unique_ptr<op::operator_data> execute(op::operator_data const& input_data,
                                             ::cuda::stream_ref stream) override;

 private:
  std::shared_ptr<meld_unit const> _unit;
};

}  // namespace sirius::meld
