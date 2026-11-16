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

#include "op/sirius_physical_nested_loop_join.hpp"

#include <cuda/stream>

#include <memory>
#include <string>

namespace sirius::meld {

class meld_unit;

/**
 * @brief A nested loop join the planner makes under meld_units, whose rows a Meld unit answers
 * once the meld_units pass gives it one, in place of this join and the filters and projections it
 * absorbed above it.
 *
 * The planner makes it rather than the pass, since by the time the pass runs the logical operator
 * it is built from is gone and the partition inputs point into it. Without a unit it is the nested
 * loop join it derives from.
 */
class meld_nested_loop_join final : public op::sirius_physical_nested_loop_join {
 public:
  using op::sirius_physical_nested_loop_join::sirius_physical_nested_loop_join;

  /// Has @p unit answer each pair of left and right batches.
  void set_unit(std::shared_ptr<meld_unit const> unit) noexcept { _unit = std::move(unit); }

  [[nodiscard]] bool has_unit() const noexcept { return _unit != nullptr; }

  std::string get_name() const override;

  std::unique_ptr<op::operator_data> execute(const op::operator_data& input_data,
                                             ::cuda::stream_ref stream) override;

 private:
  std::shared_ptr<meld_unit const> _unit;
};

}  // namespace sirius::meld
