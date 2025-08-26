/// This file is subject to the terms and conditions defined in
/// the 'LICENSE' file, which is part of this repository.

#pragma once

#include <ceres/dynamic_cost_function.h>
#include <ceres/internal/eigen.h>
#include <glog/logging.h>

#include <Eigen/Dense>
#include <map>
#include <memory>

namespace hyperion::ceres {

class PackedCostFunction final : public ::ceres::DynamicCostFunction {
 public:
  /// Definitions.
  using Size = std::int32_t;
  using Index = std::int32_t;
  using Offset = std::int32_t;
  using ParameterBlocks = std::vector<const double*>;
  using ParameterBlockSizes = std::vector<Size>;
  using JacobianBlocks = std::vector<double*>;

  PackedCostFunction(std::unique_ptr<CostFunction>&& cost_function, const ParameterBlocks& parameter_blocks)
      : wrapped_cost_function_{std::move(cost_function)} {
    set_num_residuals(wrapped_cost_function_->num_residuals());
    const auto& parameter_block_sizes = wrapped_cost_function_->parameter_block_sizes();
    layout_ = PackParameterBlocks(parameter_blocks, parameter_block_sizes);
    for (const auto& [original, index, offset] : layout_.descriptors) {
      if (original) {
        const auto& size_i = parameter_block_sizes[index];
        mutable_parameter_block_sizes()->push_back(size_i);
      }
    }
  }

  /// \brief See documentation of base class.
  /// \note Returns (tangent_dim x ambient_dim) Jacobians stored in row-major order.
auto Evaluate(const double* const* parameters, double* residuals, double** jacobians) const -> bool override {
  // ✅ 用列主序
  using J = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

  const auto& descriptors = layout_.descriptors;
  const auto  num_desc    = descriptors.size();
  DCHECK_EQ(num_desc, wrapped_cost_function_->parameter_block_sizes().size());

  // ✅ 早退时透传 jacobians
  if (layout_.num_indices == num_desc) {
    return wrapped_cost_function_->Evaluate(parameters, residuals, jacobians);
  }

  // 解包参数（注意：UnpackLayout 返回与 wrapped_cost_function_ 期望顺序一致的块）
  const auto unpacked_blocks     = UnpackLayout(parameters, layout_);
  const auto* unpacked_params    = unpacked_blocks.data();

  // 无雅可比：直接评估
  if (!jacobians) {
    return wrapped_cost_function_->Evaluate(unpacked_params, residuals, nullptr);
  }

  // ✅ 为内部雅可比分配列主序大矩阵，并给每个描述符一个写入起点指针
  J Jint(num_residuals(), layout_.num_parameters);
  std::vector<double*> internal_jacobians;
  internal_jacobians.reserve(num_desc);
  for (std::size_t i = 0; i < num_desc; ++i) {
    const auto& [original, index, offset] = descriptors[i];
    (void)original; (void)index;
    internal_jacobians.emplace_back(&Jint(0, offset));  // 列主序下，后续 size_i 列连续
  }

  // 先 eval，写到内部 Jint
  const bool ok = wrapped_cost_function_->Evaluate(unpacked_params, residuals, internal_jacobians.data());

  // ✅ 把内部雅可比按 index 汇总到调用方（只写非空的块）
  for (std::size_t i = 0; i < num_desc; ++i) {
    const auto& [original, index, offset] = descriptors[i];
    const int size_i = parameter_block_sizes()[index];

    // 从内部矩阵取出该块（num_residuals() × size_i），列主序映射
    const Eigen::Map<const J> Jblk(&Jint(0, offset), num_residuals(), size_i);

    if (jacobians && jacobians[index]) {
      Eigen::Map<J> Jout(jacobians[index], num_residuals(), size_i);
      if (!original) Jout += Jblk;   // 重复块叠加
      else           Jout  = Jblk;   // 首次出现写入
    }
  }

  return ok;
}

 private:
  struct ParameterBlockDescriptor {
    bool original = false;
    Index index = -1;
    Offset offset = -1;
  };

  using ParameterBlockDescriptors = std::vector<ParameterBlockDescriptor>;

  struct Layout {
    ParameterBlockDescriptors descriptors;  ///< Descriptors.
    Size num_parameters = 0;                ///< Number of parameters.
    Size num_indices = 0;                   ///< Number of indices.
  };

  /// Packs the parameter blocks.
  /// @param parameter_blocks Parameter blocks.
  /// @param parameter_block_sizes Parameter block sizes.
  /// @return Packed parameter block layout.
  static auto PackParameterBlocks(
      const ParameterBlocks& parameter_blocks,
      const ParameterBlockSizes& parameter_block_sizes) -> Layout {
    DCHECK_GT(parameter_blocks.size(), 0);
    DCHECK_EQ(parameter_blocks.size(), parameter_block_sizes.size());
    ParameterBlockDescriptors descriptors;
    const auto num_parameter_blocks = parameter_blocks.size();
    descriptors.reserve(num_parameter_blocks);

    Size num_parameters = 0;
    Size num_indices = 0;
    std::map<const double*, std::pair<Index, Size>> lookup;
    for (std::size_t i = 0; i < num_parameter_blocks; ++i) {
      const auto& parameter_block_i = parameter_blocks[i];
      const auto& parameter_block_size_i = parameter_block_sizes[i];
      const auto& [itr, emplaced] = lookup.try_emplace(parameter_block_i, num_indices, parameter_block_size_i);
      const auto& [index_i, size_i] = itr->second;
      DCHECK_EQ(parameter_block_size_i, size_i);
      descriptors.emplace_back(emplaced, index_i, num_parameters);
      num_parameters += parameter_block_size_i;
      if (emplaced) {
        ++num_indices;
      }
    }

    return {.descriptors = std::move(descriptors), .num_parameters = num_parameters, .num_indices = num_indices};
  }

  /// Unpacks the packed parameter blocks.
  /// @param parameters Parameters.
  /// @param layout Layout.
  /// @return Parameter blocks.
  static auto UnpackLayout(const double* const* parameters, const Layout& layout) -> ParameterBlocks {
    ParameterBlocks parameter_blocks;
    const auto& descriptors = layout.descriptors;
    parameter_blocks.reserve(descriptors.size());
    for (const auto& [original, index, offset] : descriptors) {
      parameter_blocks.emplace_back(parameters[index]);
    }
    return parameter_blocks;
  }

  Layout layout_;
  std::unique_ptr<CostFunction> wrapped_cost_function_;
};

}  // namespace hyperion::ceres
