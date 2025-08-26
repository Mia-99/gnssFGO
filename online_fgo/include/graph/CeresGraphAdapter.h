#ifndef ONLINE_FGO_CERESGRAPHADAPTER_H
#define ONLINE_FGO_CERESGRAPHADAPTER_H
#include "data/DataTypesMeasurement.h"
#include <Eigen/src/Core/Matrix.h>
#include <cassert>
#include <glog/logging.h>
#include <gtsam/geometry/Pose3.h>
#include <hyperion/ceres/cost_functions/z_spline3_pose3_gps_cost_function.hpp>
#include <hyperion/ceres/cost_functions/z_spline3_pose3_r3_sensor_between_cost_function.hpp>
#include <hyperion/ceres/cost_functions/z_spline3_pose3_sensor_relative_between_cost_function.hpp>
#pragma once

#include "integrator/LIOIntegrator.h"
#include <ceres/ceres.h>
#include <cmath>
#include <unordered_map>

#include "graph/GraphBase.h"
#include "hyperion/hyperion_spline_alias.hpp"
#include "hyperion/packed_cost_function.hpp"
#include <boost/core/demangle.hpp>

#include "factor/FactorTypeID.h"
#include <rclcpp/rclcpp.hpp>


namespace fgo {
namespace graph {

class CeresGraphAdapter final : public GraphBase {
public:
  using SplineT = hypx::Spline;

  //   explicit CeresGraphAdapter(gnss_fgo::GNSSFGOLocalizationBase &node,
  //                                  ::ceres::Problem &problem,
  //                                  SplineT *spline = nullptr);

  CeresGraphAdapterParamPtr paramPtr_;
  rclcpp::Publisher<irt_nav_msgs::msg::SensorProcessingReport>::SharedPtr
      pubIMUFactorReport_;

  typedef std::shared_ptr<CeresGraphAdapter> Ptr;

  explicit CeresGraphAdapter(gnss_fgo::GNSSFGOLocalizationBase &node);

  ~CeresGraphAdapter() override {
    if (pubResidualsThread_)
      pubResidualsThread_->join();
  };

  void
  initGraph(const fgo::data::State &initState, const double &initTimestamp,
            boost::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params>
                preIntegratorParams) override;

  void resetGraph() override {
    this->resize(0);
    keyTimestampMap_.clear();
    values_.clear();
    relatedKeys_.clear();
    // init Ceres problem
    // problem_.reset();
    // problem_ = std::make_unique<ceres::Problem>(problem_opts_);
  };

  StatusGraphConstruction constructFactorGraphOnIMU(
      std::vector<fgo::data::IMUMeasurement> &dataIMU) override;

  StatusGraphConstruction constructFactorGraphOnTime(
      const std::vector<double> &stateTimestamps,
      std::vector<fgo::data::IMUMeasurement> &dataIMU) override;

  double optimize(fgo::data::State &new_state) override;

  //   bool addParameter(gtsam::Key key, double *data, int size,
  //                     ceres::LocalParameterization *local = nullptr,
  //                     bool constant = false);

  //   double *param(gtsam::Key key) const;
  SplineT &spline() { return *spline_; }
  const SplineT &spline() const { return *spline_; }
  ceres::Problem &problem() { return *problem_; }
  const ceres::Problem &problem() const { return *problem_; }

  [[nodiscard]] static hypx::Time secondsToHypxTime(double sec) noexcept {
    using std::chrono::duration, std::chrono::duration_cast;
    return hypx::Time{duration_cast<hypx::Duration>(duration<double>(sec))};
  }

  [[nodiscard]] static double hypxTimeToSeconds(hypx::Time t) noexcept {
    using std::chrono::duration, std::chrono::duration_cast;
    return duration_cast<duration<double>>(t.time_since_epoch()).count();
  }

  [[nodiscard]] static hypx::Pose3 gtsamPose3ToHypxPose3(
      const gtsam::Pose3 &gT) { // Convert gtsam::Pose3 to hypx::Pose3
    const Eigen::Matrix3d R = gT.rotation().matrix();
    const Eigen::Vector3d t = gT.translation();
    const hypx::Rot3 R_sym = hypx::Rot3::FromRotationMatrix(R);
    return hypx::Pose3(R_sym, t);
  }

  static hypx::Pose3 stateToHypxPose3(
      const fgo::data::State &state) { // Convert gtsam::Pose3 to hypx::Pose3
    const gtsam::Pose3 &gT = state.state.pose();
    hypx::Pose3 hT = gtsamPose3ToHypxPose3(gT);
    return hT;
  }

  struct SplineGrowth {
    int cur_num_segments{0};
    int cur_num_control_points{0};
    int add_segments{0};
    int add_control_points{0};
    int new_num_segments{0};
    int new_num_control_points{0};
    int remove_num_segments{0};
    int remove_num_control_points{0};
    hypx::Time new_tn{};
  };

  [[nodiscard]] SplineGrowth growthToCover(const hypx::Time &t_end) const {
    SplineGrowth g;
    if (!spline_)
      return g;

    const auto t0 = spline_->t0();
    const auto tn = spline_->tn();
    const int deg = hypx::kSplineDegree;
    const int n_ctrl = static_cast<int>(spline_->controlPoints().size());
    const int S_have = std::max(0, n_ctrl - deg);
    const int max_seg = 30;
    const int max_ctrl = max_seg + deg;
    if (spline_->contains(t_end)) {
      g.new_tn = spline_->tn();
      return g;
    }
    if (t_end < tn) {
      g.new_num_segments = S_have;
      g.new_num_control_points = n_ctrl;
      g.new_tn = tn;
      return g;
    }

    const auto dt = control_point_duration_;
    const double dt_s = std::chrono::duration<double>(dt).count();
    if (dt_s <= 0.0)
      return g; // avoid division by zero

    const double need_segments_d =
        std::floor(std::chrono::duration<double>(t_end - t0).count() / dt_s) + 1;

    const int S_want = std::max(0, static_cast<int>(need_segments_d));
    const int addS = std::max(0, S_want - S_have);

    g.cur_num_segments = S_have;
    g.cur_num_control_points = n_ctrl;
    g.add_segments = addS;
    g.add_control_points = addS;
    g.new_num_segments = S_have + addS;
    g.new_num_control_points = n_ctrl + addS;
    g.new_tn = t0 + dt * g.new_num_segments; // time_point + duration
    g.remove_num_segments = std::max(S_have + addS - max_seg, 0); // max 30 segments
    g.remove_num_control_points = std::max(n_ctrl + addS - max_ctrl, 0); // then
    return g;
  }

  [[nodiscard]] SplineGrowth growthForHorizon(double horizon_sec) const {
    if (!spline_ || horizon_sec <= 0.0)
      return {};
    const auto horiz = std::chrono::duration_cast<hypx::Duration>(
        std::chrono::duration<double>(horizon_sec));
    return growthToCover(spline_->tn() + horiz);
  }
protected:
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pubSpline_;

private:
  std::unique_ptr<ceres::Problem> problem_{nullptr}; // Ceres problem
  ceres::Problem::Options problem_opts_{};
  std::unique_ptr<SplineT> spline_{nullptr}; //pose in ecef
  hypx::Time start_time_;                 // t0
  hypx::Duration control_point_duration_; // dt 0.3s
  hypx::Duration window_active_spline_;
  hypx::Duration window_fixed_spline_;
  Eigen::Vector3d bias_g_{0., 0., 0.};
  Eigen::Vector3d bias_a_{0., 0., 0.};
  Eigen::Vector3d g_w_{0., 0., -9.81};
  hypx::Scalar dt_{0.};
  hypx::Pose3 x_T_s_{hypx::Rot3::Identity(), Eigen::Vector3d::Zero()};
  hypx::Pose3 x_T_s1_{hypx::Rot3::Identity(), Eigen::Vector3d::Zero()};
  gtsam::Pose3 imuTl_;
  gtsam::Pose3 poseAnchorECEFToLocalWorld_;
  // hypx::SplinePublisher pub_spline_;

  inline gtsam::Matrix33 sqrtInfo3FromCov(const gtsam::Matrix33& Sigma_in) {
    gtsam::Matrix33 Sigma = Sigma_in;
    Sigma += 1e-12 * gtsam::Matrix33::Identity();                  

    Eigen::LLT<gtsam::Matrix33> llt(Sigma);
    if (llt.info() != Eigen::Success) {
      Sigma += 1e-9 * gtsam::Matrix33::Identity();
      llt.compute(Sigma);
    }

    gtsam::Matrix33 L = llt.matrixL();                          
    gtsam::Matrix33 I = gtsam::Matrix33::Identity();
    gtsam::Matrix33 Linv = L.triangularView<Eigen::Lower>().solve(I);
    return Linv.transpose();                                       
  };

  inline void add_imu_factors(const IMUMeasurement &currentIMU){
    CHECK(spline_);
    CHECK(problem_);
    hypx::Time ti = CeresGraphAdapter::secondsToHypxTime(currentIMU.timestamp.seconds());
    // if (spline_->contains(ti)) {
    //   const hypx::Pose3 value = spline_->value(ti);
    //   Eigen::Matrix<double, 6, 1> measurement;
    //   measurement << currentIMU.gyro, currentIMU.accLin;
    //   Eigen::Matrix<double, 6, 6> sqrtInfo = Eigen::Matrix<double, 6, 6>::Zero(); // [gyro; accLin]
    //   sqrtInfo.topLeftCorner<3, 3>() = sqrtInfo3FromCov(currentIMU.gyroCov);
    //   sqrtInfo.bottomRightCorner<3, 3>() = sqrtInfo3FromCov(currentIMU.accLinCov);

    //   const auto ut = spline_->getNormalizedTime(ti);
    //   // TODO: convert var to sqrtInfo
    //   auto ceres_cost = new hyperion::ceres::ZSpline3Pose3ImuCostFunction(
    //       ut, measurement, bias_g_, bias_a_, g_w_, sqrtInfo);

    //   const auto parameter_blocks = spline_->getParameterBlocks(ti);  
    //   std::vector<hypx::Scalar*> ceres_parameter_block_ptrs;
    //   ceres_parameter_block_ptrs.reserve(6);
    //   ceres_parameter_block_ptrs.push_back(&dt_);
    //   ceres_parameter_block_ptrs.insert(ceres_parameter_block_ptrs.end(),
    //                                   parameter_blocks.begin(), parameter_blocks.end());
    //   ceres_parameter_block_ptrs.push_back(const_cast<hypx::Scalar*>(x_T_s_.Data().data()));
    //   problem_->AddResidualBlock(
    //       ceres_cost, nullptr,
    //       ceres_parameter_block_ptrs); // constrints on velocity and
    // }
  };
  void add_gps_factors(const double t, const Eigen::Vector3d &m, const Eigen::Vector3d &l_b, const gtsam::noiseModel::Base::shared_ptr& nm);
  void add_between_factors(const double t1, const double t2, gtsam::Pose3 &m, const gtsam::noiseModel::Base::shared_ptr& nm);  
  
};

} // namespace graph
} // namespace fgo

#endif // ONLINE_FGO_CERESGRAPHTIMECENTRIC_H
