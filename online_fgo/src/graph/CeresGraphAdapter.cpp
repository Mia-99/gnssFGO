//  Copyright 2022 Institute of Automatic Control RWTH Aachen University
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//
//  Author: Haoming Zhang (h.zhang@irt.rwth-aachen.de)
//
//

#include "graph/CeresGraphAdapter.h"
#include "factor/FactorTypeID.h"
#include "factor/odometry/BetweenFactor.h"
#include "gnss_fgo/GNSSFGOLocalizationBase.h"
#include "hyperion/hyperion_spline_alias.hpp"
#include <Eigen/src/Core/Matrix.h>
#include <cstddef>
#include <glog/logging.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <hyperion/ceres/cost_functions/z_spline3_pose3_r3_prior_cost_function.hpp>
#include <ios>

namespace fgo::graph {

static const std::unordered_map<
    std::type_index, std::pair<fgo::factor::FactorTypeID, const char *>>
    kMap = {
        {typeid(fgo::factor::GPInterpolatedGPSFactor),
         {fgo::factor::FactorTypeID::GPGPS, "GPInterpolatedGPSFactor"}},
        {typeid(fgo::factor::GPSFactor),
         {fgo::factor::FactorTypeID::GPS, "GPSFactor"}},
        {typeid(fgo::factor::GPInterpolatedDoublePose3BetweenFactor),
         {fgo::factor::FactorTypeID::GPDoubleBetweenPose,
          "GPInterpolatedDoublePose3BetweenFactor"}},
        {typeid(fgo::factor::BetweenPose3Factor),
         {fgo::factor::FactorTypeID::BetweenPose, "BetweenPoseFactor"}},
        {typeid(fgo::factor::GPInterpolatedSinglePose3BetweenFactor),
         {fgo::factor::FactorTypeID::GPSingleBetweenPose,
          "GPInterpolatedSinglePose3BetweenFactor"}},
};

void CeresGraphAdapter::add_between_factors(
    const double t1, const double t2, gtsam::Pose3 &m,
    const gtsam::noiseModel::Base::shared_ptr &nm) {
  CHECK(spline_);
  CHECK(problem_);
  hypx::Pose3 measured = gtsamPose3ToHypxPose3(m);
  hypx::Time timestamp1 = secondsToHypxTime(t1);
  hypx::Time timestamp2 = secondsToHypxTime(t2);

  if (spline_->contains(timestamp1) && spline_->contains(timestamp2)) {
    const auto ut1 = spline_->getNormalizedTime(timestamp1);
    const auto ut2 = spline_->getNormalizedTime(timestamp2);
    Eigen::Matrix<hypx::Scalar, 6, 6> sqrt_info =
        Eigen::Matrix<hypx::Scalar, 6, 6>::Zero();
    auto base = (boost::dynamic_pointer_cast<gtsam::noiseModel::Robust>(nm))
                    ? boost::dynamic_pointer_cast<gtsam::noiseModel::Robust>(nm)
                          ->noise()
                    : nm;

    Eigen::VectorXd stds;
    if (auto iso =
            boost::dynamic_pointer_cast<gtsam::noiseModel::Isotropic>(base)) {
      stds = Eigen::VectorXd::Constant(base->dim(), iso->sigma());
    } else if (auto diag =
                   boost::dynamic_pointer_cast<gtsam::noiseModel::Diagonal>(
                       base)) {
      stds = diag->sigmas();
    } else if (auto gauss =
                   boost::dynamic_pointer_cast<gtsam::noiseModel::Gaussian>(
                       base)) {
      stds = gauss->covariance().diagonal().cwiseSqrt();
    }
    // gtsam rotation first
    // hypx info rotation first
    RCLCPP_INFO(appPtr_->get_logger(), "noiseModel dim=%d stds.size=%ld",
                base->dim(), stds.size());
    sqrt_info.topLeftCorner<3, 3>() = stds.head(3).asDiagonal();
    sqrt_info.bottomRightCorner<3, 3>() = stds.tail(3).asDiagonal();
    // auto ceres_cost = new
    // hyperion::ceres::ZSpline3Pose3SensorRelativeBetweenCostFunction(ut1, ut2,
    // measured, sqrt_info);

    const auto parameter_blocks1 = spline_->getParameterBlocks(timestamp1);
    const auto parameter_blocks2 = spline_->getParameterBlocks(timestamp2);
    std::vector<hypx::Scalar *> logical_blocks;
    logical_blocks.reserve(10);
    logical_blocks.insert(logical_blocks.end(), parameter_blocks1.begin(),
                          parameter_blocks1.end()); // x0..x3
    logical_blocks.push_back(
        const_cast<hypx::Scalar *>(x_T_s_.Data().data())); // x_T_a
    logical_blocks.insert(logical_blocks.end(), parameter_blocks2.begin(),
                          parameter_blocks2.end()); // y0..y3
    logical_blocks.push_back(
        const_cast<hypx::Scalar *>(x_T_s1_.Data().data())); // y_T_b

    for (size_t i = 0; i < logical_blocks.size(); ++i) {
      RCLCPP_INFO(appPtr_->get_logger(),
                  "logical_blocks[%zu] addr=%p first3=(%f,%f,%f)", i,
                  (void *)logical_blocks[i], logical_blocks[i][0],
                  logical_blocks[i][1], logical_blocks[i][2]);
    }

    // 2) wrap inner cost
    auto inner_up = std::make_unique<
        hyperion::ceres::ZSpline3Pose3SensorRelativeBetweenCostFunction>(
        ut1, ut2, measured, sqrt_info);
    auto *inner_raw = inner_up.get(); // 注意：仅用于只读查询
    std::vector<const double *> param_blocks(logical_blocks.begin(),
                                             logical_blocks.end());

    // auto* packed_cost = new
    // hyperion::ceres::PackedCostFunction(std::move(inner_up), param_blocks);
    auto *packed_cost = new hyperion::ceres::PackedCostFunction(
        std::move(inner_up), param_blocks);
    // auto packed_cost = new
    // hyperion::ceres::PackedCostFunction{std::move(inner_up), param_blocks,
    // ::ceres::Ownership::TAKE_OWNERSHIP};
    //       auto packed_cost =
    //           new hyperion::ceres::PackedCostFunction{original_cost,
    //           parameters, Ownership::TAKE_OWNERSHIP};

    std::vector<double *> unique_blocks;
    unique_blocks.reserve(logical_blocks.size());
    for (auto *p : logical_blocks) {
      if (p && std::find(unique_blocks.begin(), unique_blocks.end(), p) ==
                   unique_blocks.end())
        unique_blocks.push_back(p);
    }

    for (size_t i = 0; i < unique_blocks.size(); ++i) {
      RCLCPP_INFO(appPtr_->get_logger(),
                  "unique_blocks[%zu] addr=%p first3=(%f,%f,%f)", i,
                  (void *)unique_blocks[i], unique_blocks[i][0],
                  unique_blocks[i][1], unique_blocks[i][2]);
    }

    if (inner_raw == nullptr) {
      RCLCPP_ERROR(appPtr_->get_logger(), "inner_raw is nullptr!");
      return;
    }
    std::vector<double *> eval_blocks;
    eval_blocks.reserve(param_blocks.size());
    for (auto p : param_blocks) {
      eval_blocks.push_back(const_cast<double *>(p));
    }

    // 5) 残差维度与雅可比占位
    const int m =
        inner_raw->num_residuals(); // 或者提供 packed_cost->num_residuals()
    std::vector<double> residual(m, 0.0);
    std::vector<double *> jacobians(eval_blocks.size(),
                                    nullptr); // 不要导数就全 nullptr

    RCLCPP_WARN(appPtr_->get_logger(),
                "param_blocks.size()=%zu, eval_blocks.size()=%zu",
                param_blocks.size(), eval_blocks.size());

    // 7) Evaluate 前后打 log
    RCLCPP_WARN(appPtr_->get_logger(), "---Before Evaluate...");
    bool ok = packed_cost->Evaluate(eval_blocks.data(), residual.data(),
                                    jacobians.data());
    RCLCPP_WARN(appPtr_->get_logger(), "Evaluate result=%d residual[0]=%f", ok,
                residual[0]);
    ::ceres::LossFunction *loss = nullptr;
    problem_->AddResidualBlock(packed_cost, loss, unique_blocks);
    // problem_->AddResidualBlock(packed_cost, nullptr, unique_blocks);
  }
}

void CeresGraphAdapter::add_gps_factors(
    const double t, const Eigen::Vector3d &m, const Eigen::Vector3d &l_b,
    const gtsam::noiseModel::Base::shared_ptr &nm) {
  CHECK(spline_);
  CHECK(problem_);
  hypx::Time timestamp = secondsToHypxTime(t);
  bool flag = spline_->contains(timestamp);
  if (spline_->contains(timestamp)) {
    const auto ut = spline_->getNormalizedTime(timestamp);
    // unwrap robust
    auto base = (boost::dynamic_pointer_cast<gtsam::noiseModel::Robust>(nm))
                    ? boost::dynamic_pointer_cast<gtsam::noiseModel::Robust>(nm)
                          ->noise()
                    : nm;

    Eigen::VectorXd stds;
    if (auto iso =
            boost::dynamic_pointer_cast<gtsam::noiseModel::Isotropic>(base)) {
      stds = Eigen::VectorXd::Constant(base->dim(), iso->sigma());
    } else if (auto diag =
                   boost::dynamic_pointer_cast<gtsam::noiseModel::Diagonal>(
                       base)) {
      stds = diag->sigmas();
    } else if (auto gauss =
                   boost::dynamic_pointer_cast<gtsam::noiseModel::Gaussian>(
                       base)) {
      stds = gauss->covariance().diagonal().cwiseSqrt();
    }

    Eigen::Matrix<hypx::Scalar, 3, 3> sqrt_info =
        Eigen::Matrix<hypx::Scalar, 3, 3>::Zero();
    sqrt_info.topLeftCorner<3, 3>() = stds.asDiagonal();
    // print the current sqrt_info

    auto ceres_cost = new hyperion::ceres::ZSpline3Pose3GpsCostFunction(
        ut, l_b, m, sqrt_info);
    const auto parameter_blocks = spline_->getParameterBlocks(timestamp);
    const auto ceres_parameter_block_ptrs = std::vector<hypx::Scalar *>(
        std::begin(parameter_blocks), std::end(parameter_blocks));
    problem_->AddResidualBlock(
        ceres_cost, nullptr,
        ceres_parameter_block_ptrs); // constrints on velocity and accelaration
  }
  // z_spline3_pose3_r3_sensor_relative_between_cost_function
}

CeresGraphAdapter::CeresGraphAdapter(gnss_fgo::GNSSFGOLocalizationBase &node)
    : GraphBase(node) {
  // , pub_spline_(node.shared_from_this(), "ceres/spline/optimized", "map",
  // rclcpp::QoS(10)) {
  // TODO: Change here
  RCLCPP_INFO(appPtr_->get_logger(), "---------------------  CeresGraphAdapter "
                                     "initializing! --------------------- ");
  paramPtr_ = std::make_shared<CeresGraphAdapterParam>(graphBaseParamPtr_);

  pubIMUFactorReport_ =
      appPtr_->create_publisher<irt_nav_msgs::msg::SensorProcessingReport>(
          "sensor_processing_report/imu", rclcpp::SystemDefaultsQoS());
  pubSpline_ = appPtr_->create_publisher<geometry_msgs::msg::PoseArray>(
      "ceres/spline/optimized", rclcpp::SystemDefaultsQoS());
  // pub_spline_ = hypx::SplinePublisher{node.shared_from_this(),
  // "ceres/spline/optimized", "map", rclcpp::QoS(10)}; init ceres problem
  // option
  problem_opts_.loss_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problem_opts_.cost_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;

  // init spline
  dt_ = 1. / paramPtr_->optFrequency;
  control_point_duration_ =
      hypx::Duration(std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::duration<double>(1. / paramPtr_->optFrequency)));
  window_active_spline_ =
      hypx::Duration(std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::duration<double>(solver_->smootherLag())));
  window_fixed_spline_ =
      hypx::Duration(std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::duration<double>(1.0)));
  RCLCPP_INFO(appPtr_->get_logger(),
              "CeresGraphAdapter control_point_duration: %f s, "
              "window_active_spline: %f s, window_fixed_spline: %f s",
              dt_, window_active_spline_.count(), window_fixed_spline_.count());

  RCLCPP_INFO(appPtr_->get_logger(),
              "--------------------- CeresGraphAdapter initialized! "
              "---------------------");
}

void CeresGraphAdapter::initGraph(
    const fgo::data::State &initState, const double &initTimestamp,
    boost::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params>
        preIntegratorParams) {
  RCLCPP_INFO(appPtr_->get_logger(), "CeresGraphAdapter initGraph called");
  isStateInited_ = false;
  preIntegratorParams_ = preIntegratorParams;

  this->resetGraph();
  // ceres problem init
  problem_.reset();
  problem_ = std::make_unique<ceres::Problem>(problem_opts_);

  // convert double timestamp to hypx::Time
  start_time_ = CeresGraphAdapter::secondsToHypxTime(initTimestamp);

  if (not spline_) {
    RCLCPP_INFO(appPtr_->get_logger(),
                "-----------------Creating a new spline-------------");
    spline_ = std::make_unique<SplineT>(
        SplineT::Identity(start_time_, control_point_duration_, 1));
  }
  auto n_seg = spline_->controlPoints().size();
  //     // std::size_t spline_num_csegments =
  //     paramPtr_->spline()->numSegments();
  RCLCPP_INFO(appPtr_->get_logger(),
              "CeresGraphAdapter spline , num segments %zu", n_seg);
  for (auto i = 0; i < spline_->controlPoints().size(); ++i) {
    const auto value_ptr =
        const_cast<hypx::Scalar *>(spline_->controlPoints()[i].Data().data());
    problem_->AddParameterBlock(value_ptr, hypx::Pose3::StorageDim(),
                                new hyperion::ceres::ManifoldPose3{});
    if (i < 2) {
      problem_->SetParameterBlockConstant(value_ptr);
      RCLCPP_INFO(appPtr_->get_logger(),
                  "CeresGraphAdapter initGraph: control point %d is constant",
                  i);
    } else {
      RCLCPP_INFO(
          appPtr_->get_logger(),
          "CeresGraphAdapter initGraph: control point %d is not constant", i);
    }
  }
  problem_->AddParameterBlock(&dt_, 1);
  problem_->SetParameterBlockConstant(&dt_);
  problem_->AddParameterBlock(const_cast<hypx::Scalar *>(x_T_s_.Data().data()),
                              hypx::Pose3::StorageDim(),
                              new hyperion::ceres::ManifoldPose3{});
  problem_->SetParameterBlockConstant(
      const_cast<hypx::Scalar *>(x_T_s_.Data().data()));
  problem_->AddParameterBlock(const_cast<hypx::Scalar *>(x_T_s1_.Data().data()),
                              hypx::Pose3::StorageDim(),
                              new hyperion::ceres::ManifoldPose3{});
  problem_->SetParameterBlockConstant(
      const_cast<hypx::Scalar *>(x_T_s1_.Data().data()));
  g_w_ = fgo::utils::gravity_ecef(initState.state.position()); // TODO: Debug
  RCLCPP_INFO(appPtr_->get_logger(),
              "CeresGraphAdapter initGraph: gravity vector (ECEF) %f %f %f",
              g_w_(0), g_w_(1), g_w_(2));

  // assign init value to bias all 0
  // problem_->AddParameterBlock(bias_g_.data(), 3);
  // problem_->AddParameterBlock(bias_a_.data(), 3);
  // problem_->AddParameterBlock(g_w_.data(), 3);

  // add prior factors at ti
  hypx::Time ti = CeresGraphAdapter::secondsToHypxTime(initTimestamp);
  const hypx::Pose3 value = spline_->value(ti);
  const auto prior_pose3 = CeresGraphAdapter::stateToHypxPose3(initState);
  const auto ut = spline_->getNormalizedTime(ti);
  // TODO: convert var to sqrtInfo
  auto pose_ceres_cost = new hyperion::ceres::ZSpline3Pose3PriorCostFunction{
      ut, prior_pose3, 0.1f * Eigen::Matrix<double, 6, 6>::Identity()};
  const auto parameter_blocks = spline_->getParameterBlocks(ti);
  const auto ceres_parameter_block_ptrs = std::vector<hypx::Scalar *>(
      std::begin(parameter_blocks), std::end(parameter_blocks));
  problem_->AddResidualBlock(
      pose_ceres_cost, nullptr,
      ceres_parameter_block_ptrs); // constrints on velocity and accelaration
  // TODO: add velocity and acceleration prior factors

  auto priorPoseFactor = gtsam::PriorFactor<gtsam::Pose3>(
      X(0), initState.state.pose(), initState.poseVar);
  // print init state pose
  RCLCPP_INFO(
      appPtr_->get_logger(),
      "-------CeresGraphAdapter initGraph: priorPoseFactor pose:------------");
  initState.state.print();

  priorPoseFactor.setTypeID(999);
  priorPoseFactor.setName("priorPoseFactor");
  this->push_back(priorPoseFactor);
  auto priorVelFactor = gtsam::PriorFactor<gtsam::Vector3>(
      V(0), initState.state.v(), initState.velVar);
  priorVelFactor.setTypeID(999);
  priorVelFactor.setName("priorVelFactor");
  this->push_back(priorVelFactor);
  auto priorBiasFactor = gtsam::PriorFactor<gtsam::imuBias::ConstantBias>(
      B(0), initState.imuBias, initState.imuBiasVar);
  priorBiasFactor.setTypeID(999);
  priorBiasFactor.setName("priorBiasFactor");
  this->push_back(priorBiasFactor);

  // push bias factor

  values_.insert(X(0), initState.state.pose());
  values_.insert(V(0), initState.state.v());
  values_.insert(B(0), initState.imuBias);

  keyTimestampMap_[X(0)] = keyTimestampMap_[V(0)] = keyTimestampMap_[B(0)] =
      initTimestamp;

  if (graphBaseParamPtr_->addConstDriftFactor) {
    auto priorClockErrorFactor = gtsam::PriorFactor<gtsam::Vector2>(
        C(0), initState.cbd, initState.cbdVar);
    priorClockErrorFactor.setTypeID(999);
    priorClockErrorFactor.setName("priorClockErrorFactor");
    this->push_back(priorClockErrorFactor);
    values_.insert(C(0), initState.cbd);
    keyTimestampMap_[C(0)] = initTimestamp;
  }

  currentKeyIndexTimestampMap_.insert(std::make_pair(nState_, initTimestamp));

  if (graphBaseParamPtr_->addGPPriorFactor ||
      graphBaseParamPtr_->addGPInterpolatedFactor) {
    auto priorOmegaFactor = gtsam::PriorFactor<gtsam::Vector3>(
        W(0), initState.omega, initState.omegaVar);
    priorOmegaFactor.setTypeID(999);
    priorOmegaFactor.setName("priorOmegaFactor");
    this->push_back(priorOmegaFactor);
    values_.insert(W(0), initState.omega);
    keyTimestampMap_[W(0)] = initTimestamp;
  }

  if (graphBaseParamPtr_->gpType == WNOJFull ||
      graphBaseParamPtr_->gpType == SingerFull ||
      graphBaseParamPtr_->addConstantAccelerationFactor) {
    auto priorAccFactor = gtsam::PriorFactor<gtsam::Vector6>(
        A(0), initState.accMeasured, initState.accVar);
    priorAccFactor.setTypeID(999);
    priorAccFactor.setName("priorAccFactor");
    this->push_back(priorAccFactor);
    values_.insert(A(0), gtsam::Vector6(initState.accMeasured));
    keyTimestampMap_[A(0)] = initTimestamp;
  }

  for (const auto &integrator : integratorMap_) {
    integrator.second->dropMeasurementBefore(initTimestamp);
  }

  isStateInited_ = true;
  RCLCPP_WARN(appPtr_->get_logger(),
              "------------- GraphBase: Init.FGO Done! -------------");
}

StatusGraphConstruction CeresGraphAdapter::constructFactorGraphOnIMU(
    std::vector<fgo::data::IMUMeasurement> &dataIMU) {
  // example: imu on 100Hz and we optimize on 10 Hz, then we should count 10 imu
  // measurements
  static uint notifyCounter = graphBaseParamPtr_->IMUMeasurementFrequency /
                              graphBaseParamPtr_->optFrequency;
  static boost::circular_buffer<std::pair<double, gtsam::Vector3>> timeGyroMap(
      20 * graphBaseParamPtr_->IMUMeasurementFrequency /
      graphBaseParamPtr_->optFrequency);
  static boost::circular_buffer<std::pair<size_t, gtsam::Vector6>>
      stateIDAccMap(50 * graphBaseParamPtr_->smootherLag *
                    graphBaseParamPtr_->optFrequency);
  static gtsam::Vector6 lastAcc = gtsam::Vector6::Zero();
  static gtsam::Vector3 meanAccA, meanAccG = gtsam::Vector3();
  static uint64_t lastNState = 0;
  static bool skippedOpt = false;

  gtsam::Key pose_key_j, vel_key_j, bias_key_j, cbd_key_j, omega_key_j,
      acc_key_j, pose_key_i, vel_key_i, bias_key_i, cbd_key_i, omega_key_i,
      acc_key_i;

  if (dataIMU.empty() || !isStateInited_) {
    RCLCPP_WARN(
        appPtr_->get_logger(),
        "constructFactorGraphOnIMU: No IMU measurement, waiting ..."); // this
                                                                       // shouldn't
                                                                       // happen
    return StatusGraphConstruction::FAILED;
  }

  bool hasMeasurements = true;
  double voteZeroVelocity = 0;
  for (const auto &integrator : integratorMap_) {
    hasMeasurements &= integrator.second->checkHasMeasurements();
    if (integrator.second->checkZeroVelocity()) {
      RCLCPP_WARN_STREAM(
          appPtr_->get_logger(),
          integrator.first
              << " reported ZERO VELOCITY"); // this shouldn't happen

      voteZeroVelocity++;
    }
  }

  static double noOptimizationDuration = 0.;
  static rclcpp::Time firstNoOptimizationDecision;
  if (paramPtr_->NoOptimizationNearZeroVelocity &&
      (nState_ - lastNState) > paramPtr_->NoOptimizationAfterStates) {
    if (voteZeroVelocity / integratorMap_.size() >
        paramPtr_->VoteNearZeroVelocity) {
      RCLCPP_ERROR_STREAM(appPtr_->get_logger(),
                          "Near zero velocity with "
                              << voteZeroVelocity << " integrator of "
                              << integratorMap_.size() << " not optimizing...");

      if (!skippedOpt)
        firstNoOptimizationDecision = appPtr_->now();
      noOptimizationDuration =
          (appPtr_->now() - firstNoOptimizationDecision).seconds();
      for (const auto &integrator : integratorMap_) {
        integrator.second->cleanBuffers();
      }
      RCLCPP_ERROR_STREAM(appPtr_->get_logger(), "Near zero velocity duration "
                                                     << noOptimizationDuration);

      skippedOpt = true;
      solver_->setNotMarginalizing();
      return StatusGraphConstruction::NO_OPTIMIZATION;
    }
  }

  auto currentPredState =
      currentPredictedBuffer_
          .get_last_buffer(); // graph::querryCurrentPredictedState(timePredStates,
                              // currentStateTimestamp);

  if (skippedOpt) {
    skippedOpt = false;
    lastNState = nState_;
    solver_->setSmootherLagInflation(noOptimizationDuration);

    // solver_->setMarginalizing();
    for (const auto &integrator : integratorMap_) {
      integrator.second->notifyOptimization(noOptimizationDuration);
    }
    noOptimizationDuration = 0.;
  }

  if (paramPtr_->NoOptimizationWhileNoMeasurement && !hasMeasurements &&
      nState_ > paramPtr_->NoOptimizationAfterStates) {
    RCLCPP_ERROR(appPtr_->get_logger(),
                 "NO Reference Measurement, not optimizing...");
    return StatusGraphConstruction::NO_OPTIMIZATION;
  }

  if (!dataIMURest_.empty()) {
    dataIMU.insert(dataIMU.begin(), dataIMURest_.begin(), dataIMURest_.end());
    dataIMURest_.clear();
  }

  // const auto current_pred_state_timestamp =
  // currentPredState.timestamp.seconds(); const auto first_imu_meas_timestamp =
  // dataIMU.front().timestamp.seconds();  // in double const auto
  // last_imu_meas_timestamp = dataIMU.back().timestamp.seconds();  // in double

  if (paramPtr_->calibGravity)
    preIntegratorParams_
        ->n_gravity = /*fgo::utils::nedRe_Matrix(lastOptimizedState_.state.position())
                       * */
        fgo::utils::gravity_ecef(currentPredState.state.position());

  std::shared_ptr<gtsam::PreintegratedCombinedMeasurements>
      imuPreIntegrationOPT_ =
          std::make_shared<gtsam::PreintegratedCombinedMeasurements>(
              preIntegratorParams_, currentPredState.imuBias);

  double sum_imu_dt = 0.;
  uint counter_imu = 0;
  // uint64_t num_state_started = nState_;

  size_t i = 0;
  const auto imuSize = dataIMU.size();

  const auto restOfIMU = imuSize % notifyCounter;
  dataIMURest_.resize(restOfIMU);
  std::copy(dataIMU.end() - restOfIMU, dataIMU.end(), dataIMURest_.begin());

  for (; i < imuSize; i++) {
    auto current_imu_meas = dataIMU[i];
    sum_imu_dt += current_imu_meas.dt;
    counter_imu++;
    timeGyroMap.push_back(std::make_pair(current_imu_meas.timestamp.seconds(),
                                         current_imu_meas.gyro));
    // timeGyroMap[current_imu_meas.timestamp.seconds()] =
    // current_imu_meas.gyro;
    imuPreIntegrationOPT_->integrateMeasurement(
        current_imu_meas.accLin, current_imu_meas.gyro, current_imu_meas.dt);
    // meanAccA += current_imu_meas.accLin;
    meanAccG += current_imu_meas.accRot;
    if (((i + 1) % notifyCounter) == 0) {
      // TODO: @haoming if this condition could be run several times, the
      // currentPredState maybe outdated!
      // TODO: @haoming better way to do so is query the currentPredState
      // instead of feeding the whole last data! if we have countered enough IMU
      // measurements, then we create state variable and all relative factor the
      // integrated IMU measurements have reached the duration to add a state
      // vector. here we increase the state index and construct IMU factor
      nState_++;
      pose_key_j = X(nState_);
      vel_key_j = V(nState_);
      bias_key_j = B(nState_);
      omega_key_j = W(nState_);
      acc_key_j = A(nState_);

      pose_key_i = X(nState_ - 1);
      vel_key_i = V(nState_ - 1);
      bias_key_i = B(nState_ - 1);
      omega_key_i = W(nState_ - 1);
      acc_key_i = A(nState_ - 1);

      meanAccG /= notifyCounter;
      // meanAccA /= notifyCounter;

      currentPredState =
          currentPredictedBuffer_
              .get_last_buffer(); // graph::querryCurrentPredictedState(timePredStates,
                                  // currentStateTimestamp);
      const auto currentStateTimestamp = current_imu_meas.timestamp.seconds();

      gtsam::Vector3 gravity_b = gtsam::Vector3::Zero();
      if (paramPtr_->calibGravity) {
        const auto gravity =
            fgo::utils::gravity_ecef(currentPredState.state.position());
        gravity_b = currentPredState.state.attitude().unrotate(gravity);
      }

      auto currentAcc = (gtsam::Vector6() << current_imu_meas.accRot,
                         currentPredState.imuBias.correctAccelerometer(
                             current_imu_meas.accLin + gravity_b))
                            .finished();
      // const auto stateAccPair = std::make_pair(nState_, currentAcc);
      stateIDAccMap.push_back(std::make_pair(nState_, currentAcc));
      accBuffer_.update_buffer(currentAcc, current_imu_meas.timestamp);
      meanAccG.setZero();
      // meanAccA.setZero();

      RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                         "FGConIMU: creating state variable "
                             << nState_ << " at: " << std::fixed
                             << current_imu_meas.timestamp.seconds()
                             << " queried predicted state at "
                             << currentPredState.timestamp.seconds());

      currentKeyIndexTimestampMap_.insert(
          std::make_pair(nState_, currentStateTimestamp));
      // auto predictedState =
      // imuPreIntegrationOPTTmp_->predict(current_pred_state.state,
      // current_pred_state.imuBias);

      // setup values
      values_.insert(pose_key_j, currentPredState.state.pose());
      values_.insert(vel_key_j, currentPredState.state.velocity());
      values_.insert(bias_key_j, currentPredState.imuBias);

      keyTimestampMap_[pose_key_j] = keyTimestampMap_[vel_key_j] =
          keyTimestampMap_[bias_key_j] = currentStateTimestamp;

      // add acc to map
      //  IMU Factor
      boost::shared_ptr<gtsam::CombinedImuFactor>
          imu_factor = // make new IMU Factor
          boost::make_shared<gtsam::CombinedImuFactor>(
              pose_key_i, vel_key_i, pose_key_j, vel_key_j, bias_key_i,
              bias_key_j, *imuPreIntegrationOPT_);
      imu_factor->setTypeID(fgo::factor::FactorTypeID::CombinedIMU);
      imu_factor->setName("CombinedImuFactor");
      this->push_back(imu_factor);

      irt_nav_msgs::msg::SensorProcessingReport thisProcessingReport;
      thisProcessingReport.header.stamp = appPtr_->now();
      thisProcessingReport.ts_measurement = appPtr_->now().seconds();
      thisProcessingReport.duration_processing = sum_imu_dt;
      thisProcessingReport.measurement_delay = 0.;
      thisProcessingReport.sensor_name = "IMUPreIntegrated";
      thisProcessingReport.num_measurements = counter_imu;
      thisProcessingReport.observation_available = true;
      // thisProcessingReport.

      if (pubIMUFactorReport_)
        pubIMUFactorReport_->publish(thisProcessingReport);

      // Const GNSS Clock error factor
      if (paramPtr_->addConstDriftFactor) {
        cbd_key_j = C(nState_);
        cbd_key_i = C(nState_ - 1);
        values_.insert(cbd_key_j, currentPredState.cbd);
        keyTimestampMap_[cbd_key_j] = currentStateTimestamp;
        this->addConstDriftFactor(cbd_key_i, cbd_key_j, sum_imu_dt,
                                  currentPredState.cbdVar.diagonal());
      }

      // const vel prior factor
      if (paramPtr_->useMMFactor) {
        RCLCPP_INFO_STREAM(appPtr_->get_logger(), "FGConIMU: state variable "
                                                      << nState_
                                                      << " with MM factor.");
        this->addMotionModelFactor(pose_key_i, vel_key_i, pose_key_j, vel_key_j,
                                   sum_imu_dt);
      }

      // GP prior
      if (paramPtr_->addGPPriorFactor) {
        gtsam::Matrix6 ad = gtsam::Matrix6::Identity();
        this->addGPMotionPrior(pose_key_i, vel_key_i, omega_key_i, acc_key_i,
                               pose_key_j, vel_key_j, omega_key_j, acc_key_j,
                               sum_imu_dt, lastAcc, currentAcc, ad);
        lastAcc = currentAcc;
      }

      if (paramPtr_->gpType == WNOJFull || paramPtr_->gpType == SingerFull ||
          paramPtr_->addConstantAccelerationFactor) {
        values_.insert(acc_key_j, currentAcc);
        keyTimestampMap_[acc_key_j] = currentStateTimestamp;
      }

      if (paramPtr_->addGPPriorFactor || paramPtr_->addGPInterpolatedFactor) {
        keyTimestampMap_[omega_key_j] = currentStateTimestamp; // TODO
        values_.insert(omega_key_j, currentPredState.omega);
      }
      // we reset sim_imu_dt for next interpolation.
      sum_imu_dt = 0.;
      counter_imu = 0;

      // current_pred_state.state =
      // imuPreIntegrationOPT_->predict(current_pred_state.state,
      // current_pred_state.imuBias);
      imuPreIntegrationOPT_->resetIntegration();
    }
  }

  /*
   *     Integrating sensor
   */

  bool integrationSuccessfully = true;

  auto statePair = currentPredictedBuffer_.get_all_time_buffer_pair();
  for (const auto &integrator : integratorMap_) {
    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "CeresGraphAdapter: starting integrating measurement from "
            << integrator.first);

    integrationSuccessfully &= integrator.second->addFactors(
        timeGyroMap, stateIDAccMap, currentKeyIndexTimestampMap_, statePair,
        values_, keyTimestampMap_, relatedKeys_);
    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "CeresGraphAdapter: integrating measurement from "
            << integrator.first << " was "
            << (integrationSuccessfully ? "successful" : "failed!"));
  }

  if (paramPtr_->verbose)
    this->print("CeresGraphAdapter: ");

  if (integrationSuccessfully)
    return StatusGraphConstruction::SUCCESSFUL;
  else
    return StatusGraphConstruction::FAILED;
}

StatusGraphConstruction CeresGraphAdapter::constructFactorGraphOnTime(
    const vector<double> &stateTimestamps,
    std::vector<fgo::data::IMUMeasurement> &dataIMU) {
  RCLCPP_INFO_STREAM(
      appPtr_->get_logger(),
      "MIA-CeresGraphAdapter: Constructing factor graph on time with "
          << stateTimestamps.size() << " state timestamps and "
          << dataIMU.size() << " IMU measurements.");

  // example: imu on 100Hz and we optimize on 10 Hz, then we should count 10 imu
  // measurements
  static const double betweenOptimizationTime = 1. / paramPtr_->optFrequency;
  static boost::circular_buffer<std::pair<double, gtsam::Vector3>> timeGyroMap(
      20 * graphBaseParamPtr_->IMUMeasurementFrequency /
      graphBaseParamPtr_->optFrequency);
  static boost::circular_buffer<std::pair<size_t, gtsam::Vector6>>
      stateIDAccMap(50 * graphBaseParamPtr_->smootherLag *
                    graphBaseParamPtr_->optFrequency);
  static gtsam::Vector6 lastAcc = gtsam::Vector6::Zero();
  static gtsam::Vector3 meanAccA, meanAccG = gtsam::Vector3();
  static uint64_t lastNState = 0;
  static bool skippedOpt = false;

  gtsam::Key pose_key_j, vel_key_j, bias_key_j, cbd_key_j, omega_key_j,
      acc_key_j, pose_key_i, vel_key_i, bias_key_i, cbd_key_i, omega_key_i,
      acc_key_i;

  bool hasMeasurements = true;
  double voteZeroVelocity = 0;
  for (const auto &integrator : integratorMap_) {
    hasMeasurements &= integrator.second->checkHasMeasurements();
    if (integrator.second->checkZeroVelocity()) {
      RCLCPP_WARN_STREAM(
          appPtr_->get_logger(),
          "constructFactorGraphOnTime: "
              << integrator.first
              << " reported ZERO VELOCITY"); // this shouldn't happen

      voteZeroVelocity++;
    }
  }

  static double noOptimizationDuration = 0.;
  static rclcpp::Time firstNoOptimizationDecision;
  if (paramPtr_->NoOptimizationNearZeroVelocity &&
      (nState_ - lastNState) > paramPtr_->NoOptimizationAfterStates) {
    if (voteZeroVelocity / integratorMap_.size() >
        paramPtr_->VoteNearZeroVelocity) {
      RCLCPP_ERROR_STREAM(appPtr_->get_logger(),
                          "constructFactorGraphOnTime: Near zero velocity with "
                              << voteZeroVelocity << " integrator of "
                              << integratorMap_.size() << " not optimizing...");

      if (!skippedOpt)
        firstNoOptimizationDecision = appPtr_->now();
      noOptimizationDuration =
          (appPtr_->now() - firstNoOptimizationDecision).seconds();
      for (const auto &integrator : integratorMap_) {
        integrator.second->cleanBuffers();
      }
      RCLCPP_ERROR_STREAM(
          appPtr_->get_logger(),
          "constructFactorGraphOnTime: Near zero velocity duration "
              << noOptimizationDuration);

      skippedOpt = true;
      solver_->setNotMarginalizing();
      return StatusGraphConstruction::NO_OPTIMIZATION;
    }
  }

  auto currentPredState =
      currentPredictedBuffer_
          .get_last_buffer(); // graph::queryCurrentPredictedState(timePredStates,
                              // currentStateTimestamp);

  if (skippedOpt) {
    skippedOpt = false;
    lastNState = nState_;
    solver_->setSmootherLagInflation(noOptimizationDuration);

    // solver_->setMarginalizing();
    for (const auto &integrator : integratorMap_) {
      integrator.second->notifyOptimization(noOptimizationDuration);
    }
    noOptimizationDuration = 0.;
  }

  if (paramPtr_->NoOptimizationWhileNoMeasurement && !hasMeasurements &&
      nState_ > paramPtr_->NoOptimizationAfterStates) {
    RCLCPP_ERROR(appPtr_->get_logger(),
                 "constructFactorGraphOnTime: NO Reference Measurement, not "
                 "optimizing...");
    return StatusGraphConstruction::NO_OPTIMIZATION;
  }

  if (!dataIMURest_.empty()) {
    dataIMU.insert(dataIMU.begin(), dataIMURest_.begin(), dataIMURest_.end());
    dataIMURest_.clear();
  }

  if (paramPtr_->calibGravity)
    preIntegratorParams_
        ->n_gravity = /*fgo::utils::nedRe_Matrix(lastOptimizedState_.state.position())
                       * */
        fgo::utils::gravity_ecef(currentPredState.state.position());

  std::shared_ptr<gtsam::PreintegratedCombinedMeasurements>
      imuPreIntegrationOPT_ =
          std::make_shared<gtsam::PreintegratedCombinedMeasurements>(
              preIntegratorParams_, currentPredState.imuBias);

  auto imuIter = dataIMU.begin();
  for (const auto &ts : stateTimestamps) {
    nState_++;
    pose_key_j = X(nState_);
    vel_key_j = V(nState_);
    bias_key_j = B(nState_);
    omega_key_j = W(nState_);
    acc_key_j = A(nState_);

    pose_key_i = X(nState_ - 1);
    vel_key_i = V(nState_ - 1);
    bias_key_i = B(nState_ - 1);
    omega_key_i = W(nState_ - 1);
    acc_key_i = A(nState_ - 1);

    if (spline_) {
      // hypx::Pose3 pose = spline_->controlPoints().back();
      // spline_->emplace_back(pose);
      // const auto value_ptr =
      //     const_cast<hypx::Scalar
      //     *>(spline_->controlPoints().back().Data().data());
      // print the time difference
      RCLCPP_INFO_STREAM(
          appPtr_->get_logger(),
          "constructFactorGraphOnTime: Spline segment added for "
              << std::fixed << ts << " with time difference " << std::fixed
              << (ts - hypxTimeToSeconds(spline_->tn())) << " seconds.");
      //  ZSPLINE
      auto g_info = growthToCover(secondsToHypxTime(ts));
      int new_num_cps = g_info.add_control_points;
      int remove_num_cps = g_info.remove_num_control_points;
      RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                         "constructFactorGraphOnTime: Spline growth to cover "
                             << std::fixed << ts << " results in "
                             << new_num_cps << " new control points."
                             << " and " << remove_num_cps
                             << " removed control points.");
      hypx::Pose3 pose = spline_->controlPoints().back();

      for (int num_cps = 0; num_cps < new_num_cps; ++num_cps) {
        spline_->emplace_back(pose);
        const auto value_ptr = const_cast<hypx::Scalar *>(
            spline_->controlPoints().back().Data().data());
        problem_->AddParameterBlock(value_ptr, hypx::Pose3::StorageDim(),
                                    new hyperion::ceres::ManifoldPose3{});
      }
      // remove the control points far away
      for (int num_cps = 0; num_cps < remove_num_cps; ++num_cps) {
        const auto value_ptr = const_cast<hypx::Scalar *>(
            spline_->controlPoints().front().Data().data());
        problem_->RemoveParameterBlock(value_ptr);
        spline_->pop_front();
      }
      if (remove_num_cps > 0) {
        for (auto i = 0; i < 4; ++i) {
          const auto value_ptr = const_cast<hypx::Scalar *>(
              spline_->controlPoints()[i].Data().data());
          problem_->SetParameterBlockConstant(value_ptr);
        }
        RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                           "--------ZSPLINE: Spline with "
                               << spline_->controlPoints().size()
                               << " control points---");
      }
      RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                         "--------ZSPLINE: t0 = "
                             << std::fixed << hypxTimeToSeconds(spline_->t0())
                             << " | tn = " << std::fixed
                             << hypxTimeToSeconds(spline_->tn()) << " ---");
    }

    double imuCounter = 0;
    auto currentIMU = dataIMU.back();
    while (imuIter != dataIMU.end() && imuIter->timestamp.seconds() < ts) {
      currentIMU = *imuIter;
      timeGyroMap.push_back(
          std::make_pair(currentIMU.timestamp.seconds(), currentIMU.gyro));
      imuPreIntegrationOPT_->integrateMeasurement(
          currentIMU.accLin, currentIMU.gyro, currentIMU.dt);
      meanAccG += currentIMU.accRot;
      imuCounter += 1.;

      add_imu_factors(currentIMU);

      imuIter = dataIMU.erase(imuIter);
    }

    meanAccG /= imuCounter;
    // meanAccA /= notifyCounter;

    currentPredState = graph::queryCurrentPredictedState(
        currentPredictedBuffer_.get_all_time_buffer_pair(), ts);

    gtsam::Vector3 gravity_b = gtsam::Vector3::Zero();
    if (paramPtr_->calibGravity) {
      const auto gravity =
          fgo::utils::gravity_ecef(currentPredState.state.position());
      gravity_b = currentPredState.state.attitude().unrotate(gravity);
    }

    auto currentAcc = (gtsam::Vector6() << currentIMU.accRot,
                       currentPredState.imuBias.correctAccelerometer(
                           currentIMU.accLin + gravity_b))
                          .finished();
    // const auto stateAccPair = std::make_pair(nState_, currentAcc);
    stateIDAccMap.push_back(std::make_pair(nState_, currentAcc));
    accBuffer_.update_buffer(currentAcc, currentIMU.timestamp);
    meanAccG.setZero();
    // meanAccA.setZero();

    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "constructFactorGraphOnTime:  creating state variable "
            << nState_ << " at: " << std::fixed << ts << " current IMU time "
            << currentIMU.timestamp.seconds() << " queried predicted state at "
            << currentPredState.timestamp.seconds());

    currentKeyIndexTimestampMap_.insert(std::make_pair(nState_, ts));
    // auto predictedState =
    // imuPreIntegrationOPTTmp_->predict(current_pred_state.state,
    // current_pred_state.imuBias);

    // setup values
    values_.insert(pose_key_j, currentPredState.state.pose());
    values_.insert(vel_key_j, currentPredState.state.velocity());
    values_.insert(bias_key_j, currentPredState.imuBias);

    keyTimestampMap_[pose_key_j] = keyTimestampMap_[vel_key_j] =
        keyTimestampMap_[bias_key_j] = ts;

    // add acc to map
    //  IMU Factor
    boost::shared_ptr<gtsam::CombinedImuFactor>
        imu_factor = // make new IMU Factor
        boost::make_shared<gtsam::CombinedImuFactor>(
            pose_key_i, vel_key_i, pose_key_j, vel_key_j, bias_key_i,
            bias_key_j, *imuPreIntegrationOPT_);
    imu_factor->setTypeID(fgo::factor::FactorTypeID::CombinedIMU);
    imu_factor->setName("CombinedImuFactor");
    this->push_back(imu_factor);

    // imu measurement
    // const gtsam::Rot3 &dR = imuPreIntegrationOPT_->deltaRij();    // ΔR_ij
    // const gtsam::Vector3 &dV = imuPreIntegrationOPT_->deltaVij(); // Δv_ij
    // const gtsam::Vector3 &dP = imuPreIntegrationOPT_->deltaPij(); // Δp_ij
    // double dT = imuPreIntegrationOPT_->deltaTij();                // Δt

    // std::cout << "Δt: " << dT << "\n";
    // std::cout << "ΔR:\n" << dR.matrix() << "\n";
    // std::cout << "Δv^T: " << dV.transpose() << "\n";
    // std::cout << "Δp^T: " << dP.transpose() << "\n";
    // add between IMU processing factor to spline problem_

    irt_nav_msgs::msg::SensorProcessingReport thisProcessingReport;
    thisProcessingReport.header.stamp = appPtr_->now();
    thisProcessingReport.ts_measurement = appPtr_->now().seconds();
    thisProcessingReport.duration_processing = betweenOptimizationTime;
    thisProcessingReport.measurement_delay = 0.;
    thisProcessingReport.sensor_name = "IMUPreIntegrated";
    thisProcessingReport.num_measurements = imuCounter;
    thisProcessingReport.observation_available = true;

    if (pubIMUFactorReport_)
      pubIMUFactorReport_->publish(thisProcessingReport);

    // Const GNSS Clock error factor
    if (paramPtr_->addConstDriftFactor) {
      cbd_key_j = C(nState_);
      cbd_key_i = C(nState_ - 1);
      values_.insert(cbd_key_j, currentPredState.cbd);
      keyTimestampMap_[cbd_key_j] = ts;
      RCLCPP_INFO_STREAM(
          appPtr_->get_logger(),
          "MIA-CeresGraphAdapter:  adding const drift factor from "
              << cbd_key_i << " to " << cbd_key_j);
      this->addConstDriftFactor(cbd_key_i, cbd_key_j, betweenOptimizationTime,
                                currentPredState.cbdVar.diagonal());
    }

    // const vel prior factor
    if (paramPtr_->useMMFactor) {
      RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                         "constructFactorGraphOnTime:  state variable "
                             << nState_ << " with MM factor.");
      this->addMotionModelFactor(pose_key_i, vel_key_i, pose_key_j, vel_key_j,
                                 betweenOptimizationTime);
    }

    // GP prior
    if (paramPtr_->addGPPriorFactor) {
      // ToDo @zirui,
      gtsam::Matrix6 ad = gtsam::Matrix6::Identity();
      this->addGPMotionPrior(pose_key_i, vel_key_i, omega_key_i, acc_key_i,
                             pose_key_j, vel_key_j, omega_key_j, acc_key_j,
                             betweenOptimizationTime, lastAcc, currentAcc, ad);
      lastAcc = currentAcc;
    }

    if (paramPtr_->gpType == WNOJFull || paramPtr_->gpType == SingerFull ||
        paramPtr_->addConstantAccelerationFactor) {
      values_.insert(acc_key_j, currentAcc);
      keyTimestampMap_[acc_key_j] = ts;
    }

    if (paramPtr_->addGPPriorFactor || paramPtr_->addGPInterpolatedFactor) {
      keyTimestampMap_[omega_key_j] = ts; // TODO
      values_.insert(omega_key_j, currentPredState.omega);
    }
    // we reset sim_imu_dt for next interpolation.
    // current_pred_state.state =
    // imuPreIntegrationOPT_->predict(current_pred_state.state,
    // current_pred_state.imuBias);
    imuPreIntegrationOPT_->resetIntegration();
  }

  // if there are still imu measurements left over, we back them up

  if (!dataIMU.empty()) {
    RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                       "constructFactorGraphOnTime: "
                           << dataIMU.size()
                           << " imu measurements are left. Backing up...");
    dataIMURest_.resize(dataIMU.size());
    std::copy(dataIMU.begin(), dataIMU.end(), dataIMURest_.begin());
  }

  // solve problem_ with imu only -> treat as a prediction step
  // print current problem_ num of Residual blocks
  RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                     "num residual blocks , num parameter blocks | "
                         << problem_->NumResidualBlocks() << " , "
                         << problem_->NumParameterBlocks());

  // ceres::Solver::Options options;
  // options.linear_solver_type = ceres::DENSE_QR;
  // options.max_num_iterations = 10;
  // options.minimizer_progress_to_stdout = false;

  // ::ceres::Solver::Summary summary;
  // ::ceres::Solve(options, problem_.get(), &summary);
  // RCLCPP_INFO_STREAM(appPtr_->get_logger(),
  //                    "constructFactorGraphOnTime: Ceres Summary: "
  //                        << summary.FullReport());

  /*
   *     Integrating sensor
   */

  bool integrationSuccessfully = true;
  auto init_number_of_factors_ = this->size();

  auto statePair = currentPredictedBuffer_.get_all_time_buffer_pair();
  for (const auto &integrator : integratorMap_) {
    if (integrator.first == "LIOIntegrator") {
      // do not integrate
      auto lio = dynamic_cast<fgo::integrator::LIOIntegrator*>(integrator.second.get());
      imuTl_ = lio->getImuTl();
      poseAnchorECEFToLocalWorld_ = lio->getPoseAnchorECEFToLocalWorld();
    }
    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "CeresGraphAdapter: starting integrating measurement from "
            << integrator.first);

    integrationSuccessfully &= integrator.second->addFactors(
        timeGyroMap, stateIDAccMap, currentKeyIndexTimestampMap_, statePair,
        values_, keyTimestampMap_, relatedKeys_);

    size_t factorNameAfter_ = this->size();
    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "CeresGraphAdapter: integrating measurement from "
            << integrator.first << " was "
            << (integrationSuccessfully ? "successful" : "failed!"));
    
    if (integrationSuccessfully) {
      auto current_number_of_factors_ = this->size();
      RCLCPP_INFO_STREAM(
          appPtr_->get_logger(),
          "----------------------------MIA-CeresGraphAdapter: "
              << (current_number_of_factors_ - init_number_of_factors_)
              << " factors from " << integrator.first);

      for (size_t factor_i = init_number_of_factors_; factor_i < this->size();
           ++factor_i) {
        const auto &f = (*this)[factor_i];
        factor::FactorTypeID factorTypeID_ = factor::FactorTypeID::Unknown; //
        std::string factorName_ = "UnknownFactor";

        const auto it = kMap.find(std::type_index(typeid(*f)));
        if (it != kMap.end()) {
          factorTypeID_ = it->second.first;
          factorName_ = it->second.second; // const char* -> string
        } else {

          const std::string demangled =
              boost::core::demangle(typeid(*f).name());

          auto it2 = factor::FactorNameIDMap.find(demangled);
          if (it2 != factor::FactorNameIDMap.end()) {
            factorTypeID_ = static_cast<factor::FactorTypeID>(it2->second);
            factorName_ = demangled;
          } else {

            for (const auto &kv : factor::FactorNameIDMap) {
              const std::string &key = kv.first;
              if (demangled.size() >= key.size() &&
                  demangled.compare(demangled.size() - key.size(), key.size(),
                                    key) == 0) {
                factorTypeID_ = static_cast<factor::FactorTypeID>(kv.second);
                factorName_ = key;
                break;
              }
            }
          }
        }

        std::ostringstream keys_oss;
        auto fmt = gtsam::DefaultKeyFormatter;
        for (gtsam::Key k : f->keys())
          keys_oss << fmt(k) << " ";

        RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                           "factor["
                               << factor_i << "]: " << factorName_ << " (id="
                               << static_cast<unsigned>(factorTypeID_) << ")"
                               << "  keys: " << keys_oss.str());

        switch (factorTypeID_) {
        case fgo::factor::FactorTypeID::GPGPS: {
          //  cast to ...
          CHECK_EQ(f->keys().size(), 6);
          gtsam::Key k = f->keys()[0];
          size_t idx = gtsam::Symbol(k).index();

          double ts = std::numeric_limits<double>::quiet_NaN();
          if (auto it = currentKeyIndexTimestampMap_.find(idx);
              it != currentKeyIndexTimestampMap_.end()) {
            ts = it->second;
          }

          auto gps =
              boost::static_pointer_cast<fgo::factor::GPInterpolatedGPSFactor>(
                  f);
          Eigen::Vector3d l_b = gps->lb();
          Eigen::Vector3d measured = gps->measured(); // Point3 => Vector3d
          auto nm = gps->noiseModel();

          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "Add GPInterpolatedGPSFactor at "
                                 << fmt(k) << " ts=" << std::fixed << ts
                                 << " measured=" << measured.transpose());

          add_gps_factors(ts, measured, l_b, nm);

        } break;
        case fgo::factor::FactorTypeID::GPS: {
          // GPSFactor has one key
          if (f->keys().size() != 1) {
            RCLCPP_WARN(appPtr_->get_logger(),
                        "GPS factor keys size = %zu (expect 1)",
                        f->keys().size());
            break;
          }
          gtsam::Key k = f->keys()[0];

          double ts = std::numeric_limits<double>::quiet_NaN();
          if (auto it = keyTimestampMap_.find(k); it != keyTimestampMap_.end())
            ts = it->second;

          auto gps = boost::static_pointer_cast<fgo::factor::GPSFactor>(f);
          Eigen::Vector3d measured = gps->measured(); // Point3 => Vector3d
          Eigen::Vector3d l_b = gps->lb();
          auto nm = gps->noiseModel();
          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "Add GPSFactor at "
                                 << fmt(k) << " ts=" << std::fixed << ts
                                 << " measured=" << measured.transpose());

          add_gps_factors(ts, measured, l_b, nm);
          // break;
        } break;
        case fgo::factor::FactorTypeID::GPDoubleBetweenPose: {
          // 12 keys
          CHECK_EQ(f->keys().size(), 12);
          gtsam::Key k1 = f->keys()[0];
          gtsam::Key k2 = f->keys()[6];

          size_t idx1 = gtsam::Symbol(k1).index();
          size_t idx2 = gtsam::Symbol(k2).index();
          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "GPInterpolatedDoublePose3BetweenFactor keys = "
                                 << fmt(k1) << " " << fmt(k2));
          RCLCPP_WARN(appPtr_->get_logger(), "Dumping keyTimestampMap_:");

          double ts1 = std::numeric_limits<double>::quiet_NaN();
          double ts2 = std::numeric_limits<double>::quiet_NaN();
          if (auto it = currentKeyIndexTimestampMap_.find(idx1);
              it != currentKeyIndexTimestampMap_.end()) {
            ts1 = it->second;
          }

          if (auto it = currentKeyIndexTimestampMap_.find(idx2);
              it != currentKeyIndexTimestampMap_.end()) {
            ts2 = it->second;
          }
          RCLCPP_INFO_STREAM(
              appPtr_->get_logger(),
              "GPInterpolatedDoublePose3BetweenFactor timestamps = "
                  << std::fixed << ts1);
          RCLCPP_INFO_STREAM(
              appPtr_->get_logger(),
              "GPInterpolatedDoublePose3BetweenFactor timestamps = "
                  << std::fixed << ts1 << " " << std::fixed << ts2);
          auto dbt = boost::static_pointer_cast<
              fgo::factor::GPInterpolatedDoublePose3BetweenFactor>(f);
          ts1 += dbt->tau1();
          ts2 += dbt->tau2();
          ;
          gtsam::Pose3 measured = dbt->measured(); // Point3 => Vector3d
          auto nm = dbt->noiseModel();

          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "Add GPInterpolatedDoublePose3BetweenFactor at "
                                 << " ts1 - ts2 =" << std::fixed << ts1
                                 << std::fixed << ts1
                                 << " time diff = " << std::fixed << (ts2 - ts1)
                                 << " measured=" << measured.matrix());

          add_between_factors(ts1, ts2, measured, nm);
        } break;
        case fgo::factor::FactorTypeID::BetweenPose: {
          // 6 keys
          CHECK_EQ(f->keys().size(), 2);

          gtsam::Key k1 = f->keys()[0];
          gtsam::Key k2 = f->keys()[1];

          size_t idx1 = gtsam::Symbol(k1).index();
          size_t idx2 = gtsam::Symbol(k2).index();
          double ts1 = std::numeric_limits<double>::quiet_NaN();
          double ts2 = std::numeric_limits<double>::quiet_NaN();
          if (auto it = currentKeyIndexTimestampMap_.find(idx1);
              it != currentKeyIndexTimestampMap_.end()) {
            ts1 = it->second;
          }

          if (auto it = currentKeyIndexTimestampMap_.find(idx2);
              it != currentKeyIndexTimestampMap_.end()) {
            ts2 = it->second;
          }
          auto bp =
              boost::static_pointer_cast<fgo::factor::BetweenPose3Factor>(f);
          gtsam::Pose3 measured = bp->measured(); // Point3 => Vector3d
          auto nm = bp->noiseModel();
          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "Add BetweenPose at "
                                 << " ts1 - ts2 =" << std::fixed << ts1
                                 << std::fixed << ts1
                                 << " time diff = " << std::fixed << (ts2 - ts1)
                                 << " measured=" << measured.matrix());
          add_between_factors(ts1, ts2, measured, nm);

        } break;
        case fgo::factor::FactorTypeID::GPSingleBetweenPose: {
          // 6 keys
          CHECK_EQ(f->keys().size(), 7);

          gtsam::Key k1 = f->keys()[0];
          gtsam::Key k2 = f->keys()[3];

          size_t idx1 = gtsam::Symbol(k1).index();
          size_t idx2 = gtsam::Symbol(k2).index();
          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "BetweenPose keys = " << fmt(k1) << " "
                                                   << fmt(k2));
          double ts1 = std::numeric_limits<double>::quiet_NaN();
          double ts2 = std::numeric_limits<double>::quiet_NaN();
          if (auto it = currentKeyIndexTimestampMap_.find(idx1);
              it != currentKeyIndexTimestampMap_.end()) {
            ts1 = it->second;
          }

          if (auto it = currentKeyIndexTimestampMap_.find(idx2);
              it != currentKeyIndexTimestampMap_.end()) {
            ts2 = it->second;
          }

          auto bp = boost::static_pointer_cast<
              fgo::factor::GPInterpolatedSinglePose3BetweenFactor>(f);
          if (bp->isPose2Interpolated()) {
            ts2 += bp->tau();
          } else {
            ts1 += bp->tau();
          }
          gtsam::Pose3 measured = bp->measured(); // Point3 => Vector3d
          auto nm = bp->noiseModel();
          RCLCPP_INFO_STREAM(appPtr_->get_logger(),
                             "Add BetweenPose at "
                                 << " ts1 - ts2 =" << std::fixed << ts1
                                 << std::fixed << ts1
                                 << " time diff = " << std::fixed << (ts2 - ts1)
                                 << " measured=" << measured.matrix());
          add_between_factors(ts1, ts2, measured, nm);
        } break;
        default:
          break;
        }
      }
      init_number_of_factors_ = this->size();
    }
  }

  if (paramPtr_->verbose) {
    this->print("CeresGraphAdapter: ");
    values_.print("Valued: ");
  }

  if (integrationSuccessfully)
    return StatusGraphConstruction::SUCCESSFUL;
  else
    return StatusGraphConstruction::FAILED;
}

double CeresGraphAdapter::optimize(data::State &new_state) {

  // when we call this function, it means that the optimization was triggered,
  // no matter where the trigger came from this function is then stand alone and
  // independent of threading organization print
  // ceres
  // problem_ optimize
  // solver_->optimize();
  // print via RCLCPP INFO STREAM with problem_. residual block num
  // RCLCPP_INFO_STREAM(appPtr_->get_logger(),
  //                    "Ceres has "
  //                        << problem_->NumResidualBlocks() << " factors and "
  //                        << problem_->NumParameterBlocks() << " variables");
  // ceres::Solver::Options options;
  // options.linear_solver_type = ceres::DENSE_QR;
  // options.max_num_iterations = 20;
  // options.minimizer_progress_to_stdout = false;

  // ::ceres::Solver::Summary summary;
  // ::ceres::Solve(options, problem_.get(), &summary);
  // RCLCPP_INFO_STREAM(
  //     appPtr_->get_logger(),
  //     "constructFactorGraphOnTime: Ceres Summary: " << summary.FullReport());
  if (pubSpline_ && spline_) {
    geometry_msgs::msg::PoseArray out;
    out.header.frame_id = "odom";
    out.header.stamp    = appPtr_->now();
    const auto delta = std::chrono::milliseconds(10);
    const auto num_msgs = spline_->duration() / delta + 1;
    out.poses.reserve(num_msgs);

    for (hypx::Time t_i = spline_->t0(); t_i < spline_->tn(); t_i += delta){
      const hypx::Pose3 value = spline_->value(t_i);
      gtsam::Pose3 T_ecef_imu = gtsam::Pose3(gtsam::Rot3(value.Rotation().ToRotationMatrix()),
                          gtsam::Point3(value.Position().data()));
      const gtsam::Pose3 T_ecef_lid = T_ecef_imu.transformPoseFrom(imuTl_);
      const gtsam::Pose3 T_local_lid = poseAnchorECEFToLocalWorld_.transformPoseFrom(T_ecef_lid);
      const auto& pos = T_local_lid.translation(); // must expose x(), y(), z()
      
      geometry_msgs::msg::Pose pose;
      pose.position.x = static_cast<double>(pos.x());
      pose.position.y = static_cast<double>(pos.y());
      pose.position.z = static_cast<double>(pos.z());

      // orientation (quaternion)
      const auto& q = T_local_lid.rotation().toQuaternion();   // must expose x(), y(), z(), w()
      pose.orientation.x = static_cast<double>(q.x());
      pose.orientation.y = static_cast<double>(q.y());
      pose.orientation.z = static_cast<double>(q.z());
      pose.orientation.w = static_cast<double>(q.w());

      out.poses.emplace_back(std::move(pose));
    }
    pubSpline_->publish(out);
  }

  // pub_spline_.publish(*spline_, delta);
  auto ks = this->keys();
  RCLCPP_INFO_STREAM(
      appPtr_->get_logger(),
      "MIA-CeresGraphAdapter: staging unique keys = " << ks.size());
  std::chrono::time_point<std::chrono::system_clock> start =
      std::chrono::system_clock::now();
  // gtsam::Values before = solver_->calculateEstimate();
  // size_t solver_keys_before = before.size();
  // RCLCPP_INFO_STREAM(
  //     appPtr_->get_logger(),
  //     "MIA-CeresGraphAdapter: solver_keys_before = " << solver_keys_before);

  solver_->update(*this, values_, keyTimestampMap_, gtsam::FactorIndices(),
                  relatedKeys_);
  gtsam::Values result = solver_->calculateEstimate();

  RCLCPP_INFO_STREAM(
      appPtr_->get_logger(),
      "MIA-CeresGraphAdapter: solver_keys_after = " << result.size());

  gtsam::Marginals marginals;

  currentKeyIndexTimestampMap_ = solver_->keyIndexTimestamps();

  new_state.timestamp = rclcpp::Time(
      keyTimestampMap_[X(nState_)] * fgo::constants::sec2nanosec, RCL_ROS_TIME);

  try {
    marginals = solver_->getMarginals(result);
    new_state.poseVar = marginals.marginalCovariance(X(nState_));
    new_state.velVar = marginals.marginalCovariance(V(nState_));
    new_state.imuBiasVar = marginals.marginalCovariance(B(nState_));
    if (graphBaseParamPtr_->addEstimatedVarianceAfterInit) {
      preIntegratorParams_->biasAccCovariance =
          new_state.imuBiasVar.block<3, 3>(0, 0);
      preIntegratorParams_->biasOmegaCovariance =
          new_state.imuBiasVar.block<3, 3>(3, 3);
    }

    if (paramPtr_->addConstDriftFactor) {
      new_state.cbd = result.at<gtsam::Vector2>(C(nState_));
      // RCLCPP_INFO_STREAM(appPtr_->get_logger(), "CBD: " << new_state.cbd);
      new_state.cbdVar = marginals.marginalCovariance(C(nState_));
    }
    if (paramPtr_->addGPPriorFactor || paramPtr_->addGPInterpolatedFactor) {
      new_state.omega = result.at<gtsam::Vector3>(W(nState_));
      new_state.omegaVar = marginals.marginalCovariance(W(nState_));
    }

    if (graphBaseParamPtr_->publishResiduals) {
      std::vector<gtsam::NonlinearFactor::shared_ptr> factorVec;
      std::for_each(
          begin(), end(),
          [&](const gtsam::NonlinearFactor::shared_ptr &factor) -> void {
            factorVec.emplace_back(factor);
          });
      factorBuffer_.update_buffer(factorVec, new_state.timestamp);
      if (graphBaseParamPtr_->publishResidualsOnline) {
        resultMarginalBuffer_.update_buffer(std::make_pair(result, marginals),
                                            new_state.timestamp);
        factorBuffer_.cleanBeforeTime(
            currentKeyIndexTimestampMap_.begin()->second);
      } else {
        this->calculateResiduals(new_state.timestamp, result, marginals);
      }
    }
  } catch (std::exception &ex) {
    RCLCPP_ERROR_STREAM(appPtr_->get_logger(),
                        "SOLVING with exception: " << ex.what());
  }

  solver_->setMarginalizing();
  new_state.state = gtsam::NavState(result.at<gtsam::Pose3>(X(nState_)),
                                    result.at<gtsam::Vector3>(V(nState_)));
  // RCLCPP_INFO_STREAM(this->get_logger(), "State: " << std::fixed <<
  // lastOptimizedState_.state);

  new_state.imuBias = result.at<gtsam::imuBias::ConstantBias>(B(nState_));
  // RCLCPP_INFO_STREAM(this->get_logger(), "Bias: " <<
  // lastOptimizedState_.imuBias);

  new_state.accMeasured = accBuffer_.get_buffer_from_id(nState_ - 1);

  /*
   * Fetching results for all integrator
   */

  bool fetchingResultsSuccessful = true;
  for (const auto &integrator : integratorMap_) {
    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "CeresGraphAdapter: starting fetching results for the integrator: "
            << integrator.first);

    fetchingResultsSuccessful &= integrator.second->fetchResult(
        result, marginals, currentKeyIndexTimestampMap_, new_state);

    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "CeresGraphAdapter: fetching results for the integrator "
            << integrator.first << " was "
            << (fetchingResultsSuccessful ? "successful" : "failed!"));
  }

  this->resetGraph();
  auto timeOpt = std::chrono::duration_cast<std::chrono::duration<double>>(
                     std::chrono::system_clock::now() - start)
                     .count();
  if (graphBaseParamPtr_->verbose) {
    RCLCPP_INFO_STREAM(
        appPtr_->get_logger(),
        "Finished graph optimization, fetching results ..., TimeOpt: "
            << timeOpt);
  }

  return timeOpt;
}

} // namespace fgo::graph
