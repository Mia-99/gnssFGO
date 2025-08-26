// hyperion/hyperion_spline_alias.hpp
#pragma once

// #include "hyperion/groups/forward.hpp"
#include <hyperion/hyperion.hpp>
#include <hyperion/forward.hpp>
#include "hyperion/utils/clock.hpp"


namespace hypx {

using Scalar = double;
using Pose3  = sym::Pose3<Scalar>;            
using Rot3  = sym::Rot3<Scalar>;            
constexpr auto kSplineType   = hyperion::SplineType::ZSPLINE;
constexpr int  kSplineDegree = 3;
using Evaluator = hyperion::UniformSplineEvaluator<Pose3, kSplineType, kSplineDegree>;
using ClockT = hyperion::Clock;
using Spline                      = hyperion::Spline<Evaluator, ClockT>;
using SplineWithCovarianceType    = hyperion::SplineWithCovariance<Evaluator, ClockT>;
using SplinePublisher             = hyperion::SplinePublisher;
using SplineWithCovariancePublisher = hyperion::SplineWithCovariancePublisher;
using Duration = ClockT::Duration;
using Time     = ClockT::Time;


} // namespace hypx
