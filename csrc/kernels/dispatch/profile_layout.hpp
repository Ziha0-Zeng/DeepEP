#pragma once
#include <cstdint>

namespace dispatch_timeline {
// One GM row per AIV. At EP512, each rear worker receives at most 16 sources.
constexpr uint32_t kWords = 144U, kSourceWords = 4U, kVersion = 1U;
enum Field : uint32_t {
    StoresDrained, FmAddressReady, FmQuietEnd, ForwardPlanReady, LocalCopyPublished,
    LocalCopyJoinEnd, LocalForwardDrainBegin, ClosQuietEnd, WeightEpochReady,
    WeightReceiveBegin, WeightReceiveEnd, ScaleEpochReady, Version = 15U,
    WeightSources = 16U, ScaleSources = 80U
};
}  // namespace dispatch_timeline
