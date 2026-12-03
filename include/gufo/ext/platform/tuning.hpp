#pragma once

// Platform tuning of this fork (GUFO_PLATFORM_TUNING): per-platform defaults
// for the launch and transfer paths a model takes (kernel copies, flushes
// before waits, deeper prefetch, upload order).
#include "src/platform/os/tuning.hpp"
