// CUDA shim: <hipcub/block/block_radix_sort.hpp> -> CUB (CCCL ships with CUDA 13).
#pragma once
#include <cub/block/block_radix_sort.cuh>
namespace hipcub {
template <class Key, int BlockThreads, int ItemsPerThread, class Value = cub::NullType>
using BlockRadixSort = cub::BlockRadixSort<Key, BlockThreads, ItemsPerThread, Value>;
}
