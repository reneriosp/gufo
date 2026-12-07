// SPDX-License-Identifier: MIT
// NVIDIA-native (mma.sync) versions of RoutedPairF16Kernel and RoutedDownF16Kernel. Included by
// kernels_gemm.hip.cpp inside its anonymous namespace under GUFO_CUDA_NATIVE only.
//
// Same staging, same weights decode and the same arithmetic as the gfx11-semantics kernels (every
// weight becomes the same F16 value through the same packed FMA, activations are the same F16 rows,
// each K32 block is two K16 products from zero in K order) but the A fragments are decoded straight
// into the m16n8k16 register layout instead of a gfx11 fragment redistributed by shuffles:
//
//   lane = 4 g + t. A (16 rows x K16): rows g and g + 8, and the lane holds, per K32 block, the 4
//   consecutive k of word t of the K16 lo half (elements 4t..4t+3) and of word t of the hi half
//   (elements 16 + 4t..). The k order inside one mma is free as long as B uses the same
//   permutation, so B (activation rows, column g = token g of an 8-token group) is read with one
//   8-byte LDS per half. The accumulators keep mma C layout: element c of half nh is row g (c < 2)
//   or g + 8, token 8 nh + 2 t + (c & 1).
//
// Not bit-identical to the emulation (the sum order inside an mma differs), within ~1e-3 relative.

namespace nm = ::gufo::ext::wmma::cuda_native;

/// (scale, -offset) as a half2 word for K32 block sb32 of a K-quant superblock header.
__device__ __forceinline__ std::uint32_t KQuantScaleBias(const uint4& h,
                                                         int sb32, bool live) {
  const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
  const std::uint32_t scale_byte = h.y >> shift;
  const std::uint32_t min_byte = h.z >> shift;
  std::uint32_t sc;
  std::uint32_t mn;
  if (sb32 < 4) {
    sc = scale_byte & 0x3FU;
    mn = min_byte & 0x3FU;
  } else {
    const std::uint32_t packed = h.w >> shift;
    sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
    mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
  }
  const __half2 dm = __builtin_bit_cast(__half2, h.x);
  const float scale = live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
  const float offset = live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
  return __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));
}

/// 16 bytes at 2-byte alignment as four registers (no local-memory staging).
__device__ __forceinline__ std::uint32_t LoadU32Align2(const std::uint8_t* p) {
  const auto* q = reinterpret_cast<const std::uint16_t*>(p);
  return static_cast<std::uint32_t>(q[0]) |
         (static_cast<std::uint32_t>(q[1]) << 16);
}

template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedPairF16NativeKernel(const void* __restrict__ w_gate,
                                   const void* __restrict__ w_up,
                                   const __half* __restrict__ x,
                                   const std::int32_t* __restrict__ tiles,
                                   const std::int32_t* __restrict__ pad_bounds,
                                   const std::int32_t* __restrict__ rows_in,
                                   const std::int32_t* __restrict__ rows_out,
                                   __half* __restrict__ out, std::size_t m,
                                   std::size_t k) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage: one nibble group
  constexpr int kTokTiles = BN / 16;
  constexpr int kRows = 64;  // output rows (gate/up pairs) per block
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr std::size_t kBlockBytes = kQ5K ? kQ5KBlockBytes : sizeof(Q4KBlock);
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kPairStride = kRows + 2;
  constexpr int kEpilogueBytes = BN * kPairStride * 2;
  constexpr int kLdsBytes =
      kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_sb = static_cast<int>(k / 256);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = (k / 256) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int g = lane_id >> 2;
  const int t4 = lane_id & 3;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;
  const int row = r_block + (wave_id * 8) + g;
  const bool row_live = row < m_i;
  const std::size_t row_off =
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
      row_bytes;
  const std::uint8_t* w_row[2] = {
      static_cast<const std::uint8_t*>(w_gate) + row_off,
      static_cast<const std::uint8_t*>(w_up) + row_off};

  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // One superblock of this lane's two rows (gate, up): header, the high bits
  // of its words, and word t of chunks 0 / 1 of each of the four groups.
  uint4 raw_header[2];
  std::uint32_t raw_qh[2][2];
  std::uint32_t raw_codes[2][4][2];
  uint4 header[2];
  std::uint32_t qh[2][2];
  std::uint32_t codes[2][4][2];
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);

  const auto fetch_stage = [&]<int G>(int sb) GUFO_INLINE_LAMBDA {
    if constexpr (G == 0) {
      constexpr int kCodeWord = (kQ5K ? 3 : 1) * 4;  // first code word
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const auto* blk = reinterpret_cast<const std::uint32_t*>(
            w_row[r] + (static_cast<std::size_t>(sb) * kBlockBytes));
        raw_header[r] = *reinterpret_cast<const uint4*>(blk);
        if constexpr (kQ5K) {
          raw_qh[r][0] = blk[4 + t4];
          raw_qh[r][1] = blk[8 + t4];
        }
#pragma unroll
        for (int gr = 0; gr < 4; ++gr) {
          raw_codes[r][gr][0] = blk[kCodeWord + (8 * gr) + t4];
          raw_codes[r][gr][1] = blk[kCodeWord + (8 * gr) + 4 + t4];
        }
      }
    }
    const int kb0 = (sb * 8) + (G * 2);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  const auto commit_stage = [&]<int G>() GUFO_INLINE_LAMBDA {
    if constexpr (G == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        header[r] = raw_header[r];
        if constexpr (kQ5K) {
          qh[r][0] = raw_qh[r][0];
          qh[r][1] = raw_qh[r][1];
        }
#pragma unroll
        for (int gr = 0; gr < 4; ++gr) {
          codes[r][gr][0] = raw_codes[r][gr][0];
          codes[r][gr][1] = raw_codes[r][gr][1];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  const __half2 magic = __floats2half2_rn(-1024.0F, -1024.0F);
  const auto compute_stage = [&]<int G>() GUFO_INLINE_LAMBDA {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      const int sb32 = (2 * G) + kb;
      // A regs per K16 half: [0] row g first half2, [1] row g + 8 first,
      // [2] row g second, [3] row g + 8 second (rows g, g + 8 = gate, up).
      unsigned a[2][4];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::uint32_t sbw = KQuantScaleBias(header[r], sb32, row_live);
        const __half2 sb = __builtin_bit_cast(__half2, sbw);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          std::uint32_t nib = (codes[r][G][half] >> (4U * kb)) & 0x0F0F0F0FU;
          if constexpr (kQ5K)
            nib |= SpreadHighBits(GatherBit(qh[r][half], sb32));
          __half2 lo, hi;
          CodesToHalves(nib, magic, scale2, bias2, lo, hi);
          a[half][r] = __builtin_bit_cast(std::uint32_t, lo);
          a[half][2 + r] = __builtin_bit_cast(std::uint32_t, hi);
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
          const int token = (j * 16) + (nh * 8) + g;
          const auto* lo_plane = reinterpret_cast<const uint2*>(
              s_act + (((kb * 4) + (t4 >> 1)) * kActStride) + token);
          const auto* hi_plane = reinterpret_cast<const uint2*>(
              s_act + (((kb * 4) + 2 + (t4 >> 1)) * kActStride) + token);
          const uint2 b_lo = lo_plane[t4 & 1];
          const uint2 b_hi = hi_plane[t4 & 1];
          if (nh == 0) {
            nm::MmaHalf<0, 0>(acc[j], a[0], b_lo.x, b_lo.y);
            nm::MmaHalf<0, 0>(acc[j], a[1], b_hi.x, b_hi.y);
          } else {
            nm::MmaHalf<0, 4>(acc[j], a[0], b_lo.x, b_lo.y);
            nm::MmaHalf<0, 4>(acc[j], a[1], b_hi.x, b_hi.y);
          }
        }
      }
    }
  };

  const auto run_stage = [&]<int G>(int sb) GUFO_INLINE_LAMBDA {
    commit_stage.template operator()<G>();
    __syncthreads();
    if constexpr (G < 3)
      fetch_stage.template operator()<G + 1>(sb);
    else if (sb + 1 < num_sb)
      fetch_stage.template operator()<0>(sb + 1);
    compute_stage.template operator()<G>();
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int sb = 0; sb < num_sb; ++sb) {
    run_stage.template operator()<0>(sb);
    run_stage.template operator()<1>(sb);
    run_stage.template operator()<2>(sb);
    run_stage.template operator()<3>(sb);
  }

  // Lane (g, t) holds gate row g in c0/c1 and the matching up row in c2/c3
  // for tokens 8 nh + 2 t + {0, 1}: SwiGLU in registers, F16 staged once so
  // the stores cover the full 64-column output row.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float gate = acc[j][(4 * nh) + e];
        const float up = acc[j][(4 * nh) + 2 + e];
        float product = up * gate;
        GUFO_PIN(product);
        float value = product * SigmoidF(gate);
        GUFO_PIN(value);
        scratch[((j * 16) + (nh * 8) + (2 * t4) + e) * kPairStride +
                wave_id * 8 + g] = __float2half(value);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
    const int flat = (unit * 256 + tid) * 2;
    const int t = t_local + flat / kRows;
    const int r = r_block + flat % kRows;
    if (t < bucket_rows && r < m_i) {
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst >= 0) {
        const auto offset = static_cast<std::size_t>(dst) * m + r;
        const int src = (flat / kRows) * kPairStride + flat % kRows;
        if (m % 2 == 0 && r + 1 < m_i) {
          *reinterpret_cast<__half2*>(out + offset) =
              *reinterpret_cast<const __half2*>(scratch + src);
        } else {
          out[offset] = scratch[src];
          if (r + 1 < m_i)
            out[offset + 1] = scratch[src + 1];
        }
      }
    }
  }
}

/// Down projection (Q5_1 / Q5_K / Q8_0 weights, F16 rows in and out) over 128-token
/// tiles; each wave owns 16 rows (g and g + 8 of its lane).
template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedDownF16NativeKernel(const void* __restrict__ w,
                                   const __half* __restrict__ x,
                                   const std::int32_t* __restrict__ tiles,
                                   const std::int32_t* __restrict__ pad_bounds,
                                   const std::int32_t* __restrict__ rows_in,
                                   const std::int32_t* __restrict__ rows_out,
                                   __half* __restrict__ out, std::size_t m,
                                   std::size_t k) {
  static_assert(kType == WeightType::kQ5_1 || kType == WeightType::kQ5_K || kType == WeightType::kQ8_0);
  constexpr bool kQ51 = kType == WeightType::kQ5_1;
  // 24-byte Q5_1 blocks (d | m, 32 high bits, 16 code bytes) start on 8-byte
  // boundaries: only 8- and 4-byte loads of them.
  constexpr int kBlockBytes = kQ51 ? 24 : 34;
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kOutStride = 128 + 8;
  constexpr int kEpiTokens = 64;
  constexpr int kEpiBytes = kEpiTokens * kOutStride * 2;
  constexpr int kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes =
      kQ5K ? (k / 256) * kQ5KBlockBytes : (k / 32) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int g = lane_id >> 2;
  const int t4 = lane_id & 3;
  const int r_block = static_cast<int>(blockIdx.x) * 128;
  bool row_live[2];
  const std::uint8_t* w_row[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = r_block + (wave_id * 16) + g + (8 * r);
    row_live[r] = row < m_i;
    w_row[r] = static_cast<const std::uint8_t*>(w) +
               (static_cast<std::size_t>(expert) * m +
                static_cast<std::size_t>(row_live[r] ? row : m_i - 1)) *
                   row_bytes;
  }

  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // Raw weights of one stage (two K32 blocks) of this lane's two rows, in two
  // sets: a stage computes from one while the next loads into the other.
  uint4 q5k_h[2][2];                    // [set][row] header
  std::uint32_t q5k_qh[2][2][2];        // [set][row][half] high-bit words
  std::uint32_t q5k_c[2][2][2];         // [set][row][half] code words (nibble group)
  std::uint32_t q8_d[2][2][BK];         // [set][row][kb] scale
  std::uint32_t q8_c[2][2][BK][2];      // [set][row][kb][half] code words
  uint2 q51_head[2][2][BK];             // [set][row][kb] d | m, high bits
  std::uint32_t q51_c[2][2][BK];        // [set][row][kb] code word t4
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);

  const auto fetch_stage = [&]<int S>(int kb0) GUFO_INLINE_LAMBDA {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if constexpr (kQ5K) {
        const int sb32 = kb0 % 8;
        const auto* sb = reinterpret_cast<const std::uint32_t*>(
            w_row[r] + static_cast<std::size_t>(kb0 / 8) * kQ5KBlockBytes);
        q5k_h[S][r] = *reinterpret_cast<const uint4*>(sb);
        q5k_qh[S][r][0] = sb[4 + t4];
        q5k_qh[S][r][1] = sb[8 + t4];
        // chunks 3 + (sb32 / 2) * 2 + {0, 1}; word t of each
        q5k_c[S][r][0] = sb[12 + ((sb32 / 2) * 8) + t4];
        q5k_c[S][r][1] = sb[12 + ((sb32 / 2) * 8) + 4 + t4];
      } else if constexpr (kQ51) {
#pragma unroll
        for (int b = 0; b < BK; ++b) {
          const std::uint8_t* blk = w_row[r] + ((kb0 + b) * kBlockBytes);
          q51_head[S][r][b] = *reinterpret_cast<const uint2*>(blk);
          q51_c[S][r][b] = *reinterpret_cast<const std::uint32_t*>(blk + 8 + (4 * t4));
        }
      } else {
#pragma unroll
        for (int b = 0; b < BK; ++b) {
          const std::uint8_t* blk = w_row[r] + ((kb0 + b) * 34);
          q8_d[S][r][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          q8_c[S][r][b][0] = LoadU32Align2(blk + 2 + (4 * t4));
          q8_c[S][r][b][1] = LoadU32Align2(blk + 2 + 16 + (4 * t4));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  constexpr float kMagic = kQ5K || kQ51 ? -1024.0F : -1152.0F;
  const __half2 magic = __floats2half2_rn(kMagic, kMagic);
  const auto compute_stage = [&]<int S>(int kb0) GUFO_INLINE_LAMBDA {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      unsigned a[2][4];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        std::uint32_t scale_bias;
        if constexpr (kQ5K) {
          scale_bias = KQuantScaleBias(q5k_h[S][r], (kb0 % 8) + kb, row_live[r]);
        } else if constexpr (kQ51) {
          scale_bias = q51_head[S][r][kb].x;  // half2 (d, m)
        } else {
          scale_bias = row_live[r] ? q8_d[S][r][kb] : 0U;  // half2 (d, 0)
        }
        const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          std::uint32_t nib;
          if constexpr (kQ5K) {
            nib = ((q5k_c[S][r][half] >> (4U * kb)) & 0x0F0F0F0FU) |
                  SpreadHighBits(GatherBit(q5k_qh[S][r][half], (kb0 % 8) + kb));
          } else if constexpr (kQ51) {
            // Elements 16 * half .. + 15: low or high nibbles, high bits from the same half of the word.
            nib = ((q51_c[S][r][kb] >> (4U * half)) & 0x0F0F0F0FU) |
                  SpreadHighBits((q51_head[S][r][kb].y >> (16 * half + 4 * t4)) & 0xFU);
          } else {
            nib = q8_c[S][r][kb][half] ^ 0x80808080U;
          }
          __half2 lo, hi;
          CodesToHalves(nib, magic, scale2, bias2, lo, hi);
          a[half][r] = __builtin_bit_cast(std::uint32_t, lo);
          a[half][2 + r] = __builtin_bit_cast(std::uint32_t, hi);
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
          const int token = (j * 16) + (nh * 8) + g;
          const auto* lo_plane = reinterpret_cast<const uint2*>(
              s_act + (((kb * 4) + (t4 >> 1)) * kActStride) + token);
          const auto* hi_plane = reinterpret_cast<const uint2*>(
              s_act + (((kb * 4) + 2 + (t4 >> 1)) * kActStride) + token);
          const uint2 b_lo = lo_plane[t4 & 1];
          const uint2 b_hi = hi_plane[t4 & 1];
          if (nh == 0) {
            nm::MmaHalf<0, 0>(acc[j], a[0], b_lo.x, b_lo.y);
            nm::MmaHalf<0, 0>(acc[j], a[1], b_hi.x, b_hi.y);
          } else {
            nm::MmaHalf<0, 4>(acc[j], a[0], b_lo.x, b_lo.y);
            nm::MmaHalf<0, 4>(acc[j], a[1], b_hi.x, b_hi.y);
          }
        }
      }
    }
  };

  const auto run_stage = [&]<int S>(int kb0) GUFO_INLINE_LAMBDA {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
    __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage.template operator()<1 - S>(kb0 + BK);
    compute_stage.template operator()<S>(kb0);
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
    run_stage.template operator()<0>(kb0);
    if (kb0 + BK < num_kb)
      run_stage.template operator()<1>(kb0 + BK);
  }

  // Lane (g, t) holds rows g (c0, c1) and g + 8 (c2, c3) of the wave's 16
  // rows for tokens 8 nh + 2 t + {0, 1}: stage F16 values per half tile, then
  // store each token's 128 rows as 16-byte chunks.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int part = 0; part < BN / kEpiTokens; ++part) {
    if (part * (kEpiTokens / 16) >= live_tok_tiles)
      break;
    if (part > 0)
      __syncthreads();
#pragma unroll
    for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
      const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
      for (int nh = 0; nh < 2; ++nh)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = (jj * 16) + (nh * 8) + (2 * t4) + (c & 1);
          const int rr = g + (8 * (c >> 1));
          scratch[tok * kOutStride + (wave_id * 16) + rr] =
              __float2half(acc[j][(4 * nh) + c]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < kEpiTokens * 16 / 256; ++unit) {
      const int flat = (unit * 256) + tid;
      const int tr = flat / 16;
      const int chunk = flat % 16;
      const int t = t_local + (part * kEpiTokens) + tr;
      const int r = r_block + (chunk * 8);
      if (t >= bucket_rows || r >= m_i)
        continue;
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst < 0)
        continue;
      const __half* src = scratch + (tr * kOutStride) + (chunk * 8);
      __half* o = out + (static_cast<std::size_t>(dst) * m) + r;
      if (m % 8 == 0) {
        *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (int e = 0; e < 8 && r + e < m_i; ++e)
          o[e] = src[e];
      }
    }
  }
}
