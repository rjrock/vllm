#include "core/cuda_compat.h"
#include "dispatch_utils.h"
#include "torch_utils.h"

#include <cstring>

#ifndef USE_ROCM
  #include <cub/cub.cuh>
#else
  #include <hipcub/hipcub.hpp>
#endif

namespace vllm {

// The 512-thread kernels are latency bound (one block per row, many rows): keep
// them at the 6 waves per SIMD (3 blocks per CU) that the original reached, by
// capping the registers at 80 per thread.
#ifdef USE_ROCM
  #define VLLM_TOPK_OCCUPANCY __attribute__((amdgpu_waves_per_eu(6, 8)))
#else
  #define VLLM_TOPK_OCCUPANCY
#endif

// Order-preserving 32-bit key of a score: a smaller key is a larger score.
// -0.0 and +0.0 are the same score (they tie), so -0.0 maps to the +0.0 key.
static inline __device__ uint32_t orderedKey(float x) {
  uint32_t bits = __float_as_uint(x);
  bits = bits == 0x80000000u ? 0u : bits;
  return (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
}

template <int step>
static inline __device__ uint32_t extractBinIdx(float x) {
  if constexpr (step == 0) {
    __half hx = __float2half(x == 0.0f ? 0.0f : x);  // -0.0 ties with +0.0
    uint16_t bits = __half_as_ushort(hx);
    bits = (bits & 0x8000) ? bits : ~bits & 0x7fff;
    return bits >> 5;
  } else {
    uint32_t bits = orderedKey(x);
    if constexpr (step == 1) {
      return bits >> 21;
    } else if constexpr (step == 2) {
      return (bits >> 10) & 0x7ff;
    } else if constexpr (step == 3) {
      return bits & 0x3ff;
    }
  }
}

template <int shift>
static inline __device__ bool isPartialMatch(float x, uint32_t pattern) {
  if constexpr (shift == 0) {
    return true;
  }
  return (orderedKey(x) ^ pattern) >> shift == 0;
}

/**
 * Map a Func over the input data, using vectorized load instructions if
 * possible.
 *
 * @tparam T element type
 * @tparam IdxT indexing type
 * @tparam Func void (T x, IdxT idx)
 *
 * @param thread_rank rank of the calling thread among all participating threads
 * @param num_threads number of the threads that participate in processing
 * @param in the input data
 * @param len the number of elements to read
 * @param f the lambda taking two arguments (T x, IdxT idx)
 */
template <typename T, typename idxT, typename Func>
__device__ void vectorized_process(size_t thread_rank, size_t num_threads,
                                   const T* in, idxT len, Func f) {
  // Use dynamic WARP_SIZE from cuda_compat.h to support both
  // Wave64 (MI300X/gfx942) and Wave32 (Strix Halo/gfx1151) architectures
  constexpr int kWarpSize = WARP_SIZE;
  using WideT = float4;
  if constexpr (sizeof(T) >= sizeof(WideT)) {
    for (idxT i = thread_rank; i < len; i += num_threads) {
      f(in[i], i);
    }
  } else {
    static_assert(sizeof(WideT) % sizeof(T) == 0);
    constexpr int items_per_scalar = sizeof(WideT) / sizeof(T);
    // TODO: it's UB
    union {
      WideT scalar;
      T array[items_per_scalar];
    } wide;

    int skip_cnt =
        (reinterpret_cast<size_t>(in) % sizeof(WideT))
            ? ((sizeof(WideT) - reinterpret_cast<size_t>(in) % sizeof(WideT)) /
               sizeof(T))
            : 0;
    if (skip_cnt > len) {
      skip_cnt = len;
    }
    const WideT* in_cast = reinterpret_cast<decltype(in_cast)>(in + skip_cnt);
    const idxT len_cast = (len - skip_cnt) / items_per_scalar;

    for (idxT i = thread_rank; i < len_cast; i += num_threads) {
      wide.scalar = in_cast[i];
      const idxT real_i = skip_cnt + i * items_per_scalar;
#pragma unroll
      for (int j = 0; j < items_per_scalar; ++j) {
        f(wide.array[j], real_i + j);
      }
    }

    static_assert(kWarpSize >= items_per_scalar);
    // and because items_per_scalar > skip_cnt, kWarpSize > skip_cnt
    // no need to use loop
    if (thread_rank < skip_cnt) {
      f(in[thread_rank], thread_rank);
    }
    // because len_cast = (len - skip_cnt) / items_per_scalar,
    // len_cast * items_per_scalar + items_per_scalar > len - skip_cnt;
    // and so
    // len - (skip_cnt + len_cast * items_per_scalar) < items_per_scalar <=
    // kWarpSize no need to use loop
    const idxT remain_i = skip_cnt + len_cast * items_per_scalar + thread_rank;
    if (remain_i < len) {
      f(in[remain_i], remain_i);
    }
  }
}

// How the positions of the selected elements are collected before they are put
// in ascending order.
constexpr int kCollectList = 1;    // a list, put in order window by window
constexpr int kCollectBitmap = 2;  // a bitmap over the row

// One histogram pass of the radix select, followed (when the threshold bin is
// small enough) by one pass over the row that collects what the selection
// needs. Nothing here depends on the order in which threads arrive at an
// atomic: histogram counts are order independent, and the lists that are
// filled in arrival order are only used as sets (they are put in order by
// position before anything is emitted).
//
// On return, smemFoundTopKValues[0] holds the number of elements that are
// strictly better than the threshold bin, provided the pass is conclusive
// (the threshold bin fits the final items, or step >= 1).
//
// If the threshold bin fits, the pass gathers its elements as (key, position)
// pairs, and, depending on `collectMode`, records the positions of the
// elements better than the bin in the list `smemOutput` (counted in
// *smemListCount) or in the bitmap (the histogram's shared memory, which
// is free by then).
template <int step, int kNumThreadsPerBlock, int kNumBins, int kNumFinalItems,
          bool useTopK512Optimization, typename SmemHistoType,
          typename SmemItemsType>
__device__ bool processHistogramStep(
    const float* logits, const int* indices, bool mergeBlocks, int rowEnd,
    uint32_t& logitPattern, int& thresholdBinIdx, int* smemThresholdBinIdx,
    int* smemThresholdPrefix, int* smemFinalDstIdx, int* smemFinalBinSize,
    int* smemFoundTopKValues, SmemHistoType& smemHisto,
    SmemItemsType& smemItems, int* smemOutput, int* smemListCount,
    int collectMode, int stride1, int rowStart, int topK) {
  // Clear the histogram.
#pragma unroll
  for (int idx = threadIdx.x; idx < kNumBins; idx += kNumThreadsPerBlock) {
    smemHisto.histo.data[idx] = 0;
  }

  // Make sure the histogram is ready.
  __syncthreads();

  // Update pattern
  constexpr auto patternShift = step < 2 ? 0 : step == 2 ? 21 : 10;
  if constexpr (step == 2) {
    logitPattern = static_cast<uint32_t>(thresholdBinIdx & 0x7ff)
                   << patternShift;
  } else if constexpr (step == 3) {
    logitPattern |= static_cast<uint32_t>(thresholdBinIdx & 0x7ff)
                    << patternShift;
  }

  int negativeInfinityCount = 0;
  auto distributeToBins = [&](float logit, int /* idx */ = 0) {
    if (isPartialMatch<patternShift>(logit, logitPattern)) {
      uint32_t binIdx = extractBinIdx<step>(logit);
      if (useTopK512Optimization && __float_as_uint(logit) == 0xff800000u) {
        ++negativeInfinityCount;
      } else {
        atomicAdd(&smemHisto.histo.data[binIdx], 1);
      }
    }
  };

  // Distribute the elements to the histogram bins.
  if (stride1 == 1) {
    vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart,
                       rowEnd - rowStart, distributeToBins);
  } else {
    for (int idx = rowStart + threadIdx.x; idx < rowEnd;
         idx += kNumThreadsPerBlock) {
      float logit = logits[idx * stride1];
      distributeToBins(logit, idx);
    }
  }
  if constexpr (useTopK512Optimization) {
    if (negativeInfinityCount > 0) {
      const auto bin = extractBinIdx<step>(-INFINITY);
      atomicAdd(&smemHisto.histo.data[bin], negativeInfinityCount);
    }
  }
  // Make sure the histogram is ready.
  __syncthreads();

  // Reads the number of elements already known to be in the top-k
  int lastValue = smemFoundTopKValues[0];

  for (int round = 0; round < kNumBins / kNumThreadsPerBlock; round++) {
    // Read the values from SMEM.
    int idx = threadIdx.x + kNumThreadsPerBlock * round;
    int binCount{0};
    binCount = smemHisto.histo.data[idx];

    // Make sure each thread has read its value.
    __syncthreads();

    // Compute the prefix sum.
    int prefixSum{0}, totalSum{0};
    using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
    Scan(smemHisto.histo.scan).ExclusiveSum(binCount, prefixSum, totalSum);

    // Update the histogram with the prefix sums.
    prefixSum += lastValue;
    totalSum += lastValue;
    smemHisto.histo.data[idx] = prefixSum;

    // Make sure the data is in shared memory.
    __syncthreads();

    // Find the last valid bin.
    bool foundThreshold = false;
    if (prefixSum < topK) {
      int nextPrefixSum = threadIdx.x == kNumThreadsPerBlock - 1
                              ? totalSum
                              : smemHisto.histo.data[idx + 1];

      if (nextPrefixSum >= topK) {
        smemThresholdBinIdx[0] = idx;
        smemThresholdPrefix[0] = prefixSum;
        smemFinalBinSize[0] = nextPrefixSum - prefixSum;
        foundThreshold = true;
      }
    }

    // Early exit: if any thread found the threshold, we can skip remaining
    // rounds
    if (__syncthreads_or(foundThreshold)) {
      break;
    }

    lastValue = totalSum;
  }

  // Every thread is past the last read of the histogram: it can be reused as
  // the (cleared) bitmap. The barrier below publishes it.
  uint32_t* smemBitmap = reinterpret_cast<uint32_t*>(smemHisto.histo.data);
  if (collectMode == kCollectBitmap) {
    static_assert(kNumBins == 2048);
    for (int w = threadIdx.x; w < ((rowEnd - rowStart + 31) >> 5);
         w += kNumThreadsPerBlock) {
      smemBitmap[w] = 0;
    }
  }

  // Make sure the data is in shared memory.
  __syncthreads();

  // The threshold bin.
  thresholdBinIdx = smemThresholdBinIdx[0];
  // Resolve a -inf cutoff with exact tie emission, keeping sort padding out.
  const bool finalBinFits =
      smemFinalBinSize[0] <= kNumFinalItems &&
      !(useTopK512Optimization && step < 3 &&
        isPartialMatch<patternShift>(-INFINITY, logitPattern) &&
        thresholdBinIdx == extractBinIdx<step>(-INFINITY));

  // Step 0 bins the half-precision value: when its threshold bin does not fit,
  // step 1 restarts on the full row and nothing found here counts.
  if (threadIdx.x == 0 && (finalBinFits || step >= 1)) {
    smemFoundTopKValues[0] = smemThresholdPrefix[0];
  }

  if (finalBinFits) {
    // Elements are "better than the bin" or "in the bin" by comparing the
    // key's bits above the bin's lowest bit with the threshold's.
    constexpr int kBinShift = step == 1 ? 21 : step == 2 ? 10 : 0;
    [[maybe_unused]] const uint32_t binPrefix =
        (logitPattern >> kBinShift) | static_cast<uint32_t>(thresholdBinIdx);
    auto classify = [&](float logit, int pos) {
      uint32_t key = orderedKey(logit);
      bool better, inBin;
      if constexpr (step == 0) {
        uint32_t bin = extractBinIdx<0>(logit);
        better = bin < static_cast<uint32_t>(thresholdBinIdx);
        inBin = bin == static_cast<uint32_t>(thresholdBinIdx);
      } else {
        uint32_t prefix = key >> kBinShift;
        better = prefix < binPrefix;
        inBin = prefix == binPrefix;
      }
      if (!better && !inBin) return;
      // Padding of a split block's candidate list is not an element.
      if (mergeBlocks && indices[pos] < 0) return;
      if (better) {
        if (collectMode == kCollectBitmap) {
          atomicOr(&smemBitmap[pos >> 5], 1u << (pos & 31));
        } else if (collectMode == kCollectList) {
          const int listIdx = atomicAdd(smemListCount, 1);
          if (listIdx < topK) smemOutput[listIdx] = pos;
        }
      } else {
        // Ordered like the elements: better score first, then lower position.
        const int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
        if (dstIdx < kNumFinalItems) {
          smemItems.items[dstIdx] =
              (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(pos);
        }
      }
    };
    if (stride1 == 1) {
      vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart,
                         rowEnd - rowStart, classify);
    } else {
      for (int idx = rowStart + threadIdx.x; idx < rowEnd;
           idx += kNumThreadsPerBlock) {
        classify(logits[idx * stride1], idx - rowStart);
      }
    }
  }

  // Make sure the lists are in shared memory.
  __syncthreads();

  // Check if we should continue to next step
  return !finalBinFits;
}

// Selects the top-k elements of a row as a deterministic function of the
// scores: the k best by (score descending, position ascending), written in
// ascending position order, padded with -1 (the layout of the shortcut for
// rows of at most topK elements, so those rows are unchanged).
//
// 1. Locate the threshold bin of the k-th best key with the half - 11 - 11 -
//    10 bit histogram passes. Only histogram counts are used.
// 2. A pass over the row records the elements better than the bin, and the
//    (key, position) pairs of the elements in the bin.
// 3. The elements of the bin are ranked against each other by (key, position):
//    those ranked below `topK - found` complete the top-k. The positions
//    break ties, so no choice is left to thread timing.
// 4. The positions of the selected elements are put in ascending order
//    through a bitmap: directly for rows of up to kBitmapWords * 32
//    positions, else one window of that many positions at a time. When more
//    than kNumFinalItems elements share the k-th key, an ordered compaction
//    pass over the row finds them instead.
//
// In the split decode path each block returns its top-k in ascending position
// order and the merge sees the blocks concatenated in position order, so the
// merge breaks ties by the lowest original position as well.
template <int kNumThreadsPerBlock, int kNumBins, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false,
          bool deviceLengthAware = false, bool useTopK512Optimization = false>
static __device__ void topKPerRowJob(const int* indices, const float* logits,
                                     int rowStart, int rowEnd, int* outIndices,
                                     float* outLogits, int stride1, int topK) {
  static_assert(!deviceLengthAware || multipleBlocksPerRow != mergeBlocks);
  static_assert(!useTopK512Optimization || kNumThreadsPerBlock == 1024);
  // The number of (key, position) pairs the threshold bin may hold.
  static constexpr int kNumFinalItems = 1024;
  // The bitmap that puts positions in order covers this many words of 32
  // positions (it reuses the histogram's shared memory).
  static constexpr int kBitmapWords = kNumBins;
  // The class to compute the inclusive prefix-sum over the histogram.
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
  // The class to compute the output positions of the ordered compaction: a
  // (better, tied) pair of counts packed in 64 bits, better in the upper half.
  using CompactScan = cub::BlockScan<unsigned long long, kNumThreadsPerBlock>;
  // Short rows are ordered by one wave.
  constexpr int kWarpSize = WARP_SIZE;
  // Elements per thread in one compaction tile (bounded by the mask width).
  static constexpr int kMaxItemsPerThread = 16;

  // The structure to store the final items (for the final pass).
  struct FinalItems {
    // (key << 32) | position of the elements of the threshold bin.
    uint64_t items[kNumFinalItems];
  };

  struct Histogram {
    typename Scan::TempStorage scan;
    int data[kNumBins];
  };

  // Shared memory of the histogram passes, the bitmap and the ordered
  // compaction, which are never live at the same time.
  __shared__ union {
    Histogram histo;
    typename CompactScan::TempStorage compactScan;
  } smemHisto;
  // The final items.
  __shared__ FinalItems smemItems;

  // Shared memory to store the selected positions (the first topK entries).
  extern __shared__ int32_t smemOutput[];
  // Bit p is set when position p is selected.
  uint32_t* smemBitmap = reinterpret_cast<uint32_t*>(smemHisto.histo.data);

  // Shared memory to store the threshold bin.
  __shared__ int smemThresholdBinIdx[1];
  // Number of elements strictly better than the threshold bin.
  __shared__ int smemThresholdPrefix[1];
  // Shared memory counter to register the candidates for the final phase.
  __shared__ int smemFinalDstIdx[1];
  // Shared memory to determine if the threshold bin fits in the final items.
  __shared__ int smemFinalBinSize[1];
  // Shared memory to keep track of the top-k values found so far by the
  // previous iterations
  __shared__ int smemFoundTopKValues[1];
  // Number of selected positions in smemOutput.
  __shared__ int smemListCount[1];
  // For the ordered compaction: the k-th best key and the number of elements
  // equal to it that are part of the top-k.
  __shared__ uint32_t smemThresholdKey[1];
  __shared__ int smemNeedTied[1];

  // The length of the row.
  int rowLen = rowEnd - rowStart;

  // Shortcut if the length of the row is smaller than Top-K. The indices are
  // in ascending order.
  if (rowLen <= topK) {
    for (int rowIt = threadIdx.x; rowIt < rowLen;
         rowIt += kNumThreadsPerBlock) {
      if constexpr (multipleBlocksPerRow) {
        outIndices[rowIt] = rowIt + rowStart;
        outLogits[rowIt] = logits[rowIt + rowStart];
      } else {
        outIndices[rowIt] = rowIt;
      }
    }
    for (int rowIt = rowLen + threadIdx.x; rowIt < topK;
         rowIt += kNumThreadsPerBlock) {
      outIndices[rowIt] = -1;
      if constexpr (multipleBlocksPerRow) {
        outLogits[rowIt] = useTopK512Optimization ? -INFINITY : -FLT_MAX;
      }
    }

    return;
  }
  const bool bitmapped = rowLen <= kBitmapWords * 32;
  const int collectMode = bitmapped ? kCollectBitmap : kCollectList;
  // Initialize values
  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
    smemFoundTopKValues[0] = 0;
    smemListCount[0] = 0;
    smemNeedTied[0] = 0;
  }
  __syncthreads();
  int thresholdBinIdx = -1;
  uint32_t logitPattern = 0;

#define VLLM_TOPK_STEP(STEP)                                                   \
  processHistogramStep<STEP, kNumThreadsPerBlock, kNumBins, kNumFinalItems,    \
                       useTopK512Optimization>(                                \
      logits, indices, mergeBlocks, rowEnd, logitPattern, thresholdBinIdx,     \
      smemThresholdBinIdx, smemThresholdPrefix, smemFinalDstIdx,               \
      smemFinalBinSize, smemFoundTopKValues, smemHisto, smemItems, smemOutput, \
      smemListCount, collectMode, stride1, rowStart, topK)

  // Step 0: Process first 11 bits of half representation
  bool binTooLarge = VLLM_TOPK_STEP(0);
  // Step 1: Process next 11 bits
  if (binTooLarge) binTooLarge = VLLM_TOPK_STEP(1);
  // Step 2: Process next 11 bits
  if (binTooLarge) binTooLarge = VLLM_TOPK_STEP(2);
  // Step 3: Process last 10 bits. The threshold bin of this step holds
  // elements with one and the same key.
  if (binTooLarge) binTooLarge = VLLM_TOPK_STEP(3);
#undef VLLM_TOPK_STEP

  if (binTooLarge) {
    // Step 3's threshold bin holds more than kNumFinalItems elements of one
    // key: the key is known, the tied elements are picked by the ordered
    // compaction pass below.
    if (threadIdx.x == 0) {
      smemThresholdKey[0] = logitPattern | (thresholdBinIdx & 0x3ff);
      smemNeedTied[0] = topK - smemFoundTopKValues[0];
    }
  } else {
    // The threshold bin fits: the elements of the top-k that are in it are
    // those ranked below `rank` among its (key, position) pairs.
    const int numItems = min(smemFinalDstIdx[0], kNumFinalItems);
    const int rank = topK - smemFoundTopKValues[0];  // <= numItems
    // (The ordered compaction needs the k-th key, so it ranks them anyway.)
    const bool keepAll = numItems <= rank;
    for (int i = threadIdx.x; i < numItems; i += kNumThreadsPerBlock) {
      const uint64_t item = smemItems.items[i];
      int below = 0;
      if (!keepAll) {
#pragma unroll 4
        for (int j = 0; j < numItems; j++) {
          below += smemItems.items[j] < item;
        }
      }
      if (below < rank) {
        const int pos = static_cast<int>(item & 0xffffffffu);
        if (collectMode == kCollectBitmap) {
          atomicOr(&smemBitmap[pos >> 5], 1u << (pos & 31));
        } else {
          const int listIdx = atomicAdd(smemListCount, 1);
          if (listIdx < topK) smemOutput[listIdx] = pos;
        }
      }
    }
  }
  __syncthreads();

  if (!binTooLarge) {
    auto emit = [&](int slot, int pos) {
      if (slot >= topK) return;
      if constexpr (mergeBlocks) {
        outIndices[slot] = indices[pos];
      } else if constexpr (multipleBlocksPerRow) {
        outIndices[slot] = pos + rowStart;
        outLogits[slot] =
            logits[static_cast<int64_t>(rowStart + pos) * stride1];
      } else {
        outIndices[slot] = pos;
      }
    };
    int count;
    const int numWords = (rowLen + 31) >> 5;
    if (bitmapped && numWords <= kWarpSize) {
      // Short rows: one wave, one word per lane, no block-wide barrier.
      if (threadIdx.x < kWarpSize) {
        uint32_t bits = threadIdx.x < numWords ? smemBitmap[threadIdx.x] : 0u;
        // Inclusive scan of the popcounts across the lanes.
        const int mine = __popc(bits);
        int inclusive = mine;
        for (int offset = 1; offset < kWarpSize; offset <<= 1) {
          const int below =
              VLLM_SHFL_UP_SYNC_WIDTH(inclusive, offset, kWarpSize);
          if (static_cast<int>(threadIdx.x) >= offset) inclusive += below;
        }
        int slot = inclusive - mine;
        const int total =
            VLLM_SHFL_SYNC_WIDTH(inclusive, kWarpSize - 1, kWarpSize);
        while (bits) {
          emit(slot++, (threadIdx.x << 5) + __ffs(bits) - 1);
          bits &= bits - 1;
        }
        // Normally exactly topK elements are kept; pad otherwise.
        for (int i = min(total, topK) + threadIdx.x; i < topK; i += kWarpSize) {
          outIndices[i] = -1;
          if constexpr (multipleBlocksPerRow) {
            outLogits[i] = useTopK512Optimization ? -INFINITY : -FLT_MAX;
          }
        }
      }
      return;
    }
    if (bitmapped) {
      // The set bits in ascending order: a scan over the popcounts of the
      // words, each thread owning consecutive words.
      const int wordsPerThread =
          (numWords + kNumThreadsPerBlock - 1) / kNumThreadsPerBlock;
      const int firstWord = threadIdx.x * wordsPerThread;
      int mine = 0;
      for (int w = firstWord; w < min(firstWord + wordsPerThread, numWords);
           w++) {
        mine += __popc(smemBitmap[w]);
      }
      int slot, total;
      cub::BlockScan<int, kNumThreadsPerBlock>(smemHisto.histo.scan)
          .ExclusiveSum(mine, slot, total);
      for (int w = firstWord; w < min(firstWord + wordsPerThread, numWords);
           w++) {
        uint32_t bits = smemBitmap[w];
        while (bits) {
          emit(slot++, (w << 5) + __ffs(bits) - 1);
          bits &= bits - 1;
        }
      }
      count = min(total, topK);
    } else {
      // The selected positions are in a list, in arrival order. Order them
      // one window of kBitmapWords * 32 positions at a time.
      const int listed = min(smemListCount[0], topK);
      int emitted = 0;
      for (int base = 0; base < rowLen; base += kBitmapWords * 32) {
        const int windowWords = min(kBitmapWords, (rowLen - base + 31) >> 5);
        for (int w = threadIdx.x; w < windowWords; w += kNumThreadsPerBlock) {
          smemBitmap[w] = 0;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < listed; i += kNumThreadsPerBlock) {
          const unsigned bit = smemOutput[i] - base;
          if (bit < kBitmapWords * 32) {
            atomicOr(&smemBitmap[bit >> 5], 1u << (bit & 31));
          }
        }
        __syncthreads();
        const int wordsPerThread =
            (windowWords + kNumThreadsPerBlock - 1) / kNumThreadsPerBlock;
        const int firstWord = threadIdx.x * wordsPerThread;
        int mine = 0;
        for (int w = firstWord;
             w < min(firstWord + wordsPerThread, windowWords); w++) {
          mine += __popc(smemBitmap[w]);
        }
        int slot, total;
        cub::BlockScan<int, kNumThreadsPerBlock>(smemHisto.histo.scan)
            .ExclusiveSum(mine, slot, total);
        slot += emitted;
        for (int w = firstWord;
             w < min(firstWord + wordsPerThread, windowWords); w++) {
          uint32_t bits = smemBitmap[w];
          while (bits) {
            emit(slot++, base + (w << 5) + __ffs(bits) - 1);
            bits &= bits - 1;
          }
        }
        emitted += total;
        // The scan storage and the bitmap are reused by the next window.
        __syncthreads();
      }
      count = min(emitted, topK);
    }

    // Normally exactly topK elements are kept; pad otherwise.
    for (int i = count + threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
      outIndices[i] = -1;
      if constexpr (multipleBlocksPerRow) {
        outLogits[i] = useTopK512Optimization ? -INFINITY : -FLT_MAX;
      }
    }
    return;
  }

  const uint32_t thresholdKey = smemThresholdKey[0];
  const int needTied = smemNeedTied[0];

  // Ordered compaction. Each thread owns `itemsPerThread` consecutive
  // positions of a tile, so a block scan over per-thread counts gives every
  // kept element its output slot.
  const int itemsPerThread =
      min(kMaxItemsPerThread,
          (rowLen + kNumThreadsPerBlock - 1) / kNumThreadsPerBlock);
  const int tileSize = itemsPerThread * kNumThreadsPerBlock;
  unsigned long long runningCounts = 0;  // better << 32 | tied, so far
  for (int tileBase = 0; tileBase < rowLen; tileBase += tileSize) {
    const int first = tileBase + threadIdx.x * itemsPerThread;
    uint32_t betterMask = 0, tiedMask = 0;
    unsigned int numBetter = 0, numTied = 0;
    for (int j = 0; j < itemsPerThread; j++) {
      const int pos = first + j;
      if (pos < rowLen) {
        // Padding of a split block's candidate list is not an element.
        if (mergeBlocks && indices[pos] < 0) continue;
        const uint32_t key =
            orderedKey(logits[static_cast<int64_t>(rowStart + pos) * stride1]);
        if (key < thresholdKey) {
          betterMask |= 1u << j;
          ++numBetter;
        } else if (key == thresholdKey) {
          tiedMask |= 1u << j;
          ++numTied;
        }
      }
    }
    unsigned long long before, tileCounts;
    CompactScan(smemHisto.compactScan)
        .ExclusiveSum(
            (static_cast<unsigned long long>(numBetter) << 32) | numTied,
            before, tileCounts);
    // The scan storage is reused by the next tile.
    __syncthreads();
    before += runningCounts;
    runningCounts += tileCounts;
    int betterBefore = static_cast<int>(before >> 32);
    int tiedBefore = static_cast<int>(before & 0xffffffffu);
    for (int j = 0; j < itemsPerThread; j++) {
      const bool isBetter = (betterMask >> j) & 1u;
      const bool isTied = (tiedMask >> j) & 1u;
      if (!isBetter && !isTied) continue;
      // The kept elements before this one: all the better ones and the first
      // `needTied` tied ones.
      if (isBetter || tiedBefore < needTied) {
        const int slot = betterBefore + min(tiedBefore, needTied);
        if (slot < topK) {
          const int pos = first + j;
          if constexpr (mergeBlocks) {
            outIndices[slot] = indices[pos];
          } else if constexpr (multipleBlocksPerRow) {
            outIndices[slot] = pos + rowStart;
            outLogits[slot] =
                logits[static_cast<int64_t>(rowStart + pos) * stride1];
          } else {
            outIndices[slot] = pos;
          }
        }
      }
      betterBefore += isBetter;
      tiedBefore += isTied;
    }
  }

  // Normally exactly topK elements are kept; pad otherwise.
  const int numKept = min(
      topK, static_cast<int>(runningCounts >> 32) +
                min(static_cast<int>(runningCounts & 0xffffffffu), needTied));
  for (int i = numKept + threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
    outIndices[i] = -1;
    if constexpr (multipleBlocksPerRow) {
      outLogits[i] = useTopK512Optimization ? -INFINITY : -FLT_MAX;
    }
  }
}

template <int kNumThreadsPerBlock, bool useRadixSort>
static __global__ __launch_bounds__(kNumThreadsPerBlock) VLLM_TOPK_OCCUPANCY
    void topKPerRowPrefill(const float* logits, const int* rowStarts,
                           const int* rowEnds, int* outIndices, int stride0,
                           int stride1, const int topK, const int offsetIndex) {
  // The number of bins in the histogram.
  static constexpr int kNumBins = 2048;

  // The row computed by this block.
  int rowIdx = blockIdx.x + offsetIndex;

  // The range of logits within the row.
  int rowStart = rowStarts[rowIdx];
  int rowEnd = rowEnds[rowIdx];

  // Local pointers to this block
  outIndices += static_cast<int64_t>(rowIdx) * topK;
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, useRadixSort>(
      nullptr, logits, rowStart, rowEnd, outIndices, nullptr, stride1, topK);
}

template <int kNumThreadsPerBlock, bool useRadixSort,
          bool multipleBlocksPerRow = false, bool mergeBlocks = false>
static __global__ __launch_bounds__(kNumThreadsPerBlock) VLLM_TOPK_OCCUPANCY
    void topKPerRowDecode(const float* logits, const int* seqLens,
                          int* outIndices, int stride0, int stride1,
                          const int topK, int next_n, int seqLensIs2D = 0,
                          float* outLogits = nullptr,
                          const int numBlocksToMerge = 0,
                          const int* indices = nullptr,
                          int* rowOutIndices = nullptr) {
  // The number of bins in the histogram.
  static constexpr int kNumBins = 2048;

  // The row computed by this block.
  int rowIdx = blockIdx.x;

  // The range of logits within the row.
  int rowStart = 0;
  int batch_idx = rowIdx / next_n;
  int next_n_idx = rowIdx % next_n;
  // seqLensIs2D=0: 1D seqLens — all rows in a batch share the same seq_len;
  //               kernel computes per-row effective length via offset.
  // seqLensIs2D=1: 2D seqLens — each logit row has its own pre-computed
  //               effective length (flat index rowIdx = b*next_n + j maps
  //               directly to seqLens[b, j] in C-contiguous layout).
  int seq_len = seqLensIs2D ? seqLens[rowIdx] : seqLens[batch_idx];
  int rowEnd =
      seqLensIs2D ? max(0, seq_len) : max(0, seq_len - next_n + next_n_idx + 1);

  // Local pointers to this block
  if constexpr (!multipleBlocksPerRow && !mergeBlocks) {
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  } else if constexpr (multipleBlocksPerRow) {
    outLogits +=
        static_cast<int64_t>(rowIdx) * gridDim.y * topK + blockIdx.y * topK;
    if (rowEnd <= topK) {
      // Split blocks would pad to k with -FLT_MAX, which serializes the merge.
      // Block 0 writes the row's indices to the output instead.
      if (blockIdx.y > 0) return;
      outIndices = rowOutIndices + static_cast<int64_t>(rowIdx) * topK;
    } else {
      const auto blockSize = rowEnd / gridDim.y;  // 16384 / 2 = 8192
      rowStart = blockSize * blockIdx.y;          // 8192 * 1 = 8192
      rowEnd = gridDim.y == blockIdx.y + 1 ? rowEnd : rowStart + blockSize;
      outIndices +=
          static_cast<int64_t>(rowIdx) * gridDim.y * topK + blockIdx.y * topK;
    }
  } else if constexpr (mergeBlocks) {
    if (rowEnd <= topK) return;
    rowEnd = numBlocksToMerge * topK;
    indices += static_cast<int64_t>(rowIdx) * numBlocksToMerge * topK;
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  }
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, useRadixSort,
                multipleBlocksPerRow, mergeBlocks>(
      indices, logits, rowStart, rowEnd, outIndices, outLogits, stride1, topK);
}

#ifdef USE_ROCM
// Measured native-kernel policy for gfx950, FP32, and k=1024. This
// active-column split crossover is independent of the Python AITER/native
// backend crossover; the two policies can be retuned separately. At exactly
// 64K, an eager call may select AITER while a captured native replay uses two
// splits.
constexpr int kGfx950C4AShortRowNumBlocks = 3;
constexpr int kGfx950C4ALongRowNumBlocks = 2;
constexpr int kGfx950C4ATwoSplitMinRowLength = 64 * 1024;

template <int kNumThreadsPerBlock, bool mergeBlocks = false>
static __global__
__launch_bounds__(kNumThreadsPerBlock) void topKPerRowDecodeDeviceLengthAware(
    const float* logits, const int* seqLens, int* outIndices, int stride0,
    int stride1, const int topK, int next_n, int seqLensIs2D = 0,
    float* outLogits = nullptr, const int* indices = nullptr) {
  static constexpr int kNumBins = 2048;
  int rowIdx = blockIdx.x;
  int batch_idx = rowIdx / next_n;
  int next_n_idx = rowIdx % next_n;
  int seq_len = seqLensIs2D ? seqLens[rowIdx] : seqLens[batch_idx];
  int rowEnd =
      seqLensIs2D ? max(0, seq_len) : max(0, seq_len - next_n + next_n_idx + 1);
  const int activeBlocks = rowEnd >= kGfx950C4ATwoSplitMinRowLength
                               ? kGfx950C4ALongRowNumBlocks
                               : kGfx950C4AShortRowNumBlocks;
  int rowStart = 0;

  if constexpr (!mergeBlocks) {
    if (blockIdx.y >= activeBlocks) return;
    const auto blockSize = rowEnd / activeBlocks;
    rowStart = blockSize * blockIdx.y;
    rowEnd = activeBlocks == blockIdx.y + 1 ? rowEnd : rowStart + blockSize;
    outIndices +=
        static_cast<int64_t>(rowIdx) * kGfx950C4AShortRowNumBlocks * topK +
        blockIdx.y * topK;
    outLogits +=
        static_cast<int64_t>(rowIdx) * kGfx950C4AShortRowNumBlocks * topK +
        blockIdx.y * topK;
  } else {
    rowEnd = activeBlocks * topK;
    indices +=
        static_cast<int64_t>(rowIdx) * kGfx950C4AShortRowNumBlocks * topK;
    outIndices += static_cast<int64_t>(rowIdx) * topK;
  }
  logits += static_cast<int64_t>(rowIdx) * stride0;

  topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, !mergeBlocks, mergeBlocks,
                true>(indices, logits, rowStart, rowEnd, outIndices, outLogits,
                      stride1, topK);
}

// The grid and workspace stay fixed while graph replays change device lengths.
__device__ int gfx950TopK512ActiveBlocks(int rowLength, int numRows,
                                         int maxBlocks) {
  int activeBlocks = 1;
  if (numRows <= 32 && rowLength > 16 * 1024) {
    activeBlocks = rowLength <= 128 * 1024   ? 8
                   : rowLength <= 256 * 1024 ? 10
                                             : 16;
  } else if (numRows <= 128 && rowLength > 64 * 1024) {
    activeBlocks = rowLength <= 512 * 1024 ? 4 : 10;
  } else if (numRows > 128 && numRows <= 256 && rowLength > 256 * 1024) {
    activeBlocks = numRows <= 160 ? 3 : 2;
  }
  // Every block in a merged row must contain at least k real indices.
  return min(min(activeBlocks, maxBlocks), max(1, rowLength / 512));
}

template <int kNumThreadsPerBlock, bool mergeBlocks = false>
static __global__
__launch_bounds__(kNumThreadsPerBlock) void topKPerRowDecode512DeviceLengthAware(
    const float* logits, const int* seqLens, int* outIndices,
    int* outIndicesAux, float* outLogitsAux, int stride0, int next_n,
    int seqLensIs2D, int maxBlocks) {
  #if defined(__gfx950__)
  constexpr int topK = 512;
  constexpr int kNumBins = 2048;
  const int rowIdx = blockIdx.x;
  const int rowEnd =
      seqLensIs2D
          ? max(0, seqLens[rowIdx])
          : max(0, seqLens[rowIdx / next_n] - next_n + rowIdx % next_n + 1);
  const int activeBlocks =
      gfx950TopK512ActiveBlocks(rowEnd, gridDim.x, maxBlocks);
  outIndices += static_cast<int64_t>(rowIdx) * topK;
  if constexpr (mergeBlocks) {
    if (activeBlocks == 1) return;
    const int64_t offset = static_cast<int64_t>(rowIdx) * maxBlocks * topK;
    topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, false, true, false,
                  true>(outIndicesAux + offset, outLogitsAux + offset, 0,
                        activeBlocks * topK, outIndices, nullptr, 1, topK);
  } else {
    if (blockIdx.y >= activeBlocks) return;
    logits += static_cast<int64_t>(rowIdx) * stride0;
    if (activeBlocks == 1) {
      topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, false, false, false,
                    true>(nullptr, logits, 0, rowEnd, outIndices, nullptr, 1,
                          topK);
      return;
    }
    const int blockSize = rowEnd / activeBlocks;
    const int rowStart = blockSize * blockIdx.y;
    const int blockRowEnd =
        blockIdx.y + 1 == activeBlocks ? rowEnd : rowStart + blockSize;
    const int64_t offset =
        (static_cast<int64_t>(rowIdx) * maxBlocks + blockIdx.y) * topK;
    topKPerRowJob<kNumThreadsPerBlock, kNumBins, true, true, false, false,
                  true>(nullptr, logits, rowStart, blockRowEnd,
                        outIndicesAux + offset, outLogitsAux + offset, 1, topK);
  }
  #endif
}
#endif  // USE_ROCM

}  // namespace vllm

void top_k_per_row_decode(const torch::stable::Tensor& logits, int64_t next_n,
                          const torch::stable::Tensor& seqLens,
                          torch::stable::Tensor& indices, int64_t numRows,
                          int64_t stride0, int64_t stride1, int64_t topK) {
  STD_TORCH_CHECK(topK > 0 && topK <= 8192,
                  "top_k_per_row_decode: topK must be in [1, 8192], got ",
                  topK);
  constexpr int kSortingAlgorithmThreshold = 12288;
  constexpr int kSplitWorkThreshold = 200 * 1000;
  constexpr int kNumThreadsPerBlock = 512;
  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  const auto numColumns = logits.size(1);

  // True if seqLens holds one effective length per logit row, false if it
  // holds one per request and the kernel derives the per-row offsets. A
  // (B, 1) tensor is per-request despite its rank, so count the elements.
  int seqLensIs2D = seqLens.numel() == numRows ? 1 : 0;

#ifdef USE_ROCM
  const bool useGfx950DeviceLengthAwareTopK512 =
      topK == 512 && stride1 == 1 && numRows > 0 && numRows <= 384 &&
      numColumns <= 1024 * 1024 &&
      std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
  if (useGfx950DeviceLengthAwareTopK512) {
    int multipleBlocksPerRowConfig = 1;
    if (numRows <= 32 && numColumns > 16 * 1024) {
      multipleBlocksPerRowConfig = 16;
    } else if (numRows <= 128 && numColumns > 64 * 1024) {
      multipleBlocksPerRowConfig = 10;
    } else if (numRows <= 160 && numColumns > 256 * 1024) {
      multipleBlocksPerRowConfig = 3;
    } else if (numRows <= 256 && numColumns > 256 * 1024) {
      multipleBlocksPerRowConfig = 2;
    }

    constexpr int kNumThreadsPerSplitBlock = 1024;
    if (multipleBlocksPerRowConfig == 1) {
      vllm::topKPerRowDecode512DeviceLengthAware<kNumThreadsPerSplitBlock>
          <<<numRows, kNumThreadsPerSplitBlock, topK * sizeof(int32_t),
             stream>>>(logits.const_data_ptr<float>(),
                       seqLens.const_data_ptr<int>(),
                       indices.mutable_data_ptr<int>(), nullptr, nullptr,
                       static_cast<int>(stride0), static_cast<int>(next_n),
                       seqLensIs2D, multipleBlocksPerRowConfig);
      return;
    }
    const auto outIndicesAux = torch::stable::empty(
        {numRows, multipleBlocksPerRowConfig, topK},
        torch::headeronly::ScalarType::Int, std::nullopt, logits.device());
    const auto outLogitsAux = torch::stable::empty(
        {numRows, multipleBlocksPerRowConfig, topK},
        torch::headeronly::ScalarType::Float, std::nullopt, logits.device());
    vllm::topKPerRowDecode512DeviceLengthAware<kNumThreadsPerSplitBlock>
        <<<dim3(numRows, multipleBlocksPerRowConfig), kNumThreadsPerSplitBlock,
           topK * sizeof(int32_t), stream>>>(
            logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(),
            outIndicesAux.mutable_data_ptr<int>(),
            outLogitsAux.mutable_data_ptr<float>(), static_cast<int>(stride0),
            static_cast<int>(next_n), seqLensIs2D, multipleBlocksPerRowConfig);
    constexpr int kNumThreadsPerBlockMerge = 1024;
    vllm::topKPerRowDecode512DeviceLengthAware<kNumThreadsPerBlockMerge, true>
        <<<numRows, kNumThreadsPerBlockMerge, topK * sizeof(int32_t), stream>>>(
            nullptr, seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(),
            outIndicesAux.mutable_data_ptr<int>(),
            outLogitsAux.mutable_data_ptr<float>(), 0, static_cast<int>(next_n),
            seqLensIs2D, multipleBlocksPerRowConfig);
    return;
  }
#endif

  if (numColumns < kSortingAlgorithmThreshold) {
    // Use insertion sort
    vllm::topKPerRowDecode<kNumThreadsPerBlock, false>
        <<<numRows, kNumThreadsPerBlock, topK * sizeof(int32_t), stream>>>(
            logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
            static_cast<int>(stride1), static_cast<int>(topK),
            static_cast<int>(next_n), seqLensIs2D);
  } else if (numColumns < kSplitWorkThreshold) {
    // From this threshold, use radix sort instead
    vllm::topKPerRowDecode<kNumThreadsPerBlock, true>
        <<<numRows, kNumThreadsPerBlock, topK * sizeof(int32_t), stream>>>(
            logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
            static_cast<int>(stride1), static_cast<int>(topK),
            static_cast<int>(next_n), seqLensIs2D);
  } else {
    // Long sequences are run in two steps
#ifdef USE_ROCM
    const bool useGfx950DeviceLengthAwareTopK1024 =
        topK == 1024 && numRows > 64 && numRows <= 256 &&
        std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
    if (useGfx950DeviceLengthAwareTopK1024) {
      // Keep three blocks for short FULL-graph replays, but let each row use
      // two blocks once its live device length reaches the long-context
      // crossover. The grid and workspace shapes remain capture-stable.
      constexpr int multipleBlocksPerRowConfig =
          vllm::kGfx950C4AShortRowNumBlocks;
      const auto outIndicesAux = torch::stable::empty(
          {numRows, multipleBlocksPerRowConfig, topK},
          torch::headeronly::ScalarType::Int, std::nullopt, logits.device());
      const auto outLogitsAux = torch::stable::empty(
          {numRows, multipleBlocksPerRowConfig, topK},
          torch::headeronly::ScalarType::Float, std::nullopt, logits.device());

      constexpr int kNumThreadsPerSplitBlock = 1024;
      vllm::topKPerRowDecodeDeviceLengthAware<kNumThreadsPerSplitBlock>
          <<<dim3(numRows, multipleBlocksPerRowConfig),
             kNumThreadsPerSplitBlock, topK * sizeof(int32_t), stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>());
      constexpr int kNumThreadsPerBlockMerge = 1024;
      vllm::topKPerRowDecodeDeviceLengthAware<kNumThreadsPerBlockMerge, true>
          <<<numRows, kNumThreadsPerBlockMerge, topK * sizeof(int32_t),
             stream>>>(
              outLogitsAux.const_data_ptr<float>(),
              seqLens.const_data_ptr<int>(), indices.mutable_data_ptr<int>(),
              multipleBlocksPerRowConfig * topK, 1, static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D, nullptr,
              outIndicesAux.const_data_ptr<int>());
      return;
    }
#endif

#ifdef USE_ROCM
    const bool useGfx950TopK1024 =
        topK == 1024 && numRows <= 64 &&
        std::strncmp(get_device_prop()->gcnArchName, "gfx950", 6) == 0;
#else
    constexpr bool useGfx950TopK1024 = false;
#endif
    int multipleBlocksPerRowConfig = 10;
    if (useGfx950TopK1024) {
      if (numRows <= 32) {
        multipleBlocksPerRowConfig = 8;
      } else {
        multipleBlocksPerRowConfig = 4;
      }
    }

    const auto outIndicesAux = torch::stable::empty(
        {numRows, multipleBlocksPerRowConfig, topK},
        torch::headeronly::ScalarType::Int, std::nullopt, logits.device());
    const auto outLogitsAux = torch::stable::empty(
        {numRows, multipleBlocksPerRowConfig, topK},
        torch::headeronly::ScalarType::Float, std::nullopt, logits.device());

    if (useGfx950TopK1024) {
      constexpr int kNumThreadsPerSplitBlock = 1024;
      vllm::topKPerRowDecode<kNumThreadsPerSplitBlock, true, true>
          <<<dim3(numRows, multipleBlocksPerRowConfig),
             kNumThreadsPerSplitBlock, topK * sizeof(int32_t), stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>(), 0, nullptr,
              indices.mutable_data_ptr<int>());
    } else {
      vllm::topKPerRowDecode<kNumThreadsPerBlock, true, true>
          <<<dim3(numRows, multipleBlocksPerRowConfig), kNumThreadsPerBlock,
             topK * sizeof(int32_t), stream>>>(
              logits.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
              outIndicesAux.mutable_data_ptr<int>(), static_cast<int>(stride0),
              static_cast<int>(stride1), static_cast<int>(topK),
              static_cast<int>(next_n), seqLensIs2D,
              outLogitsAux.mutable_data_ptr<float>(), 0, nullptr,
              indices.mutable_data_ptr<int>());
    }

    constexpr int kNumThreadsPerBlockMerge = 1024;
    vllm::topKPerRowDecode<kNumThreadsPerBlockMerge, true, false, true>
        <<<numRows, kNumThreadsPerBlockMerge, topK * sizeof(int32_t), stream>>>(
            outLogitsAux.const_data_ptr<float>(), seqLens.const_data_ptr<int>(),
            indices.mutable_data_ptr<int>(), multipleBlocksPerRowConfig * topK,
            1, static_cast<int>(topK), static_cast<int>(next_n), seqLensIs2D,
            nullptr, multipleBlocksPerRowConfig,
            outIndicesAux.const_data_ptr<int>());
  }
}

void top_k_per_row_prefill(const torch::stable::Tensor& logits,
                           const torch::stable::Tensor& rowStarts,
                           const torch::stable::Tensor& rowEnds,
                           torch::stable::Tensor& indices, int64_t numRows,
                           int64_t stride0, int64_t stride1, int64_t topK) {
  constexpr int kSortingAlgorithmThreshold = 12288;
  constexpr int kNumThreadsPerBlock = 512;
  const torch::stable::accelerator::DeviceGuard device_guard(
      logits.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  int numInsertionBlocks =
      std::min(static_cast<int>(numRows), kSortingAlgorithmThreshold);
  vllm::topKPerRowPrefill<kNumThreadsPerBlock, false>
      <<<numInsertionBlocks, kNumThreadsPerBlock, topK * sizeof(int32_t),
         stream>>>(logits.const_data_ptr<float>(),
                   rowStarts.const_data_ptr<int>(),
                   rowEnds.const_data_ptr<int>(),
                   indices.mutable_data_ptr<int>(), static_cast<int>(stride0),
                   static_cast<int>(stride1), static_cast<int>(topK), 0);

  if (numRows > kSortingAlgorithmThreshold) {
    int numRadixBlocks = numRows - kSortingAlgorithmThreshold;
    vllm::topKPerRowPrefill<kNumThreadsPerBlock, true>
        <<<numRadixBlocks, kNumThreadsPerBlock, topK * sizeof(int32_t),
           stream>>>(
            logits.const_data_ptr<float>(), rowStarts.const_data_ptr<int>(),
            rowEnds.const_data_ptr<int>(), indices.mutable_data_ptr<int>(),
            static_cast<int>(stride0), static_cast<int>(stride1),
            static_cast<int>(topK), kSortingAlgorithmThreshold);
  }
}
