"""CUDA projection of ragged pair blocks onto probability simplices."""
from subprocess import SubprocessError

import numpy as np
import torch
import triton
import triton.language as tl
from triton.errors import TritonError


@triton.jit
def _project(values, output, blocks, in_row, in_col, out_row, out_col, BLOCK: tl.constexpr):
    info = blocks + 4 * tl.program_id(0)
    row = tl.load(info)
    col = tl.load(info + 1)
    height = tl.load(info + 2)
    width = tl.load(info + 3)
    p = tl.arange(0, BLOCK)
    i = row + p // width
    j = col + p % width
    valid = p < width * height
    v = tl.load(values + i * in_row + j * in_col, valid, -float("inf"))
    # After shifting by the largest value, the simplex threshold is in [-1, 0].
    centered = v - tl.max(v, 0)
    level = -1.
    active = centered > level
    count = tl.sum(active.to(tl.int32), 0)
    previous = BLOCK + 1
    while (count < previous) & (count > 0):
        previous = count
        level = tl.maximum(level, (tl.sum(tl.where(active, centered, 0.), 0) - 1.) / count)
        active = centered > level
        count = tl.sum(active.to(tl.int32), 0)
    tl.store(output + i * out_row + j * out_col, tl.maximum(centered - level, 0.), valid)


class PairSimplices:
    """Each ordered off-diagonal vertex pair owns one disjoint output block."""

    def __init__(self, sizes, device):
        first = np.r_[1, 1 + sizes.cumsum()[:-1]]
        src, dst = np.where(~np.eye(len(sizes), dtype=bool))
        powers = np.ceil(np.log2(sizes[src] * sizes[dst])).astype(int)
        self.buckets = []
        for power in np.unique(powers):
            i, j = src[powers == power], dst[powers == power]
            table = np.stack((first[i], first[j], sizes[i], sizes[j]), axis=-1).astype(np.int32)
            self.buckets.append((1 << int(power), torch.as_tensor(table, device=device)))

    def apply(self, values, output):
        # Compilation is optional. A CUDA runtime without a working Triton
        # compiler can still propose and verify the same duals using PyTorch.
        try:
            with torch.cuda.device(values.device):
                for width, table in self.buckets:
                    _project[(len(table),)](values, output, table, *values.stride(), *output.stride(),
                                            BLOCK=width, num_warps=8 if width >= 1024 else 4)
        except (ImportError, OSError, SubprocessError, TritonError, RuntimeError):
            return False
        return True
