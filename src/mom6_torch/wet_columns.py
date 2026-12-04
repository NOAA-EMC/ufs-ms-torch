"""Wet-column gathers for column-local stages (JHL, ePBL, ALE and the other column stages).

An inference call on a WET_COLUMNS device runs a column stage on gathers of the wet (or active-face) columns.
Native loops skip dry columns and each stage is column-local, so the gathered columns compute the same values; the
caller writes them into the field that the full-plane path would have kept at dry columns. Masks are static: each
gather index is read to the host once per mask view and region and then reused, so CUDA graph stages (which warm
up before they capture) replay without host reads. AD, tracing and compiling keep the full-plane path.
"""

from collections import OrderedDict

import torch

from .energetic_pbl import _inference_policy

WET_COLUMNS = {"cpu": True, "cuda": True}
_CACHE_SIZE = 64
_INDEX = OrderedDict()


def enabled(*tensors):
    return bool(_inference_policy(WET_COLUMNS, *tensors))


def chunks(mask, rows, columns, width):
    """Flat full-plane indices of mask's positive cells inside rows x columns ((start, stop) pairs of the last two
    axes of a 2-D mask), in equal chunks of at most about width columns (multiples of 8). Each chunk is
    (index, real): the last chunk repeats its last index up to the common size; write back only index[:real].
    An empty list when no cell is positive.

    The cache holds the mask's base tensor, so a live key never names another tensor."""
    base = mask if mask._base is None else mask._base
    key = (id(base), mask.storage_offset(), tuple(mask.shape), mask.stride(), rows, columns, width)
    hit = _INDEX.get(key)
    if hit is not None:
        _INDEX.move_to_end(key)
        return hit[1]
    inside = torch.zeros_like(mask, dtype=torch.bool)
    rows, columns = slice(*rows), slice(*columns)
    inside[rows, columns] = mask[rows, columns] > 0.0
    index = torch.nonzero(inside.reshape(-1)).reshape(-1)
    n = index.numel()
    parts = []
    if n:
        count = -(-n // max(width, 8))
        size = 8*(-(-(-(-n // count)) // 8))
        for start in range(0, n, size):
            part = index[start:start+size]
            real = part.numel()
            parts.append((torch.cat((part, part[-1:].expand(size-real))) if real < size else part, real))
    _INDEX[key] = (base, parts)
    while len(_INDEX) > _CACHE_SIZE:
        _INDEX.popitem(last=False)
    return parts


def gather(x, index):
    """(..., level, y, x) or (y, x) values at flat plane indices, as (..., columns, level) or (columns,)."""
    if x.ndim == 2:
        return x.reshape(-1).index_select(0, index)
    return x.reshape(*x.shape[:-2], -1).index_select(-1, index).movedim(-2, -1)


def scatter(old, parts):
    """old (..., level, y, x) or (y, x) with gathered columns replaced; parts holds (index, real, value) with value
    (..., columns, level) or (columns,)."""
    flat = old.reshape(*old.shape[:-2], -1)
    for index, real, value in parts:
        flat = flat.index_copy(-1, index[:real], value[:real] if value.ndim == 1 else value[:real].movedim(-1, -2))
    return flat.reshape(old.shape)
