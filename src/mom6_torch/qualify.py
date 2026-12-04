"""Schedule-validity masks applied to stage outputs, as one compiled pass.

An invalid schedule turns every floating output into NaN; other outputs pass unchanged. Run eagerly, each output
would cost a fill and a full-field where launch outside the compiled regions."""

import torch

from .regions import primal_region


@primal_region
def qualify(valid, values):
    """{name: where(valid, value, NaN)} for floating values, broadcasting valid over the trailing axes."""
    return {n: torch.where(valid[(...,)+(None,)*(x.ndim-valid.ndim)], x, x.new_full((), float("nan")))
            if isinstance(x, torch.Tensor) and x.dtype.is_floating_point else x for n, x in values.items()}
