"""The private PyTorch names that mom6_torch uses, in one module: a PyTorch upgrade changes only this file."""
import torch
import torch.autograd.forward_ad as _forward_ad
from torch._functorch.pyfunctorch import temporarily_pop_interpreter_stack  # noqa: F401 (re-exported)

_functorch = torch._C._functorch


def forward_ad_active():
    """Whether a torch.autograd.forward_ad dual level is open."""
    return _forward_ad._current_level >= 0


def functorch_interpreter():
    """The innermost torch.func transform interpreter, or None outside every transform."""
    return _functorch.peek_interpreter_stack()


def functorch_active():
    return _functorch.peek_interpreter_stack() is not None


def alive(x):
    """x without the dead torch.func wrappers of transform levels that already exited."""
    while _functorch.is_dead_tensor_wrapper(x):
        x = _functorch.unwrap_if_dead(x)
    return x


def unwrap_for_grad(x, level):
    return _functorch._unwrap_for_grad(x, level)


def wrap_for_grad(x, level):
    return _functorch._wrap_for_grad(x, level)


def disable_functorch():
    """A context in which torch.func transforms do not apply."""
    return torch._C._DisableFuncTorch()
