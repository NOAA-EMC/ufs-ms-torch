"""Original mass integrals and extended-fixed-point reproducible sums.

MOM_spatial_means.F90 and MOM_coms.F90 at db16644c. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .regions import apply,primal_region


_BASE = 2**46
_PRECISIONS = (2.0**92, 2.0**46, 1.0, 2.0**-46, 2.0**-92, 2.0**-138)


def _carry(bins):
    bins = list(bins)
    for k in range(5,0,-1):
        carry = torch.div(bins[k],_BASE,rounding_mode="trunc")
        bins[k] = bins[k]-carry*_BASE
        bins[k-1] = bins[k-1]+carry
    return bins


def _efp_sum(value):
    """Six original signed bins, bounded integer batches and regularization."""
    flat = value.flatten(-2)
    total = [torch.zeros(flat.shape[:-1],dtype=torch.int64,device=flat.device) for _ in range(6)]
    # Bound every bin sum below INT64_MAX, as the original row carries do.
    for start in range(0,flat.shape[-1],65536):
        remainder = flat[...,start:start+65536]
        local = []
        for precision in _PRECISIONS:
            digit = (remainder*(1.0/precision)).to(torch.int64)
            remainder = remainder-digit.to(value.dtype)*precision
            local.append(digit.sum(-1))
        total = _carry([a+b for a,b in zip(total,local)])
    positive = torch.ones_like(total[0],dtype=torch.bool)
    found = torch.zeros_like(positive)
    for digit in total:
        positive = torch.where(~found & (digit != 0),digit > 0,positive)
        found = found | (digit != 0)
    for k in range(5,0,-1):
        correction = torch.where(positive & (total[k]<0),torch.ones_like(total[k]),
                     torch.where(~positive & (total[k]>0),-torch.ones_like(total[k]),torch.zeros_like(total[k])))
        total[k] = total[k]+correction*_BASE
        total[k-1] = total[k-1]-correction
    result = torch.zeros_like(value[...,0,0])
    for precision,digit in zip(_PRECISIONS,total):
        result = result+precision*digit.to(value.dtype)
    return result


class _ReproducingSum(torch.autograd.Function):
    """Linear reduction primitive; integer bookkeeping is not physical quantization.

    Its exact derivative is the sum/replication pair, as for torch.sum. Both
    rules use tensors and include no host reads or detached forward correction.
    """
    generate_vmap_rule = True

    @staticmethod
    def forward(value):
        return _efp_sum(value)

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.shape = inputs[0].shape

    @staticmethod
    def backward(ctx,gradient):
        return gradient[...,None,None].expand(ctx.shape)

    @staticmethod
    def jvp(ctx,tangent):
        return _efp_sum(tangent)


@primal_region
def _layer_column(h,tracer,area,density):
    """Column sums of tracer*(density*h*area) over layers in source order (one region, not 4 ops per layer)."""
    column = torch.zeros_like(area)
    for k in range(h.shape[-3]):
        weight = (density*h[...,k,:,:])*area
        column = column+tracer[...,k,:,:]*weight
    return column


def _pe_sum(value):
    """The on_PE_only j-then-i sequential sum; CPU cumsum accumulates in that order."""
    return torch.cumsum(value.flatten(-2),-1)[...,-1]


def _product_parts(factors):
    """Compensate local product rounding before a cancelling stock contraction."""
    high = factors[0]
    low = torch.zeros_like(high)
    for factor in factors[1:]:
        product = high*factor
        split_a = (2.0**27+1.0)*high
        a_high = split_a-(split_a-high)
        a_low = high-a_high
        split_b = (2.0**27+1.0)*factor
        b_high = split_b-(split_b-factor)
        b_low = factor-b_high
        error = ((a_high*b_high-product)+a_high*b_low+a_low*b_high)+a_low*b_low
        remainder = low*factor+error
        high = product+remainder
        low = remainder-(high-product)
    return high,low


class _StockMoment(torch.autograd.Function):
    """Source-rounded primal and compensated derivative of the same mass integral.

    The source's layer and PE accumulation order remains in forward. Variational
    contractions retain product residuals before summation, rather than trying
    to recover them after large positive and negative terms have cancelled.
    """
    generate_vmap_rule = True

    @staticmethod
    def forward(h,tracer,area,density,scale,on_pe_only):
        column = _layer_column(h,tracer,area,density)
        total = _pe_sum(column) if on_pe_only else _efp_sum(column)
        return scale*total

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs[:5])
        ctx.save_for_forward(*inputs[:5])

    @staticmethod
    def jvp(ctx,dh,dt,da,dd,ds,_):
        h,t,a,d,s = ctx.saved_tensors
        terms = ((dh,t,a,d,s),(h,dt,a,d,s),(h,t,da,d,s),
                 (h,t,a,dd,s),(h,t,a,d,ds))
        parts = []
        for factors in terms:
            high,low = _product_parts(factors)
            parts.extend((high,low))
        return apply(_ReproducingSum,torch.stack(parts,dim=-3).flatten(-4).unsqueeze(-2))

    @staticmethod
    def backward(ctx,gradient):
        h,t,a,d,s = ctx.saved_tensors
        expanded = gradient[...,None,None,None]
        factors = (h,t,a,d,s)
        result = []
        for i,value in enumerate(factors):
            high,low = _product_parts((torch.ones_like(h)*expanded,
                *(factor for j,factor in enumerate(factors) if i!=j)))
            result.append((high+low).sum_to_size(value.shape))
        return (*result,None)


torch.compiler.allow_in_graph(_StockMoment)


def ocean_stocks(state,grid,heat_capacity,*,on_pe_only=False):
    """Return source-ordered column sums and original globally integrated stocks.

    on_pe_only selects global_mass_integral(on_PE_only=.true.), as Ocean_stock_pe
    passes on its single-PE layout, in place of the reproducing sum.
    """
    h,t,s = (state[n][...,4:-4,4:-4] for n in ("h","Temp","Salt"))
    area = grid["areaT"][...,4:-4,4:-4]*grid["mask2dT"][...,4:-4,4:-4]
    density = torch.as_tensor(grid["H_to_RZ"],dtype=h.dtype,device=h.device)
    capacity = torch.as_tensor(heat_capacity,dtype=h.dtype,device=h.device)
    unit = torch.ones((),dtype=h.dtype,device=h.device)
    return {"water_mass_kg":apply(_StockMoment,h,torch.ones_like(h),area,density,unit,on_pe_only),
            "heat_content_J":apply(_StockMoment,h,t,area,density,capacity,on_pe_only),
            "salt_mass_kg":apply(_StockMoment,h,s,area,density,unit*1.0e-3,on_pe_only)}
