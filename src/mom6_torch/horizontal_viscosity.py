"""Selected free-slip Laplacian/Smagorinsky biharmonic MOM6 viscosity.

Static host selections (OPTIONS) choose resolution scaling, the Laplacian
Smagorinsky viscosity, the KH_SIN_LAT background and the land-masked
velocity-point thicknesses; every other SETTINGS value is fixed.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_hor_visc.F90:hor_visc_init and horizontal_viscosity. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .regions import primal_region


GRID_FIELDS = ("dxT", "dyT", "dxBu", "dyBu", "dxCu", "dyCu", "dxCv", "dyCv",
               "IdxT", "IdyT", "IdxBu", "IdyBu", "IdxCu", "IdyCu", "IdxCv", "IdyCv",
               "IareaCu", "IareaCv", "dy_Cu", "dx_Cv", "mask2dBu", "CoriolisBu")
CONTROL_FIELDS = ("KH", "KH_VEL_SCALE", "KH_BG_MIN", "AH", "AH_VEL_SCALE",
                  "SMAG_BI_CONST", "BOUND_CORIOLIS_VEL", "HORVISC_BOUND_COEF", "DT", "H_subroundoff")
STATIC_FIELDS = ("dx2h", "dy2h", "dx2q", "dy2q", "dx_dyT", "dy_dxT", "dx_dyBu", "dy_dxBu",
                 "Idx2dyCu", "Idxdy2u", "Idx2dyCv", "Idxdy2v", "reduction_xx", "reduction_xy",
                 "Kh_bg_xx", "Kh_bg_xy", "Ah_bg_xx", "Ah_bg_xy", "Kh_Max_xx", "Kh_Max_xy",
                 "Ah_Max_xx", "Ah_Max_xy", "Biharm_const_xx", "Biharm_const_xy",
                 "Biharm_const2_xx", "Biharm_const2_xy")
SETTINGS = {"LAPLACIAN": True, "BIHARMONIC": True, "SMAGORINSKY_AH": True,
            "BOUND_CORIOLIS_BIHARM": True, "BOUND_KH": True, "BOUND_AH": True,
            "RESOLN_SCALED_KH": True, "NOSLIP": False, "USE_CONT_THICKNESS": False,
            "USE_LAND_MASK_FOR_HVISC": False, "SMAGORINSKY_KH": False,
            "LEITH_KH": False, "LEITH_AH": False, "USE_LEITHY": False,
            "ANISOTROPIC_VISCOSITY": False, "EY24_EBT_BS": False, "USE_GME": False,
            "USE_ZB2020": False, "RES_SCALE_MEKE_VISC": False, "BACKSCATTER_UNDERBOUND": False,
            "USE_KH_BG_2D": False, "ADD_LES_VISCOSITY": False,
            "MEKE_VISCOSITY_COEFF_KU": 0., "MEKE_VISCOSITY_COEFF_AU": 0.,
            "MEKE_FRCOEFF": -1., "MEKE_BHFRCOEFF": -1., "MEKE_GMECOEFF": -1.,
            "KH_SIN_LAT": 0., "KH_PWR_OF_SINE": 4., "AH_TIME_SCALE": 0., "RE_AH": 0.}
# Implemented alternatives of static host selections (MOM_hor_visc.F90 branches).
OPTIONS = {"RESOLN_SCALED_KH": (True, False), "SMAGORINSKY_KH": (False, True),
           "USE_LAND_MASK_FOR_HVISC": (False, True), "USE_KH_BG_2D": (False, True)}
# Scalar FP64 controls read only by selected alternatives.
SELECTED_CONTROLS = {"SMAGORINSKY_KH": ("SMAG_LAP_CONST",)}
SMAGORINSKY_FIELDS = ("Laplac2_const_xx", "Laplac2_const_xy")
DEG2RAD = 0.7853981633974483/45.  # MOM_hor_visc.F90: deg2rad = atan(1.0) / 45.


def selected_settings(controls):
    """Static selections: SETTINGS updated by the host's controls["settings"].

    Values are Python metadata decided before numerics. Reject any value
    without an implemented branch.
    """
    chosen = controls.get("settings", {})
    if set(chosen)-set(SETTINGS):
        raise NotImplementedError("Unknown horizontal viscosity setting")
    settings = {**SETTINGS, **chosen}
    for name, value in settings.items():
        if name in OPTIONS:
            if type(value) is not bool or value not in OPTIONS[name]:
                raise NotImplementedError("Unselected horizontal viscosity option: "+name)
        elif name in ("KH_SIN_LAT", "KH_PWR_OF_SINE"):
            if type(value) is not float or not value == value or (name == "KH_SIN_LAT" and value < 0.):
                raise NotImplementedError("Unselected horizontal viscosity option: "+name)
        elif type(value) is not type(SETTINGS[name]) or value != SETTINGS[name]:
            raise NotImplementedError("Unselected horizontal viscosity option: "+name)
    return settings


def _region(value, bounds, row=0, column=0):
    y0, y1, x0, x1 = bounds
    return value[..., y0+row:y1+row, x0+column:x1+column]


def static_bounds(shape, halo=4):
    """Defined native constructor footprints on the nonsymmetric C-grid."""
    ny, nx = shape[-2:]
    h, ey, ex = halo, ny-halo, nx-halo
    center = (h-1, ey+1, h-1, ex+1)
    corner = (h-1, ey, h-1, ex)
    large_center = (h-2, ey+2, h-2, ex+2)
    large_corner = (h-2, ey+1, h-2, ex+1)
    u = (h-1, ey+1, h-2, ex+1)
    v = (h-2, ey+1, h-1, ex+1)
    groups = {large_center: ("dx2h", "dy2h", "dx_dyT", "dy_dxT"),
              large_corner: ("dx2q", "dy2q", "dx_dyBu", "dy_dxBu"),
              u: ("Idx2dyCu", "Idxdy2u"), v: ("Idx2dyCv", "Idxdy2v"),
              center: ("reduction_xx", "Kh_bg_xx", "Ah_bg_xx", "Kh_Max_xx", "Ah_Max_xx",
                       "Biharm_const_xx", "Biharm_const2_xx"),
              corner: ("reduction_xy", "Kh_bg_xy", "Ah_bg_xy", "Kh_Max_xy", "Ah_Max_xy",
                       "Biharm_const_xy", "Biharm_const2_xy")}
    return {name: bounds for bounds, names in groups.items() for name in names}


def vertex_thickness(hu0, hu1, hv0, hv1, neglected):
    """hq at a vertex from its four face thicknesses (MOM_hor_visc.F90:1364-1367).

    In binary32, H_subroundoff**3 (1e-90) underflows and an all-land vertex gives 0/0. The FP32 guard forms
    h2uq, h2vq and both sums in binary32 as the source does, evaluates the product, cube, add and division in
    binary64 and rounds once; binary64 state runs the source expression unchanged."""
    h2u, h2v = 4.*(hu0*hu1), 4.*(hv0*hv1)
    if h2u.dtype != torch.float32:
        return (2.*(h2u*h2v))/(neglected*neglected*neglected+(h2u+h2v)*((hu0+hu1)+(hv0+hv1)))
    w = lambda x: x.to(torch.float64)
    n = w(neglected)
    return ((2.*(w(h2u)*w(h2v)))/(n*n*n+w(h2u+h2v)*w((hu0+hu1)+(hv0+hv1)))).to(h2u.dtype)


def initialize_horizontal_viscosity(grid, controls, *, halo=4):
    """Selected numerical constructor from raw prepared ocean-grid metrics.

    Supply padded FP64 GRID_FIELDS and scalar CONTROL_FIELDS on one device.
    Units are identity L/T and Boussinesq H. DT is the constructor dynamics
    interval, not a mutable call-time viscosity limiter. Preserve this state
    until the original constructor runs again. All metric inverses and face
    widths are independent inputs, as in the source ocean-grid structure.
    Require finite fields, positive metric lengths/DT/H_subroundoff and
    BOUND_CORIOLIS_VEL, nonnegative viscosity/scales and bound coefficient.
    Only static_bounds are defined by the source. Returned exterior slots
    are zero padding, not source allocation history or diagnostic state.
    Static controls["settings"] (selected_settings) add SMAG_LAP_CONST and
    Laplac2_const_xx/xy for SMAGORINSKY_KH, and need geoLatT/geoLatBu for
    KH_SIN_LAT > 0 (Kh_bg = max(KH_SIN_LAT*|sin(lat)|**KH_PWR_OF_SINE, Kh_bg)).
    USE_KH_BG_2D (KH_BG_2D_BUG=False) needs controls["Kh_bg_2d"], the file field on the padded
    plane with exchanged halos: Kh_bg_xx = max(Kh_bg_2d, Kh_bg_xx) and Kh_bg_xy = max(Kh_bg_xy,
    its four-point mean) (MOM_hor_visc.F90:3390, 2883-2891).
    """
    settings = selected_settings(controls)
    sample = grid["dxT"]
    if sample.ndim < 2 or halo != 4 or min(sample.shape[-2:]) <= 2*halo:
        raise ValueError("Selected horizontal viscosity requires halo=4 and a physical grid")
    for name in GRID_FIELDS:
        value = grid[name]
        if value.shape != sample.shape or value.dtype != MODEL_DTYPE or value.device != sample.device:
            raise ValueError("Horizontal viscosity grid differs: "+name)
    latitudes = ("geoLatT", "geoLatBu") if settings["KH_SIN_LAT"] > 0. else ()
    for name in latitudes:
        value = grid[name]
        if value.shape != sample.shape or value.dtype != MODEL_DTYPE or value.device != sample.device:
            raise ValueError("Horizontal viscosity grid differs: "+name)
    if settings["USE_KH_BG_2D"]:
        value = controls["Kh_bg_2d"]
        if value.shape != sample.shape or value.dtype != MODEL_DTYPE or value.device != sample.device:
            raise ValueError("Horizontal viscosity file background differs from the grid")
    names = [*CONTROL_FIELDS, *(n for o, ns in SELECTED_CONTROLS.items() if settings[o] for n in ns)]
    for name in names:
        value = controls[name]
        if value.ndim != 0 or value.dtype != sample.dtype or value.device != sample.device:
            raise ValueError("Horizontal viscosity requires matching scalar controls: "+name)
    bounds = static_bounds(sample.shape, halo)
    for suffix, box in (("xx", bounds["Kh_bg_xx"]), ("xy", bounds["Kh_bg_xy"])):
        bounds["Laplac2_const_"+suffix] = box
    result = {}
    def put(name, value):
        y0, y1, x0, x1 = bounds[name]
        result[name] = pad(value,(x0,sample.shape[-1]-x1,y0,sample.shape[-2]-y1))
    for suffix, point in (("h", "T"), ("q", "Bu")):
        box = bounds["dx2"+suffix]
        dx, dy = _region(grid["dx"+point], box), _region(grid["dy"+point], box)
        put("dx2"+suffix, dx*dx)
        put("dy2"+suffix, dy*dy)
        put("dx_dy"+point, dx*_region(grid["Idy"+point], box))
        put("dy_dx"+point, dy*_region(grid["Idx"+point], box))
    for point, second in (("Cu", "u"), ("Cv", "v")):
        box = bounds["Idx2dy"+point]
        idx, idy = _region(grid["Idx"+point], box), _region(grid["Idy"+point], box)
        put("Idx2dy"+point, (idx*idx)*idy)
        put("Idxdy2"+second, idx*(idy*idy))
    inverse_dt = torch.ones_like(controls["DT"])/controls["DT"]
    cor_constant = torch.ones_like(inverse_dt)/(5.*(controls["BOUND_CORIOLIS_VEL"]*controls["BOUND_CORIOLIS_VEL"]))
    for suffix, offsets in (("xx", ((0,0),(0,-1),(0,0),(-1,0))),
                            ("xy", ((0,0),(1,0),(0,0),(0,1)))):
        box = bounds["reduction_"+suffix]
        reduction = torch.ones_like(_region(sample, box))
        for reduced, full, (row, column) in zip(("dy_Cu","dy_Cu","dx_Cv","dx_Cv"),
                                              ("dyCu","dyCu","dxCv","dxCv"), offsets):
            width, length = _region(grid[reduced],box,row,column), _region(grid[full],box,row,column)
            active = (width > 0.) & (width < length) & (width < length*reduction)
            reduction = torch.where(active, width/length, reduction)
        put("reduction_"+suffix, reduction)
        point = "h" if suffix == "xx" else "q"
        dx2, dy2 = _region(result["dx2"+point],box), _region(result["dy2"+point],box)
        spacing = (2.*dx2*dy2)/(dx2+dy2)
        root = torch.sqrt(spacing)
        if settings["SMAGORINSKY_KH"]:
            put("Laplac2_const_"+suffix, controls["SMAG_LAP_CONST"]*spacing)
        background = torch.maximum(controls["KH"], controls["KH_VEL_SCALE"]*root)
        if settings["USE_KH_BG_2D"]:
            field = controls["Kh_bg_2d"]
            if suffix == "xx":
                background = torch.maximum(_region(field, box), background)
            else:
                background = torch.maximum(background, .25*((_region(field, box)+_region(field, box, 1, 1)) +
                                                            (_region(field, box, 0, 1)+_region(field, box, 1, 0))))
        if settings["KH_SIN_LAT"] > 0.:
            latitude = _region(grid["geoLatT" if suffix == "xx" else "geoLatBu"], box)
            sine = torch.abs(torch.sin(DEG2RAD*latitude))
            # Fortran real**real calls libm pow; a Python exponent would take torch's
            # x*x / x*x*x / sqrt shortcuts for 2, 3, 0.5, ..., which round differently.
            # new_full fills the 0-dim exponent on the device (new_tensor would copy it from the host).
            sine = torch.pow(sine, sine.new_full((), settings["KH_PWR_OF_SINE"]))
            background = torch.maximum(settings["KH_SIN_LAT"]*sine, background)
        put("Kh_bg_"+suffix, background)
        put("Ah_bg_"+suffix, torch.maximum(controls["AH"], controls["AH_VEL_SCALE"]*spacing*root))
        put("Biharm_const_"+suffix, controls["SMAG_BI_CONST"]*(spacing*spacing))
        frequency = _region(grid["CoriolisBu"],box).abs()
        if suffix == "xx":
            frequency = _region(grid["CoriolisBu"],box,-1,-1).abs()
            for row,column in ((-1,0),(0,-1),(0,0)):
                frequency = torch.maximum(frequency,_region(grid["CoriolisBu"],box,row,column).abs())
        put("Biharm_const2_"+suffix, (spacing*spacing*spacing)*(frequency*cor_constant))
        def r(name,row=0,column=0):
            return _region(result[name] if name in result else grid[name],box,row,column)
        if suffix == "xx":
            first = dy2*r("dy_dxT")*(r("IdyCu")+r("IdyCu",0,-1))*torch.maximum(
                r("IdyCu")*r("IareaCu"),r("IdyCu",0,-1)*r("IareaCu",0,-1))
            second = dx2*r("dx_dyT")*(r("IdxCv")+r("IdxCv",-1,0))*torch.maximum(
                r("IdxCv")*r("IareaCv"),r("IdxCv",-1,0)*r("IareaCv",-1,0))
        else:
            first = dx2*r("dx_dyBu")*(r("IdxCu",1,0)+r("IdxCu"))*torch.maximum(
                r("IdxCu")*r("IareaCu"),r("IdxCu",1,0)*r("IareaCu",1,0))
            second = dy2*r("dy_dxBu")*(r("IdyCv",0,1)+r("IdyCv"))*torch.maximum(
                r("IdyCv")*r("IareaCv"),r("IdyCv",0,1)*r("IareaCv",0,1))
        denominator = torch.maximum(first,second)
        positive = denominator > 0.
        put("Kh_Max_"+suffix,torch.where(positive,controls["HORVISC_BOUND_COEF"]*.25*inverse_dt/
            torch.where(positive,denominator,torch.ones_like(denominator)),torch.zeros_like(denominator)))
    sensitivity = {}
    for point, box in (("u",bounds["Idxdy2u"]),("v",bounds["Idxdy2v"])):
        def r(name,row=0,column=0):
            return _region(result[name] if name in result else grid[name],box,row,column)
        if point == "u":
            own = (r("Idxdy2u")*(r("dy2h",0,1)*r("dy_dxT",0,1)*(r("IdyCu",0,1)+r("IdyCu"))+
                                     r("dy2h")*r("dy_dxT")*(r("IdyCu")+r("IdyCu",0,-1)))) + (
                   r("Idx2dyCu")*(r("dx2q")*r("dx_dyBu")*(r("IdxCu",1,0)+r("IdxCu"))+
                                     r("dx2q",-1,0)*r("dx_dyBu",-1,0)*(r("IdxCu")+r("IdxCu",-1,0))))
            cross = (r("Idxdy2u")*(r("dy2h",0,1)*r("dx_dyT",0,1)*(r("IdxCv",0,1)+r("IdxCv",-1,1))+
                                       r("dy2h")*r("dx_dyT")*(r("IdxCv")+r("IdxCv",-1,0)))) + (
                     r("Idx2dyCu")*(r("dx2q")*r("dy_dxBu")*(r("IdyCv",0,1)+r("IdyCv"))+
                                       r("dx2q",-1,0)*r("dy_dxBu",-1,0)*(r("IdyCv",-1,1)+r("IdyCv",-1,0))))
        else:
            cross = (r("Idxdy2v")*(r("dy2q")*r("dx_dyBu")*(r("IdxCu",1,0)+r("IdxCu"))+
                                       r("dy2q",0,-1)*r("dx_dyBu",0,-1)*(r("IdxCu",1,-1)+r("IdxCu",0,-1)))) + (
                     r("Idx2dyCv")*(r("dx2h",1,0)*r("dy_dxT",1,0)*(r("IdyCu",1,0)+r("IdyCu",1,-1))+
                                       r("dx2h")*r("dy_dxT")*(r("IdyCu")+r("IdyCu",0,-1))))
            own = (r("Idxdy2v")*(r("dy2q")*r("dy_dxBu")*(r("IdyCv",0,1)+r("IdyCv"))+
                                     r("dy2q",0,-1)*r("dy_dxBu",0,-1)*(r("IdyCv")+r("IdyCv",0,-1)))) + (
                   r("Idx2dyCv")*(r("dx2h",1,0)*r("dx_dyT",1,0)*(r("IdxCv",1,0)+r("IdxCv"))+
                                     r("dx2h")*r("dx_dyT")*(r("IdxCv")+r("IdxCv",-1,0))))
        for direction,value in ((point,own),("v" if point=="u" else "u",cross)):
            full = torch.zeros_like(sample)
            y0,y1,x0,x1 = box
            full[...,y0:y1,x0:x1] = value
            sensitivity[point+"0"+direction] = full
    for suffix in ("xx","xy"):
        box = bounds["Ah_Max_"+suffix]
        def r(name,row=0,column=0):
            collection = sensitivity if name in sensitivity else result if name in result else grid
            return _region(collection[name],box,row,column)
        if suffix == "xx":
            first = r("dy2h")*(r("dy_dxT")*(r("IdyCu")*r("u0u")+r("IdyCu",0,-1)*r("u0u",0,-1))+
                                  r("dx_dyT")*(r("IdxCv")*r("v0u")+r("IdxCv",-1,0)*r("v0u",-1,0)))*torch.maximum(
                                      r("IdyCu")*r("IareaCu"),r("IdyCu",0,-1)*r("IareaCu",0,-1))
            second = r("dx2h")*(r("dy_dxT")*(r("IdyCu")*r("u0v")+r("IdyCu",0,-1)*r("u0v",0,-1))+
                                   r("dx_dyT")*(r("IdxCv")*r("v0v")+r("IdxCv",-1,0)*r("v0v",-1,0)))*torch.maximum(
                                       r("IdxCv")*r("IareaCv"),r("IdxCv",-1,0)*r("IareaCv",-1,0))
        else:
            first = r("dx2q")*(r("dx_dyBu")*(r("u0u",1,0)*r("IdxCu",1,0)+r("u0u")*r("IdxCu"))+
                                   r("dy_dxBu")*(r("v0u",0,1)*r("IdyCv",0,1)+r("v0u")*r("IdyCv")))*torch.maximum(
                                       r("IdxCu")*r("IareaCu"),r("IdxCu",1,0)*r("IareaCu",1,0))
            second = r("dy2q")*(r("dx_dyBu")*(r("u0v",1,0)*r("IdxCu",1,0)+r("u0v")*r("IdxCu"))+
                                    r("dy_dxBu")*(r("v0v",0,1)*r("IdyCv",0,1)+r("v0v")*r("IdyCv")))*torch.maximum(
                                        r("IdyCv")*r("IareaCv"),r("IdyCv",0,1)*r("IareaCv",0,1))
        denominator = torch.maximum(first,second)
        positive = denominator > 0.
        put("Ah_Max_"+suffix,torch.where(positive,controls["HORVISC_BOUND_COEF"]*.5*inverse_dt/
            torch.where(positive,denominator,torch.ones_like(denominator)),torch.zeros_like(denominator)))
    return {name:result[name] for name in (*STATIC_FIELDS,*(SMAGORINSKY_FIELDS if settings["SMAGORINSKY_KH"] else ()))}


@primal_region
def horizontal_viscosity(h, u, v, grid, controls, static, resolution, state, *, halo=4):
    """Selected complete acceleration producer; no MEKE Ku/Au/momentum source.

    Supply FP64 (...,layer,y,x) h/u/v and persistent diffu/diffv, matching
    GRID_FIELDS and STATIC_FIELDS, and resolution Res_fn_h/Res_fn_q.
    Caller exchanges inputs; the selected producer performs no halo exchange.
    Scalar controls use CONTROL_FIELDS; KH_BG_MIN and H_subroundoff are live
    consumer controls. Remaining coefficients come from the original constructor.
    Require finite fields, nonnegative h/resolution, positive H_subroundoff.
    Source uses unmasked arithmetic face thicknesses. It writes all physical
    faces, including closed ones and western/southern boundary faces; it keeps
    exterior history. Do not pre-mask h or acceleration to change that behavior.
    Classical AD excludes limiter/tie/zero-strain switching surfaces.
    Static controls["settings"] select RESOLN_SCALED_KH (Res_fn scaling),
    SMAGORINSKY_KH (max with Laplac2_const*Shear_mag before scaling) and
    USE_LAND_MASK_FOR_HVISC (h_u/h_v from mask2dT*h, which needs mask2dT).
    Host diagnostics, OBC, GME/Leith/anisotropic/backscatter and allocated MEKE
    momentum-source alternatives are not selected. This is not an RK2 scheduler.
    """
    settings = selected_settings(controls)
    if h.ndim < 3 or h.shape[-3] < 1 or halo != 4 or min(h.shape[-2:]) <= 2*halo:
        raise ValueError("Horizontal viscosity requires layer state and halo=4")
    surface_shape = h.shape[:-3]+h.shape[-2:]
    static_names = (*STATIC_FIELDS,*(SMAGORINSKY_FIELDS if settings["SMAGORINSKY_KH"] else ()))
    grid_names = (*GRID_FIELDS,*(("mask2dT",) if settings["USE_LAND_MASK_FOR_HVISC"] else ()))
    resolution_names = ("Res_fn_h","Res_fn_q") if settings["RESOLN_SCALED_KH"] else ()
    for value in (u,v,state["diffu"],state["diffv"]):
        if value.shape != h.shape: raise ValueError("Horizontal viscosity state shape differs")
    for collection,names in ((grid,grid_names),(static,static_names),(resolution,resolution_names)):
        for name in names:
            value = collection[name]
            if value.shape != surface_shape or value.dtype != h.dtype or value.device != h.device:
                raise ValueError("Horizontal viscosity surface field differs: "+name)
    for value in (h,u,v,state["diffu"],state["diffv"],controls["KH_BG_MIN"],controls["H_subroundoff"]):
        if value.dtype != MODEL_DTYPE or value.device != h.device:
            raise ValueError("Horizontal viscosity requires matching FP64 device")
    if controls["KH_BG_MIN"].ndim != 0 or controls["H_subroundoff"].ndim != 0:
        raise ValueError("Horizontal viscosity requires scalar consumer controls")
    ny,nx = h.shape[-2:]
    ey,ex = ny-halo,nx-halo
    center = (halo-1,ey+1,halo-1,ex+1)
    corner = (halo-1,ey,halo-1,ex)
    local = {}
    def put(name,value,box):
        y0,y1,x0,x1 = box
        local[name] = pad(value,(x0,nx-x1,y0,ny-y1))
    def at(name,box,row=0,column=0):
        if name in local: return _region(local[name],box,row,column)
        if name in ("h","u","v"): return _region({"h":h,"u":u,"v":v}[name],box,row,column)
        collection = static if name in static else resolution if name in resolution else grid
        return _region(collection[name],box,row,column).unsqueeze(-3)
    tension = (halo-2,ey+2,halo-2,ex+2)
    dudx = at("dy_dxT",tension)*(at("IdyCu",tension)*at("u",tension)-at("IdyCu",tension,0,-1)*at("u",tension,0,-1))
    dvdy = at("dx_dyT",tension)*(at("IdxCv",tension)*at("v",tension)-at("IdxCv",tension,-1,0)*at("v",tension,-1,0))
    put("sh_xx",dudx-dvdy,tension)
    # Volume-sized temporaries are released after their last use to bound peak memory.
    del dudx,dvdy
    shear = (halo-2,ey+1,halo-2,ex+1)
    dvdx = at("dy_dxBu",shear)*(at("v",shear,0,1)*at("IdyCv",shear,0,1)-at("v",shear)*at("IdyCv",shear))
    dudy = at("dx_dyBu",shear)*(at("u",shear,1,0)*at("IdxCu",shear,1,0)-at("u",shear)*at("IdxCu",shear))
    put("sh_xy",at("mask2dBu",shear)*(dvdx+dudy),shear)
    del dvdx,dudy
    u_box,v_box = (halo-2,ey+2,halo-2,ex+1),(halo-2,ey+1,halo-2,ex+2)
    if settings["USE_LAND_MASK_FOR_HVISC"]:
        put("h_u",.5*(at("mask2dT",u_box)*at("h",u_box)+at("mask2dT",u_box,0,1)*at("h",u_box,0,1)),u_box)
        put("h_v",.5*(at("mask2dT",v_box)*at("h",v_box)+at("mask2dT",v_box,1,0)*at("h",v_box,1,0)),v_box)
    else:
        put("h_u",.5*(at("h",u_box)+at("h",u_box,0,1)),u_box)
        put("h_v",.5*(at("h",v_box)+at("h",v_box,1,0)),v_box)
    u_box,v_box = (halo-1,ey+1,halo-2,ex+1),(halo-2,ey+1,halo-1,ex+1)
    del_u = (at("Idx2dyCu",u_box)*(at("dx2q",u_box)*at("sh_xy",u_box)-at("dx2q",u_box,-1,0)*at("sh_xy",u_box,-1,0))+
             at("Idxdy2u",u_box)*(at("dy2h",u_box,0,1)*at("sh_xx",u_box,0,1)-at("dy2h",u_box)*at("sh_xx",u_box)))
    del_v = (at("Idxdy2v",v_box)*(at("dy2q",v_box)*at("sh_xy",v_box)-at("dy2q",v_box,0,-1)*at("sh_xy",v_box,0,-1))-
             at("Idx2dyCv",v_box)*(at("dx2h",v_box,1,0)*at("sh_xx",v_box,1,0)-at("dx2h",v_box)*at("sh_xx",v_box)))
    put("Del2u",del_u,u_box)
    put("Del2v",del_v,v_box)
    del del_u,del_v
    def root(value):
        nonzero = value != 0.
        return torch.where(nonzero,torch.sqrt(torch.where(nonzero,value,torch.ones_like(value))),torch.zeros_like(value))
    neglected = controls["H_subroundoff"]
    for suffix,box in (("xx",center),("xy",corner)):
        if suffix == "xx":
            shear_squared = .25*((at("sh_xy",box,-1,-1)**2+at("sh_xy",box)**2)+
                                    (at("sh_xy",box,0,-1)**2+at("sh_xy",box,-1,0)**2))
            magnitude = root(at("sh_xx",box)**2+shear_squared)
            thickness = at("h",box)
            faces = (at("h_u",box),at("h_u",box,0,-1),at("h_v",box),at("h_v",box,-1,0))
        else:
            tension_squared = .25*((at("sh_xx",box)**2+at("sh_xx",box,1,1)**2)+
                                      (at("sh_xx",box,1,0)**2+at("sh_xx",box,0,1)**2))
            magnitude = root(at("sh_xy",box)**2+tension_squared)
            hu0,hu1,hv0,hv1 = at("h_u",box),at("h_u",box,1,0),at("h_v",box),at("h_v",box,0,1)
            thickness = vertex_thickness(hu0,hu1,hv0,hv1,neglected)
            faces = (hu0,hu1,hv0,hv1)
        least = faces[0]
        for face in faces[1:]: least = torch.minimum(least,face)
        ratio = torch.minimum(torch.ones_like(least),least/(thickness+neglected))
        kh = at("Kh_bg_"+suffix,box)
        if settings["SMAGORINSKY_KH"]:
            kh = torch.maximum(kh,at("Laplac2_const_"+suffix,box)*magnitude)
        if settings["RESOLN_SCALED_KH"]:
            kh = at("Res_fn_h" if suffix=="xx" else "Res_fn_q",box)*kh
        kh = torch.maximum(kh,controls["KH_BG_MIN"])
        kh_max = ratio*at("Kh_Max_"+suffix,box)
        limited = kh >= kh_max
        positive = ~limited & (kh > 0.)
        remaining = torch.where(limited,torch.zeros_like(kh),torch.where(positive,
            1.-kh/torch.where(positive,kh_max,torch.ones_like(kh_max)),torch.ones_like(kh)))
        kh = torch.where(limited,kh_max,kh)
        ah = torch.maximum(at("Ah_bg_"+suffix,box),magnitude*(at("Biharm_const_"+suffix,box)+
                                                                         at("Biharm_const2_"+suffix,box)*magnitude))
        ah = torch.minimum(ah,remaining*ratio*at("Ah_Max_"+suffix,box))
        if suffix == "xx":
            du = at("IdyCu",box)*at("Del2u",box)-at("IdyCu",box,0,-1)*at("Del2u",box,0,-1)
            dv = at("IdxCv",box)*at("Del2v",box)-at("IdxCv",box,-1,0)*at("Del2v",box,-1,0)
            stress = (-kh*at("sh_xx",box)+ah*(at("dy_dxT",box)*du-at("dx_dyT",box)*dv))*(thickness*at("reduction_xx",box))
        else:
            dv = at("dy_dxBu",box)*(at("Del2v",box,0,1)*at("IdyCv",box,0,1)-at("Del2v",box)*at("IdyCv",box))
            du = at("dx_dyBu",box)*(at("Del2u",box,1,0)*at("IdxCu",box,1,0)-at("Del2u",box)*at("IdxCu",box))
            stress = (-kh*at("sh_xy",box)+ah*(dv+du))*(thickness*at("mask2dBu",box)*at("reduction_xy",box))
        put("str_"+suffix,stress,box)
        del magnitude,thickness,faces,least,ratio,kh,kh_max,limited,positive,remaining,ah,du,dv,stress
    result = {}
    box = (halo,ey,halo-1,ex)
    diff = ((at("IdxCu",box)*(at("dx2q",box,-1,0)*at("str_xy",box,-1,0)-at("dx2q",box)*at("str_xy",box))+
             at("IdyCu",box)*(at("dy2h",box)*at("str_xx",box)-at("dy2h",box,0,1)*at("str_xx",box,0,1)))*at("IareaCu",box))/(at("h_u",box)+neglected)
    for name,value,region in (("diffu",diff,box),):
        output = state[name].clone()
        y0,y1,x0,x1 = region
        output[...,y0:y1,x0:x1] = value
        result[name] = output
    box = (halo-1,ey,halo,ex)
    diff = ((at("IdyCv",box)*(at("dy2q",box,0,-1)*at("str_xy",box,0,-1)-at("dy2q",box)*at("str_xy",box))-
             at("IdxCv",box)*(at("dx2h",box)*at("str_xx",box)-at("dx2h",box,1,0)*at("str_xx",box,1,0)))*at("IareaCv",box))/(at("h_v",box)+neglected)
    output = state["diffv"].clone()
    y0,y1,x0,x1 = box
    output[...,y0:y1,x0:x1] = diff
    result["diffv"] = output
    return result
