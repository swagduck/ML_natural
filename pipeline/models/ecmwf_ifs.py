from __future__ import annotations

from .ecmwf_base import EcmwfBaseAdapter


class EcmwfIfsAdapter(EcmwfBaseAdapter):
    """
    ECMWF Integrated Forecasting System (IFS) deterministic physics model (0.25°).
    Preflight-verified GRIB2 units:
      - 2t: K
      - 10u, 10v: m/s
      - msl: Pa
      - tcc: fraction [0, 1] -> unified to % [0, 100]
      - tp: accumulated metres since forecast start -> differenced to mm/h
    """

    model_id = "ifs"
    display_name = "ECMWF IFS"
    short_label = "IFS"
    model_kind = "physics"
    ecmwf_model_slug = "ifs"
    ecmwf_stream = "oper"
    ecmwf_resol = "0p25"
    tcc_is_fraction = True
    tp_unit = "m"
