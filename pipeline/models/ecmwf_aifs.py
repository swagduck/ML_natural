from __future__ import annotations

from .ecmwf_base import EcmwfBaseAdapter


class EcmwfAifsAdapter(EcmwfBaseAdapter):
    """
    ECMWF Artificial Intelligence Forecasting System (AIFS Single) ML model (0.25°).
    Preflight-verified GRIB2 units:
      - 2t: K
      - 10u, 10v: m/s
      - msl: Pa
      - tcc: percent [0, 100]
      - tp: accumulated kg m^-2 (mm) since forecast start -> differenced to mm/h
    """

    model_id = "aifs"
    display_name = "ECMWF AIFS"
    short_label = "AIFS"
    model_kind = "ml"
    ecmwf_model_slug = "aifs-single"
    ecmwf_stream = "oper"
    ecmwf_resol = "0p25"
    tcc_is_fraction = False
    tp_unit = "mm"
