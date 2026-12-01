from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..archive import ArchivedRun, archive_file_path, format_utc_to_run_id, load_archive_run
from .base import TruthFieldBundle, TruthProvider

OWN_ANALYSIS_BIAS_NOTE = (
    "Note: scoring a forecast against its own center's analysis favors that model; "
    "multi-center mean (GFS+IFS) or ERA5 reduces single-center bias."
)


class AnalysisTruthProvider(TruthProvider):
    """
    Analysis-based truth built from step-0 (lead=0h) archived fields initialized at valid_time T.
    Supports:
      - 'consensus_gfs_ifs': mean of GFS and IFS step-0 analyses at T (default when ERA5 absent)
      - 'gfs_analysis': NOAA GFS step-0 analysis at T
      - 'ifs_analysis': ECMWF IFS step-0 analysis at T
      - 'aifs_analysis': ECMWF AIFS step-0 initial state at T
    """

    def __init__(
        self,
        archive_dir: Path,
        *,
        mode: str = "consensus_gfs_ifs",
        preloaded_runs: dict[tuple[str, str], ArchivedRun] | None = None,
    ) -> None:
        self.archive_dir = archive_dir
        self.mode = mode
        self.source_id = mode
        self.label = {
            "consensus_gfs_ifs": "GFS + IFS Analysis Mean",
            "gfs_analysis": "NOAA GFS Analysis (0h)",
            "ifs_analysis": "ECMWF IFS Analysis (0h)",
            "aifs_analysis": "ECMWF AIFS Initial State (0h)",
        }.get(mode, mode)
        self._cache: dict[tuple[str, str], ArchivedRun | None] = {}
        if preloaded_runs:
            self._cache.update(preloaded_runs)

    def is_available(self) -> bool:
        return self.archive_dir.exists()

    def _load_step0(self, model_id: str, valid_time: datetime) -> ArchivedRun | None:
        run_id = format_utc_to_run_id(valid_time)
        key = (model_id, run_id)
        if key in self._cache:
            run = self._cache[key]
        else:
            path = archive_file_path(self.archive_dir, model_id, run_id)
            run = load_archive_run(path) if path.is_file() else None
            self._cache[key] = run
        if run is None or run.index_of_lead(0) is None:
            return None
        return run

    def get_truth(self, valid_time: datetime) -> TruthFieldBundle | None:
        vt = valid_time.astimezone(timezone.utc)

        if self.mode == "consensus_gfs_ifs":
            gfs_run = self._load_step0("gfs", vt)
            ifs_run = self._load_step0("ifs", vt)
            if gfs_run is not None and ifs_run is not None:
                i_g = gfs_run.index_of_lead(0)
                i_i = ifs_run.index_of_lead(0)
                assert i_g is not None and i_i is not None
                return TruthFieldBundle(
                    valid_time=vt,
                    truth_source="consensus_gfs_ifs",
                    truth_label="GFS + IFS Analysis Mean",
                    t2m_k=(gfs_run.t2m_k[i_g] + ifs_run.t2m_k[i_i]) * np.float32(0.5),
                    wind_speed_ms=(gfs_run.wind_speed_ms[i_g] + ifs_run.wind_speed_ms[i_i]) * np.float32(0.5),
                    mslp_pa=(gfs_run.mslp_pa[i_g] + ifs_run.mslp_pa[i_i]) * np.float32(0.5),
                    contributing_centers=("gfs", "ifs"),
                )
            # Fall back to single center only if the other center has no 0h archive at vt
            single = gfs_run or ifs_run
            if single is None:
                return None
            idx = single.index_of_lead(0)
            assert idx is not None
            return TruthFieldBundle(
                valid_time=vt,
                truth_source=f"{single.model}_analysis",
                truth_label=f"{single.model.upper()} Analysis (0h)",
                t2m_k=single.t2m_k[idx],
                wind_speed_ms=single.wind_speed_ms[idx],
                mslp_pa=single.mslp_pa[idx],
                contributing_centers=(single.model,),
            )

        center = self.mode.split("_", 1)[0]
        run = self._load_step0(center, vt)
        if run is None:
            return None
        idx = run.index_of_lead(0)
        assert idx is not None
        return TruthFieldBundle(
            valid_time=vt,
            truth_source=self.mode,
            truth_label=self.label,
            t2m_k=run.t2m_k[idx],
            wind_speed_ms=run.wind_speed_ms[idx],
            mslp_pa=run.mslp_pa[idx],
            contributing_centers=(center,),
        )
