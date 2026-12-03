"""Constrained water-energy setpoint optimizer with coupled TEC thermal dynamics.

Uses a vectorized coarse grid warm-start over (Tevp, Tcold) followed by fast
SciPy Powell local refinement with zero SHAP or DataFrame overhead inside the
objective loop, keeping per-tick optimization well within the < 250 ms budget.
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

from src.ml_engine import HybridPredictor
from src.physics import (
    apply_condensation_gate,
    calc_specific_energy_kwh_per_l,
    estimate_tec_energy_kwh,
)
from src.schemas import CANONICAL_FEATURES, ControlSetpoint, TelemetryPacket

_TEVP_IDX = CANONICAL_FEATURES.index("Tevp")
_THOT_IDX = CANONICAL_FEATURES.index("Thot")
_TCOLD_IDX = CANONICAL_FEATURES.index("Tcold")
_TH_TEC_IDX = CANONICAL_FEATURES.index("Th_TEC")

_DEW_POINT_MARGIN_C = 0.5
_DEFAULT_AMBIENT_REF_C = 29.0


def _validate_finite(value: float, name: str) -> float:
    """Convert numeric input to float and reject NaN/Inf values."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def _softplus(x: float) -> float:
    """Compute numerically stable softplus log(1 + exp(x))."""
    if x >= 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


class _Candidate(NamedTuple):
    """Lightweight immutable candidate evaluation for optimizer selection."""

    tevp: float
    tcold: float
    yield_l: float
    sec_kwh_per_l: float
    th_tec: float
    penalized_cost: float


class ThermalCouplingModel:
    """Coupled Peltier hot-side and heatsink temperature estimator.

    Calibrated to the operating envelope in data/raw/awg_historical.csv and
    models/scaler_metadata.json:
    - Thot increases monotonically with cooling lift (lower Tcold) and Ambient_Temp.
    - Th_TEC increases monotonically with Thot and fouling_offset, and decreases
      monotonically with convective Wind_Speed.
    """

    __slots__ = (
        "base_lift_offset_c",
        "ambient_weight",
        "thot_weight",
        "heatsink_bias_c",
        "wind_cooling_max_c",
        "wind_cooling_scale",
    )

    def __init__(
        self,
        base_lift_offset_c: float = 16.5,
        ambient_weight: float = 0.44,
        thot_weight: float = 0.56,
        heatsink_bias_c: float = 1.0,
        wind_cooling_max_c: float = 2.2,
        wind_cooling_scale: float = 0.35,
    ) -> None:
        self.base_lift_offset_c = float(base_lift_offset_c)
        self.ambient_weight = float(ambient_weight)
        self.thot_weight = float(thot_weight)
        self.heatsink_bias_c = float(heatsink_bias_c)
        self.wind_cooling_max_c = float(wind_cooling_max_c)
        self.wind_cooling_scale = float(wind_cooling_scale)

    def estimate_thot(self, tcold: float, ambient_temp: float) -> float:
        """Estimate TEC hot-side temperature (C) from cold-side setpoint and ambient."""
        t_cold = _validate_finite(tcold, "tcold")
        t_amb = _validate_finite(ambient_temp, "ambient_temp")
        return t_amb + self.base_lift_offset_c + _softplus(t_amb - t_cold)

    def estimate_th_tec(
        self,
        thot: float,
        wind_speed: float,
        fouling_offset: float = 0.0,
        ambient_temp: float = _DEFAULT_AMBIENT_REF_C,
    ) -> float:
        """Estimate TEC heatsink base temperature (C) under convective cooling and fouling."""
        t_hot = _validate_finite(thot, "thot")
        wind = _validate_finite(wind_speed, "wind_speed")
        fouling = _validate_finite(fouling_offset, "fouling_offset")
        t_amb = _validate_finite(ambient_temp, "ambient_temp")
        if wind < 0.0:
            raise ValueError(f"wind_speed must be non-negative, got {wind_speed!r}")

        wind_cooling = self.wind_cooling_max_c * (
            1.0 - 1.0 / (1.0 + self.wind_cooling_scale * wind)
        )
        return (
            self.ambient_weight * t_amb
            + self.thot_weight * t_hot
            + self.heatsink_bias_c
            - wind_cooling
            + fouling
        )


class SetpointOptimizer:
    """Constrained water-energy optimizer over evaporator and TEC cold-side setpoints."""

    __slots__ = (
        "predictor",
        "thermal_limit_c",
        "lambda_thermal",
        "coupling_model",
        "grid_size",
    )

    def __init__(
        self,
        predictor: HybridPredictor,
        thermal_limit_c: float = 65.0,
        lambda_thermal: float = 10.0,
        coupling_model: ThermalCouplingModel | None = None,
        grid_size: int = 14,
    ) -> None:
        self.predictor = predictor
        self.thermal_limit_c = _validate_finite(thermal_limit_c, "thermal_limit_c")
        self.lambda_thermal = _validate_finite(lambda_thermal, "lambda_thermal")
        self.coupling_model = coupling_model if coupling_model is not None else ThermalCouplingModel()
        if grid_size < 2:
            raise ValueError(f"grid_size must be at least 2, got {grid_size!r}")
        self.grid_size = int(grid_size)

    def _coupled_temps(
        self,
        tcold: float,
        ambient_temp: float,
        wind_speed: float,
        fouling_offset: float,
    ) -> tuple[float, float]:
        """Compute coupled (Thot, Th_TEC) pair for a candidate cold-side setpoint."""
        thot = self.coupling_model.estimate_thot(tcold=tcold, ambient_temp=ambient_temp)
        th_tec = self.coupling_model.estimate_th_tec(
            thot=thot,
            wind_speed=wind_speed,
            fouling_offset=fouling_offset,
            ambient_temp=ambient_temp,
        )
        return thot, th_tec

    def _score_candidate(
        self,
        tevp: float,
        tcold: float,
        thot: float,
        th_tec: float,
        raw_yield_l: float,
        ambient_temp: float,
        dew_point: float,
        dt_hours: float,
    ) -> _Candidate:
        """Compute gated yield, energy, SEC, and thermally penalized cost."""
        gated_yield, _ = apply_condensation_gate(raw_yield_l, tevp, dew_point)
        energy_kwh = estimate_tec_energy_kwh(
            thot=thot,
            tcold=tcold,
            th_tec=th_tec,
            ambient_temp=ambient_temp,
            dt_hours=dt_hours,
        )
        sec = calc_specific_energy_kwh_per_l(energy_kwh, gated_yield)
        thermal_violation = max(0.0, th_tec - self.thermal_limit_c)
        penalized_cost = sec + self.lambda_thermal * (thermal_violation**2)
        return _Candidate(
            tevp=tevp,
            tcold=tcold,
            yield_l=gated_yield,
            sec_kwh_per_l=sec,
            th_tec=th_tec,
            penalized_cost=penalized_cost,
        )

    def _is_feasible(self, tevp: float, tcold: float, th_tec: float, tevp_max: float) -> bool:
        """Return True when setpoint satisfies all box, ordering, and thermal constraints."""
        return (
            0.0 <= tcold <= tevp <= tevp_max + 1e-9
            and th_tec <= self.thermal_limit_c + 1e-9
        )

    def _evaluate_single(
        self,
        x_buf: np.ndarray,
        tevp: float,
        tcold: float,
        ambient_temp: float,
        wind_speed: float,
        dew_point: float,
        dt_hours: float,
        fouling_offset: float,
    ) -> _Candidate:
        """Evaluate a single (Tevp, Tcold) point in-place with zero heap allocation."""
        thot, th_tec = self._coupled_temps(tcold, ambient_temp, wind_speed, fouling_offset)
        x_buf[0, _TEVP_IDX] = tevp
        x_buf[0, _TCOLD_IDX] = tcold
        x_buf[0, _THOT_IDX] = thot
        x_buf[0, _TH_TEC_IDX] = th_tec
        raw_yield = float(self.predictor.predict_raw_batch(x_buf)[0]) * dt_hours
        return self._score_candidate(
            tevp=tevp,
            tcold=tcold,
            thot=thot,
            th_tec=th_tec,
            raw_yield_l=raw_yield,
            ambient_temp=ambient_temp,
            dew_point=dew_point,
            dt_hours=dt_hours,
        )

    def _warm_start_grid(
        self,
        base_features: np.ndarray,
        tevp_max: float,
        ambient_temp: float,
        wind_speed: float,
        dew_point: float,
        dt_hours: float,
        fouling_offset: float,
    ) -> tuple[_Candidate | None, _Candidate]:
        """Evaluate vectorized coarse grid in one predict_raw_batch call."""
        axis = np.linspace(0.0, tevp_max, self.grid_size, dtype=np.float64)
        pairs = [(float(tevp), float(tcold)) for tevp in axis for tcold in axis if tcold <= tevp]

        n_pts = len(pairs)
        X_grid = np.repeat(base_features.reshape(1, -1), n_pts, axis=0)
        thot_vals = np.empty(n_pts, dtype=np.float64)
        th_tec_vals = np.empty(n_pts, dtype=np.float64)

        for idx, (tevp, tcold) in enumerate(pairs):
            thot, th_tec = self._coupled_temps(tcold, ambient_temp, wind_speed, fouling_offset)
            X_grid[idx, _TEVP_IDX] = tevp
            X_grid[idx, _TCOLD_IDX] = tcold
            X_grid[idx, _THOT_IDX] = thot
            X_grid[idx, _TH_TEC_IDX] = th_tec
            thot_vals[idx] = thot
            th_tec_vals[idx] = th_tec

        raw_yields = self.predictor.predict_raw_batch(X_grid) * dt_hours

        best_feasible: _Candidate | None = None
        best_penalized: _Candidate | None = None

        for idx, (tevp, tcold) in enumerate(pairs):
            cand = self._score_candidate(
                tevp=tevp,
                tcold=tcold,
                thot=float(thot_vals[idx]),
                th_tec=float(th_tec_vals[idx]),
                raw_yield_l=float(raw_yields[idx]),
                ambient_temp=ambient_temp,
                dew_point=dew_point,
                dt_hours=dt_hours,
            )
            if best_penalized is None or cand.penalized_cost < best_penalized.penalized_cost:
                best_penalized = cand
            if self._is_feasible(tevp, tcold, cand.th_tec, tevp_max):
                if best_feasible is None or cand.sec_kwh_per_l < best_feasible.sec_kwh_per_l:
                    best_feasible = cand

        assert best_penalized is not None
        return best_feasible, best_penalized

    @staticmethod
    def _unconverged_response(
        packet: TelemetryPacket,
        baseline_yield: float,
        baseline_sec: float,
        t0: float,
    ) -> ControlSetpoint:
        """Build a safe fallback ControlSetpoint when no feasible optimum exists."""
        return ControlSetpoint(
            recommended_tevp=packet.Tevp,
            recommended_tcold=packet.Tcold,
            expected_yield_l=baseline_yield,
            expected_kwh_per_l=baseline_sec,
            baseline_kwh_per_l=baseline_sec,
            estimated_savings_pct=0.0,
            optimization_converged=False,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def optimize(
        self,
        packet: TelemetryPacket,
        dt_hours: float = 1.0,
        fouling_offset: float = 0.0,
    ) -> ControlSetpoint:
        """Find minimum-SEC (Tevp, Tcold) setpoints subject to dew-point and thermal bounds."""
        dt = _validate_finite(dt_hours, "dt_hours")
        fouling = _validate_finite(fouling_offset, "fouling_offset")
        if dt < 0.0:
            raise ValueError(f"dt_hours must be non-negative, got {dt_hours!r}")

        t0 = time.perf_counter()
        baseline_pred = self.predictor.predict_fast(packet, dt_hours=dt)
        baseline_sec = baseline_pred.specific_energy_kwh_per_l

        tevp_max = packet.Dew_Point_Temp - _DEW_POINT_MARGIN_C
        if tevp_max <= 0.0:
            return self._unconverged_response(
                packet, baseline_pred.predicted_yield_l, baseline_sec, t0
            )

        ambient = packet.Ambient_Temp
        wind = packet.Wind_Speed
        dew_point = packet.Dew_Point_Temp
        base_features = packet.to_feature_array()

        best_feasible, best_penalized = self._warm_start_grid(
            base_features=base_features,
            tevp_max=tevp_max,
            ambient_temp=ambient,
            wind_speed=wind,
            dew_point=dew_point,
            dt_hours=dt,
            fouling_offset=fouling,
        )

        x0_cand = best_feasible if best_feasible is not None else best_penalized
        x_buf = base_features.reshape(1, -1).copy()
        best_powell_feasible: _Candidate | None = best_feasible

        def _record_if_better(cand: _Candidate) -> None:
            nonlocal best_powell_feasible
            if self._is_feasible(cand.tevp, cand.tcold, cand.th_tec, tevp_max):
                if (
                    best_powell_feasible is None
                    or cand.sec_kwh_per_l < best_powell_feasible.sec_kwh_per_l
                ):
                    best_powell_feasible = cand

        def _objective(x: np.ndarray) -> float:
            tevp = float(x[0])
            tcold = float(x[1])

            box_penalty = 0.0
            if tevp < 0.0:
                box_penalty += 1000.0 + 100.0 * (tevp**2)
                tevp_eval = 0.0
            elif tevp > tevp_max:
                box_penalty += 1000.0 + 100.0 * ((tevp - tevp_max) ** 2)
                tevp_eval = tevp_max
            else:
                tevp_eval = tevp

            if tcold < 0.0:
                box_penalty += 1000.0 + 100.0 * (tcold**2)
                tcold_eval = 0.0
            elif tcold > tevp_eval:
                box_penalty += 1000.0 + 100.0 * ((tcold - tevp_eval) ** 2)
                tcold_eval = tevp_eval
            else:
                tcold_eval = tcold

            cand = self._evaluate_single(
                x_buf=x_buf,
                tevp=tevp_eval,
                tcold=tcold_eval,
                ambient_temp=ambient,
                wind_speed=wind,
                dew_point=dew_point,
                dt_hours=dt,
                fouling_offset=fouling,
            )
            if box_penalty == 0.0:
                _record_if_better(cand)
            return cand.penalized_cost + box_penalty

        res = minimize(
            _objective,
            x0=np.array([x0_cand.tevp, x0_cand.tcold], dtype=np.float64),
            method="Powell",
            bounds=[(0.0, tevp_max), (0.0, tevp_max)],
            options={"maxiter": 30, "maxfev": 60, "xtol": 0.25, "ftol": 1e-3},
        )

        final_tevp = float(np.clip(res.x[0], 0.0, tevp_max))
        final_tcold = float(np.clip(res.x[1], 0.0, final_tevp))
        final_cand = self._evaluate_single(
            x_buf=x_buf,
            tevp=final_tevp,
            tcold=final_tcold,
            ambient_temp=ambient,
            wind_speed=wind,
            dew_point=dew_point,
            dt_hours=dt,
            fouling_offset=fouling,
        )
        _record_if_better(final_cand)

        if best_powell_feasible is None:
            return self._unconverged_response(
                packet, baseline_pred.predicted_yield_l, baseline_sec, t0
            )

        chosen = best_powell_feasible
        _, baseline_coupled_th_tec = self._coupled_temps(
            packet.Tcold, ambient, wind, fouling
        )
        baseline_feasible = (
            self._is_feasible(packet.Tevp, packet.Tcold, baseline_coupled_th_tec, tevp_max)
            and packet.Th_TEC <= self.thermal_limit_c + 1e-9
        )

        if baseline_feasible and chosen.sec_kwh_per_l > baseline_sec:
            rec_tevp = packet.Tevp
            rec_tcold = packet.Tcold
            exp_yield = baseline_pred.predicted_yield_l
            exp_sec = baseline_sec
        else:
            rec_tevp = min(chosen.tevp, tevp_max)
            rec_tcold = min(chosen.tcold, rec_tevp)
            exp_yield = chosen.yield_l
            exp_sec = chosen.sec_kwh_per_l

        savings_pct = (
            ((baseline_sec - exp_sec) / baseline_sec) * 100.0 if baseline_sec > 0.0 else 0.0
        )

        return ControlSetpoint(
            recommended_tevp=rec_tevp,
            recommended_tcold=rec_tcold,
            expected_yield_l=exp_yield,
            expected_kwh_per_l=exp_sec,
            baseline_kwh_per_l=baseline_sec,
            estimated_savings_pct=savings_pct,
            optimization_converged=True,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
