"""Dual-layer residual anomaly detection and predictive maintenance RUL tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math

from src.schemas import DiagnosticReport, TelemetryPacket, TwinPrediction


@dataclass(frozen=True, slots=True)
class AnomalyCheckResult:
    """Single-tick output from ``ResidualAnomalyDetector``."""

    residual_error: float
    z_score: float
    is_anomaly: bool
    anomaly_reason: str


@dataclass(frozen=True, slots=True)
class MaintenanceStatus:
    """Single-tick thermal resistance health and RUL output."""

    r_th: float
    r_th_ema: float
    r_th_slope: float
    health_index: float
    rul_hours_estimate: float
    maintenance_alert: bool


class ResidualAnomalyDetector:
    """O(1) sliding-window residual z-score detector with physical fault rules."""

    __slots__ = (
        "window_size",
        "z_threshold",
        "thermal_runaway_c",
        "_min_baseline_samples",
        "_min_std",
        "_window",
        "_sum",
        "_sum_sq",
    )

    def __init__(
        self,
        window_size: int = 30,
        z_threshold: float = 3.0,
        thermal_runaway_c: float = 75.0,
        min_baseline_samples: int = 5,
        min_std: float = 1e-4,
    ) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        if z_threshold <= 0.0:
            raise ValueError(f"z_threshold must be > 0, got {z_threshold}")
        if min_baseline_samples < 1:
            raise ValueError(f"min_baseline_samples must be >= 1, got {min_baseline_samples}")
        if min_std <= 0.0:
            raise ValueError(f"min_std must be > 0, got {min_std}")

        self.window_size = window_size
        self.z_threshold = z_threshold
        self.thermal_runaway_c = thermal_runaway_c
        self._min_baseline_samples = min_baseline_samples
        self._min_std = min_std
        self._window: deque[float] = deque(maxlen=window_size)
        self._sum = 0.0
        self._sum_sq = 0.0

    def reset(self) -> None:
        """Clear sliding residual baseline statistics."""
        self._window.clear()
        self._sum = 0.0
        self._sum_sq = 0.0

    def _push_baseline(self, residual: float) -> None:
        """Update O(1) running sum and sum-of-squares over the bounded deque."""
        if len(self._window) == self.window_size:
            oldest = self._window.popleft()
            self._sum -= oldest
            self._sum_sq -= oldest * oldest
        self._window.append(residual)
        self._sum += residual
        self._sum_sq += residual * residual

    def update(
        self,
        packet: TelemetryPacket,
        prediction: TwinPrediction,
    ) -> AnomalyCheckResult:
        """Evaluate residual z-score and physical safety rules for one tick."""
        reasons: list[str] = []

        if packet.actual_yield_l is None:
            residual_error = 0.0
            z_score = 0.0
        else:
            residual_error = float(packet.actual_yield_l - prediction.predicted_yield_l)
            n = len(self._window)
            if n >= self._min_baseline_samples:
                # Score against prior baseline to avoid outlier self-masking (Samuelson bound).
                mean = self._sum / n
                var = max(0.0, (self._sum_sq / n) - (mean * mean))
                std = max(math.sqrt(var), self._min_std)
                z_score = (residual_error - mean) / std
            else:
                z_score = 0.0

            if abs(z_score) > self.z_threshold:
                reasons.append(
                    f"Yield residual spike (z={z_score:+.2f}, err={residual_error:+.4f} L)"
                )
            else:
                self._push_baseline(residual_error)

        if packet.Th_TEC > self.thermal_runaway_c:
            reasons.append(
                f"Heatsink thermal runaway (Th_TEC={packet.Th_TEC:.1f}C > {self.thermal_runaway_c:.1f}C)"
            )

        is_machine_running = (packet.Th_TEC > packet.Ambient_Temp) or (
            (packet.Thot - packet.Tcold) > 1.0
        )
        if is_machine_running and packet.Tevp >= packet.Dew_Point_Temp:
            reasons.append(
                f"Sub-dewpoint margin lost (Tevp={packet.Tevp:.1f}C >= Td={packet.Dew_Point_Temp:.1f}C)"
            )

        if not reasons:
            return AnomalyCheckResult(
                residual_error=residual_error,
                z_score=z_score,
                is_anomaly=False,
                anomaly_reason="Normal",
            )
        return AnomalyCheckResult(
            residual_error=residual_error,
            z_score=z_score,
            is_anomaly=True,
            anomaly_reason="; ".join(reasons),
        )


class PredictiveMaintenanceTracker:
    """EMA thermal-resistance health index and linear-trend RUL estimator."""

    __slots__ = (
        "alpha",
        "slope_window",
        "max_rul_hours",
        "_configured_baseline",
        "_configured_critical",
        "_r_th_baseline",
        "_r_th_critical",
        "_r_th_ema",
        "_ema_history",
        "_cum_hours",
        "_last_timestamp",
    )

    def __init__(
        self,
        alpha: float = 0.2,
        r_th_baseline: float | None = None,
        r_th_critical: float | None = None,
        slope_window: int = 15,
        max_rul_hours: float = 10_000.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if slope_window < 2:
            raise ValueError(f"slope_window must be >= 2, got {slope_window}")
        if max_rul_hours <= 0.0:
            raise ValueError(f"max_rul_hours must be > 0, got {max_rul_hours}")
        if r_th_baseline is not None and r_th_baseline <= 0.0:
            raise ValueError(f"r_th_baseline must be > 0 when provided, got {r_th_baseline}")
        if (
            r_th_baseline is not None
            and r_th_critical is not None
            and r_th_critical <= r_th_baseline
        ):
            raise ValueError(
                f"r_th_critical ({r_th_critical}) must exceed r_th_baseline ({r_th_baseline})"
            )

        self.alpha = alpha
        self.slope_window = slope_window
        self.max_rul_hours = max_rul_hours
        self._configured_baseline = r_th_baseline
        self._configured_critical = r_th_critical
        self._r_th_baseline: float | None = None
        self._r_th_critical: float | None = None
        self._r_th_ema: float | None = None
        self._ema_history: deque[tuple[float, float]] = deque(maxlen=slope_window)
        self._cum_hours = 0.0
        self._last_timestamp: datetime | None = None
        self.reset()

    @staticmethod
    def _default_critical(baseline: float) -> float:
        return max(baseline * 2.2, baseline + 0.35)

    def reset(self) -> None:
        """Reset EMA, baseline auto-calibration, and RUL trend buffer."""
        self._r_th_baseline = self._configured_baseline
        if self._configured_critical is not None:
            self._r_th_critical = self._configured_critical
        elif self._configured_baseline is not None:
            self._r_th_critical = self._default_critical(self._configured_baseline)
        else:
            self._r_th_critical = None
        self._r_th_ema = None
        self._ema_history.clear()
        self._cum_hours = 0.0
        self._last_timestamp = None

    def _resolve_dt_hours(self, timestamp: datetime, dt_hours: float | None) -> float:
        if dt_hours is not None:
            if dt_hours <= 0.0:
                raise ValueError(f"dt_hours must be > 0, got {dt_hours}")
            return float(dt_hours)
        if self._last_timestamp is not None and timestamp > self._last_timestamp:
            delta_h = (timestamp - self._last_timestamp).total_seconds() / 3600.0
            if delta_h > 0.0:
                return delta_h
        return 1.0

    def _compute_slope(self) -> float:
        k = len(self._ema_history)
        if k < 2:
            return 0.0
        t_mean = sum(pt[0] for pt in self._ema_history) / k
        y_mean = sum(pt[1] for pt in self._ema_history) / k
        num = 0.0
        den = 0.0
        for t_i, y_i in self._ema_history:
            dt = t_i - t_mean
            num += dt * (y_i - y_mean)
            den += dt * dt
        if den <= 1e-12:
            return 0.0
        return num / den

    def update(
        self,
        packet: TelemetryPacket,
        dt_hours: float | None = None,
    ) -> MaintenanceStatus:
        """Compute R_th, update EMA and health index, and estimate RUL hours."""
        r_th = max(
            0.0,
            (packet.Th_TEC - packet.Ambient_Temp) / max(packet.Thot - packet.Tcold, 1.0),
        )

        if self._r_th_ema is None:
            if dt_hours is not None and dt_hours <= 0.0:
                raise ValueError(f"dt_hours must be > 0, got {dt_hours}")
            self._r_th_ema = r_th
            if self._r_th_baseline is None:
                self._r_th_baseline = max(r_th, 1e-3)
            if self._r_th_critical is None:
                self._r_th_critical = self._default_critical(self._r_th_baseline)
            elif self._r_th_critical <= self._r_th_baseline:
                self._r_th_critical = self._r_th_baseline + 0.35
            self._cum_hours = 0.0
        else:
            self._r_th_ema = self.alpha * r_th + (1.0 - self.alpha) * self._r_th_ema
            self._cum_hours += self._resolve_dt_hours(packet.timestamp, dt_hours)

        self._last_timestamp = packet.timestamp
        self._ema_history.append((self._cum_hours, self._r_th_ema))

        baseline = self._r_th_baseline if self._r_th_baseline is not None else r_th
        critical = self._r_th_critical if self._r_th_critical is not None else baseline + 0.35
        span = max(critical - baseline, 1e-6)
        degradation = (self._r_th_ema - baseline) / span
        health_index = min(100.0, max(0.0, 100.0 * (1.0 - degradation)))

        slope = self._compute_slope()
        if self._r_th_ema >= critical:
            rul_hours_estimate = 0.0
        elif slope <= 1e-9:
            rul_hours_estimate = self.max_rul_hours
        else:
            raw_rul = (critical - self._r_th_ema) / slope
            rul_hours_estimate = min(self.max_rul_hours, max(0.0, raw_rul))

        maintenance_alert = (health_index < 30.0) or (rul_hours_estimate < 24.0)
        return MaintenanceStatus(
            r_th=r_th,
            r_th_ema=self._r_th_ema,
            r_th_slope=slope,
            health_index=health_index,
            rul_hours_estimate=rul_hours_estimate,
            maintenance_alert=maintenance_alert,
        )


class DiagnosticsEngine:
    """Unified diagnostics facade producing ``DiagnosticReport`` per tick."""

    __slots__ = ("anomaly_detector", "maintenance_tracker")

    def __init__(
        self,
        anomaly_detector: ResidualAnomalyDetector | None = None,
        maintenance_tracker: PredictiveMaintenanceTracker | None = None,
    ) -> None:
        self.anomaly_detector = anomaly_detector or ResidualAnomalyDetector()
        self.maintenance_tracker = maintenance_tracker or PredictiveMaintenanceTracker()

    def reset(self) -> None:
        """Reset both anomaly detector and predictive maintenance tracker."""
        self.anomaly_detector.reset()
        self.maintenance_tracker.reset()

    def evaluate(
        self,
        packet: TelemetryPacket,
        prediction: TwinPrediction,
        dt_hours: float | None = None,
    ) -> DiagnosticReport:
        """Run anomaly detection and RUL tracking, returning a ``DiagnosticReport``."""
        anomaly = self.anomaly_detector.update(packet, prediction)
        maint = self.maintenance_tracker.update(packet, dt_hours=dt_hours)

        anomaly_reason = anomaly.anomaly_reason
        if prediction.is_ood:
            ood_note = "OOD input warning: telemetry outside training envelope"
            if anomaly.is_anomaly:
                anomaly_reason = f"{anomaly_reason}; {ood_note}"
            else:
                anomaly_reason = f"Normal ({ood_note})"

        return DiagnosticReport(
            residual_error=anomaly.residual_error,
            z_score=anomaly.z_score,
            is_anomaly=anomaly.is_anomaly,
            anomaly_reason=anomaly_reason,
            health_index=maint.health_index,
            rul_hours_estimate=maint.rul_hours_estimate,
            maintenance_alert=maint.maintenance_alert,
        )
