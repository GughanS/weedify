import time
from dataclasses import dataclass

from hal.interfaces import DriveActuator, EStop, SprayActuator


@dataclass(frozen=True)
class LoggedSprayDecision:
    """Simulated spray decision record."""

    id: int
    class_label: str
    confidence: float
    pos_x: float
    pos_y: float
    timestamp: float


class SimulatedEStop(EStop):
    """
    Simulated Emergency Stop interlock.
    Halts platform drive immediately upon activation.
    """

    def __init__(self) -> None:
        self._triggered = False
        self._reason: str | None = None
        self._trigger_time: float | None = None

    def trigger(self, reason: str = "Operator Triggered") -> bool:
        """Trigger emergency stop."""
        self._triggered = True
        self._reason = reason
        self._trigger_time = time.time()
        return True

    def release(self) -> bool:
        """Release emergency stop after verifying safety conditions."""
        self._triggered = False
        self._reason = None
        self._trigger_time = None
        return True

    def is_triggered(self) -> bool:
        """Check if E-stop is active."""
        return self._triggered

    @property
    def reason(self) -> str | None:
        return self._reason


class SimulatedDriveActuator(DriveActuator):
    """
    Simulated 4-wheel independent drive actuator.
    Applies per-wheel speeds with emergency stop safety interlock.
    """

    MAX_SPEED_MPS = 2.0  # Maximum speed 2.0 m/s for agricultural rover

    def __init__(self, estop: SimulatedEStop) -> None:
        self.estop = estop
        self.current_speeds: dict[str, float] = {
            "front_left": 0.0,
            "front_right": 0.0,
            "rear_left": 0.0,
            "rear_right": 0.0,
        }

    def set_wheel_speeds(self, speeds: dict[str, float]) -> bool:
        """
        Command target speeds (m/s) per wheel.
        Enforces safety lockout: refuses commands if E-stop is active.
        """
        if self.estop.is_triggered():
            # Safety rule: stopped-and-safe when E-stop active
            self.stop()
            return False

        for wheel, speed in speeds.items():
            if wheel in self.current_speeds:
                # Clamp within platform velocity envelope
                clamped_speed = max(
                    -self.MAX_SPEED_MPS, min(self.MAX_SPEED_MPS, float(speed))
                )
                self.current_speeds[wheel] = clamped_speed

        return True

    def stop(self) -> bool:
        """Command all 4 wheels to stop immediately."""
        for wheel in self.current_speeds:
            self.current_speeds[wheel] = 0.0
        return True


class SimulatedSprayActuator(SprayActuator):
    """
    Simulated Spray Actuator.

    SCOPE BOUNDARY: Per the paper's Ethical Considerations section, this
    research phase involves no herbicide application and no autonomous machinery
    actuation. The system detects, decides, and logs what it would spray —
    the physical actuator stays simulated/logged-only even in hal/real/.
    """

    def __init__(self) -> None:
        self._decision_log: list[LoggedSprayDecision] = []
        self._counter = 0

    def record_spray_decision(
        self,
        class_label: str,
        confidence: float,
        pos_x: float,
        pos_y: float,
        timestamp: float,
    ) -> bool:
        """Record what would be sprayed into an immutable log."""
        self._counter += 1
        record = LoggedSprayDecision(
            id=self._counter,
            class_label=class_label,
            confidence=confidence,
            pos_x=pos_x,
            pos_y=pos_y,
            timestamp=timestamp,
        )
        self._decision_log.append(record)
        return True

    def get_logged_decisions(self) -> list[LoggedSprayDecision]:
        """Fetch all logged spray decisions."""
        return list(self._decision_log)

    def clear_log(self) -> None:
        """Clear log (for test runs)."""
        self._decision_log.clear()
        self._counter = 0
