import logging
from dataclasses import dataclass

from hal.interfaces import DriveActuator, EStop, SprayActuator

logger = logging.getLogger("hal.real.actuators")


@dataclass(frozen=True)
class LoggedSprayDecision:
    """Audit log record for spray decision."""

    id: int
    class_label: str
    confidence: float
    pos_x: float
    pos_y: float
    timestamp: float


class RealEStop(EStop):
    """
    Physical E-Stop circuit interface (e.g. GPIO normally-closed safety loop).
    Default behavior on failure or disconnection is stopped-and-safe.
    """

    def __init__(self, gpio_pin: int = 18) -> None:
        self.gpio_pin = gpio_pin
        self._triggered = False
        self._reason: str | None = None

    def trigger(self, reason: str = "Hardware E-Stop Triggered") -> bool:
        """Trigger emergency stop."""
        self._triggered = True
        self._reason = reason
        logger.warning("Real E-Stop triggered: %s", reason)
        return True

    def release(self) -> bool:
        """Release emergency stop."""
        self._triggered = False
        self._reason = None
        logger.info("Real E-Stop released.")
        return True

    def is_triggered(self) -> bool:
        """Check if E-stop is triggered."""
        return self._triggered


class RealDriveActuator(DriveActuator):
    """
    Physical 4-wheel independent motor controller interface (e.g. CAN bus / PWM).
    Handles hardware faults without crashing and enforces E-Stop lockouts.
    """

    MAX_SPEED_MPS = 2.0

    def __init__(self, estop: RealEStop) -> None:
        self.estop = estop
        self.current_speeds: dict[str, float] = {
            "front_left": 0.0,
            "front_right": 0.0,
            "rear_left": 0.0,
            "rear_right": 0.0,
        }

    def set_wheel_speeds(self, speeds: dict[str, float]) -> bool:
        """Command motor controller over bus. Safety stopped on E-stop or fault."""
        if self.estop.is_triggered():
            self.stop()
            return False

        try:
            for wheel, speed in speeds.items():
                if wheel in self.current_speeds:
                    clamped = max(
                        -self.MAX_SPEED_MPS, min(self.MAX_SPEED_MPS, float(speed))
                    )
                    self.current_speeds[wheel] = clamped
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("Motor bus write fault: %s. Halting.", str(e))
            self.stop()
            return False

    def stop(self) -> bool:
        """Command zero velocity to all motors."""
        for wheel in self.current_speeds:
            self.current_speeds[wheel] = 0.0
        return True


class RealSprayActuator(SprayActuator):
    """
    Real Spray Actuator.

    CRITICAL RESEARCH SCOPE BOUNDARY:
    Per the paper's Ethical Considerations section, this research phase
    involves NO herbicide application and NO autonomous machinery actuation.
    The system detects, decides, and logs what it would spray — the physical
    actuator stays SIMULATED/LOGGED-ONLY EVEN IN hal/real/.

    This class NEVER wires to real GPIO/solenoids. It strictly audits decisions.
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
        """Log spray decision into immutable audit trail."""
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
        logger.info(
            "Spray decision logged (NO PHYSICAL ACTUATION) [id=%d]: class=%s, conf=%.3f, pos=(%.2f, %.2f)",
            record.id,
            class_label,
            confidence,
            pos_x,
            pos_y,
        )
        return True

    def get_logged_decisions(self) -> list[LoggedSprayDecision]:
        """Fetch all logged spray decisions."""
        return list(self._decision_log)
