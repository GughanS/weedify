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
    Default behavior on failure or disconnection is stopped-and-safe (returns triggered=True).
    """

    def __init__(self, gpio_pin: int = 18) -> None:
        self.gpio_pin = gpio_pin
        self._triggered = False
        self._reason: str | None = None
        self.fault_count = 0
        self.degraded_reason: str | None = None
        self._is_healthy = True

    @property
    def is_healthy(self) -> bool:
        """Whether the E-stop hardware interface is healthy."""
        return self._is_healthy

    def _write_estop_pin(self, engaged: bool) -> None:
        """Low-level GPIO safety relay hook."""
        _ = engaged

    def _read_estop_pin(self) -> bool:
        """Low-level GPIO safety loop read hook."""
        return self._triggered

    def trigger(self, reason: str = "Hardware E-Stop Triggered") -> bool:
        """Trigger emergency stop. Fails safe to latched state on GPIO error."""
        self._triggered = True
        self._reason = reason
        try:
            self._write_estop_pin(True)
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("Real E-Stop GPIO write fault during trigger: %s. Latched safe.", str(e))
        logger.warning("Real E-Stop triggered: %s", reason)
        return True

    def release(self) -> bool:
        """Release emergency stop only if GPIO loop is responsive."""
        try:
            self._write_estop_pin(False)
            self._triggered = False
            self._reason = None
            logger.info("Real E-Stop released.")
            return True
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            self._triggered = True  # Fail safe: stay stopped on hardware uncertainty
            logger.error("Real E-Stop release fault: %s. Staying stopped-and-safe.", str(e))
            return False

    def is_triggered(self) -> bool:
        """Check if E-stop is triggered. Returns True (stopped-and-safe) on any read fault."""
        try:
            return self._read_estop_pin() or self._triggered
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            self._triggered = True
            logger.error("Real E-Stop read fault: %s. Failing safe to E-Stop active.", str(e))
            return True


class RealDriveActuator(DriveActuator):
    """
    Physical 4-wheel independent motor controller interface (e.g. CAN bus / PWM).
    Handles hardware faults without crashing and enforces E-Stop lockouts.
    """

    MAX_SPEED_MPS = 2.0

    def __init__(self, estop: RealEStop) -> None:
        self.estop = estop
        self.fault_count = 0
        self.degraded_reason: str | None = None
        self._is_healthy = True
        self.current_speeds: dict[str, float] = {
            "front_left": 0.0,
            "front_right": 0.0,
            "rear_left": 0.0,
            "rear_right": 0.0,
        }

    @property
    def is_healthy(self) -> bool:
        """Whether the drive motor bus is healthy."""
        return self._is_healthy

    def _write_motor_bus(self, speeds: dict[str, float]) -> None:
        """Low-level CAN/PWM motor controller write hook."""
        _ = speeds

    def set_wheel_speeds(self, speeds: dict[str, float]) -> bool:
        """Command motor controller over bus. Safety stopped on E-stop or fault."""
        if self.estop.is_triggered():
            self.stop()
            return False

        try:
            target = dict(self.current_speeds)
            for wheel, speed in speeds.items():
                if wheel in target:
                    clamped = max(-self.MAX_SPEED_MPS, min(self.MAX_SPEED_MPS, float(speed)))
                    target[wheel] = clamped
            self._write_motor_bus(target)
            self.current_speeds = target
            return True
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("Motor bus write fault: %s. Halting drive.", str(e))
            self.stop()
            return False

    def stop(self) -> bool:
        """Command zero velocity to all motors safely."""
        for wheel in self.current_speeds:
            self.current_speeds[wheel] = 0.0
        try:
            self._write_motor_bus(self.current_speeds)
            return True
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("Motor bus stop write fault: %s. Local state zeroed.", str(e))
            return False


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
        self.fault_count = 0
        self.degraded_reason: str | None = None
        self._is_healthy = True

    @property
    def is_healthy(self) -> bool:
        """Whether the simulated/logged spray audit sink is healthy."""
        return self._is_healthy

    def record_spray_decision(
        self,
        class_label: str,
        confidence: float,
        pos_x: float,
        pos_y: float,
        timestamp: float,
    ) -> bool:
        """Log spray decision into immutable audit trail without crashing on fault."""
        try:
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
                "Spray decision logged (NO PHYSICAL ACTUATION) [id=%d]: "
                "class=%s, conf=%.3f, pos=(%.2f, %.2f)",
                record.id,
                class_label,
                confidence,
                pos_x,
                pos_y,
            )
            return True
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("RealSprayActuator audit logging fault: %s", str(e))
            return False

    def get_logged_decisions(self) -> list[LoggedSprayDecision]:
        """Fetch all logged spray decisions."""
        return list(self._decision_log)
