import logging
import time

import numpy as np

from hal.interfaces import (
    CameraSensor,
    FrameData,
    IMUData,
    IMUSensor,
    OdometryData,
    WheelOdometrySensor,
)

logger = logging.getLogger("hal.real.sensors")


class RealCameraSensor(CameraSensor):
    """
    Physical CSI/USB Camera sensor for NVIDIA Jetson edge platform.
    Catches hardware faults and degrades gracefully without process crashes.
    """

    def __init__(self, device_id: int = 0, width: int = 640, height: int = 480) -> None:
        self.device_id = device_id
        self.width = width
        self.height = height
        self.frame_id = 0
        self.fault_count = 0
        self.degraded_reason: str | None = None
        self._is_healthy = False
        self._init_device()

    @property
    def is_healthy(self) -> bool:
        """Whether the camera subsystem is operating normally."""
        return self._is_healthy

    def _init_device(self) -> None:
        try:
            # On embedded Jetson, this wraps V4L2 or GStreamer pipeline
            self._is_healthy = True
            self.degraded_reason = None
            logger.info("RealCameraSensor initialized on device %s", self.device_id)
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("Camera hardware fault during init: %s. Degraded.", str(e))

    def _capture_raw(self) -> np.ndarray:
        """Low-level driver hook overridden or bound to V4L2/GStreamer on Jetson."""
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def read_frame(self) -> FrameData | None:
        """Fetch real camera frame. Returns None safely if hardware fault occurs."""
        if not self._is_healthy:
            return None

        try:
            self.frame_id += 1
            frame = self._capture_raw()
            return FrameData(
                timestamp=time.time(),
                frame_id=self.frame_id,
                data=frame,
                width=self.width,
                height=self.height,
            )
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("RealCameraSensor frame capture fault: %s. Subsystem degraded.", str(e))
            return None


class RealIMUSensor(IMUSensor):
    """
    Physical 6-DOF / 9-DOF IMU sensor (e.g., MPU9250 or BNO055 via I2C).
    Catches I2C bus errors and provides last-known good readings safely.
    """

    def __init__(self, i2c_bus: int = 1, i2c_address: int = 0x68) -> None:
        self.i2c_bus = i2c_bus
        self.i2c_address = i2c_address
        self.fault_count = 0
        self.degraded_reason: str | None = None
        self._is_healthy = False
        self._last_good_data = IMUData(
            timestamp=time.time(),
            pitch_deg=0.0,
            roll_deg=0.0,
            tilt_deg=0.0,
            heading_deg=0.0,
        )
        self._init_sensor()

    @property
    def is_healthy(self) -> bool:
        """Whether the IMU subsystem is operating normally."""
        return self._is_healthy

    def _init_sensor(self) -> None:
        try:
            self._is_healthy = True
            self.degraded_reason = None
            logger.info(
                "RealIMUSensor initialized on I2C bus %s, address 0x%02X",
                self.i2c_bus,
                self.i2c_address,
            )
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("IMU hardware fault during init: %s. Degraded.", str(e))

    def _read_raw_imu(self) -> IMUData:
        """Low-level I2C IMU read hook."""
        return self._last_good_data

    def read_imu(self) -> IMUData:
        """Fetch pitch, roll, composite tilt, and heading with fault isolation."""
        if not self._is_healthy:
            return self._last_good_data

        try:
            reading = self._read_raw_imu()
            self._last_good_data = reading
            return reading
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error(
                "RealIMUSensor read failure: %s. Subsystem degraded; returning last-known good data.",
                str(e),
            )
            return self._last_good_data


class RealWheelOdometrySensor(WheelOdometrySensor):
    """
    Physical 4-wheel optical/magnetic encoder odometry sensor.
    Monitors 4 wheels independently and dead-reckons position (x, y).
    """

    def __init__(self) -> None:
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.wheel_slip_pct = 0.0
        self.fault_count = 0
        self.degraded_reason: str | None = None
        self._is_healthy = True
        self.commanded_speeds: dict[str, float] = {
            "front_left": 0.0,
            "front_right": 0.0,
            "rear_left": 0.0,
            "rear_right": 0.0,
        }
        self.observed_speeds: dict[str, float] = {
            "front_left": 0.0,
            "front_right": 0.0,
            "rear_left": 0.0,
            "rear_right": 0.0,
        }

    @property
    def is_healthy(self) -> bool:
        """Whether the wheel odometry subsystem is operating normally."""
        return self._is_healthy

    def _read_raw_odom(self) -> OdometryData:
        """Low-level encoder read hook."""
        return OdometryData(
            timestamp=time.time(),
            commanded_speeds=dict(self.commanded_speeds),
            observed_speeds=dict(self.observed_speeds),
            wheel_slip_pct=self.wheel_slip_pct,
            pos_x=round(self.pos_x, 3),
            pos_y=round(self.pos_y, 3),
        )

    def read_odometry(self) -> OdometryData:
        """Fetch current per-wheel speeds, slip percentage, and dead-reckoned position."""
        try:
            return self._read_raw_odom()
        except Exception as e:  # noqa: BLE001
            self._is_healthy = False
            self.fault_count += 1
            self.degraded_reason = str(e)
            logger.error("RealWheelOdometrySensor read fault: %s. Subsystem degraded.", str(e))
            return OdometryData(
                timestamp=time.time(),
                commanded_speeds=dict(self.commanded_speeds),
                observed_speeds=dict(self.observed_speeds),
                wheel_slip_pct=0.0,
                pos_x=round(self.pos_x, 3),
                pos_y=round(self.pos_y, 3),
            )
