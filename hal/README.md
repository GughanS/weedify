# Edge Weed — Hardware Abstraction Layer (HAL)

Hardware abstraction layer isolating the application from physical devices and sensors.

## Architecture

The system strictly adheres to the hardware abstraction boundary:
- No domain code in `backend/` or `ai/` directly imports hardware libraries.
- All hardware interactions route through `hal/interfaces.py`.
- Selection between real hardware and simulation is controlled by the `SIMULATE_HARDWARE` environment flag.

## Sensor and Actuator Interfaces

1. `CameraSensor`: Captures RGB camera frames for the perception pipeline.
2. `IMUSensor`: Measures roll, pitch, composite tilt, and dead-reckoned heading.
3. `WheelOdometrySensor`: Monitors commanded vs. observed speed across all 4 wheels independently, calculates wheel slip percentage, and computes dead-reckoned $(x, y)$ position.
4. `DriveActuator`: Commands 4 independent wheel drive motors matching the rocker-suspension chassis.
5. `SprayActuator`:
   > **SCOPE BOUNDARY**: Per the paper's Ethical Considerations, this research phase involves no autonomous herbicide application. The physical spray actuator remains simulated/logged-only in both `hal/simulator/` and `hal/real/`.
6. `EStop`: Immediate emergency stop interface that safely halts drive actuators from any state.

## Testing and Verification
Unit tests for the simulator components are located in `hal/tests/` (executed in Phase 1).

