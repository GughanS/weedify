import time

from fastapi import APIRouter

from backend.app.core.config import settings
from backend.app.schemas.domain import (
    RoverCommandRequest,
    RoverStatusResponse,
    TerrainStateResponse,
)
from backend.app.services.hal_manager import hal_manager
from backend.app.services.telemetry_service import telemetry_service

router = APIRouter(prefix="/rover", tags=["Rover"])


@router.get("/terrain-state", response_model=TerrainStateResponse)
async def get_terrain_state() -> TerrainStateResponse:
    """
    Get instantaneous platform tilt, wheel slip, and terrain-aware gate state.
    Indicates whether detection confirmations or spray triggers are actively suppressed.
    """
    return telemetry_service.get_current_terrain_state()


@router.post("/command", response_model=RoverStatusResponse)
async def command_rover(request: RoverCommandRequest) -> RoverStatusResponse:
    """
    Issue platform command: start | pause | e_stop | resume.
    E-stop immediately locks out drive actuators.
    """
    hal_manager.command_rover(
        command=request.command,
        reason=request.reason,
        terrain_profile=request.terrain_profile,
    )

    profile_name = hal_manager.sim.terrain_model.profile.value if hal_manager.sim else "hardware"

    return RoverStatusResponse(
        rover_id=settings.ROVER_ID,
        status=hal_manager.status,
        active_profile=profile_name,
        last_command=hal_manager.last_command,
        timestamp=time.time(),
    )
