import time

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.metrics import SPRAY_DECISIONS_TOTAL, TERRAIN_GATE_SUPPRESSIONS_TOTAL
from backend.app.models.entities import SprayDecision
from backend.app.schemas.domain import SprayDecisionCreate, SprayReportResponse
from backend.app.services.hal_manager import hal_manager
from backend.app.services.telemetry_service import telemetry_service


class SprayService:
    """
    Manages spray decisions and audit reports.

    RESEARCH SCOPE BOUNDARY:
    Every spray decision is strictly logged and audited.
    Physical actuation remains disabled in this research phase.
    """

    async def log_spray_decision(self, session: AsyncSession, payload: SprayDecisionCreate) -> SprayDecision:
        """Evaluate and persist spray decision (simulated-only)."""
        current_terrain = telemetry_service.get_current_terrain_state()
        terrain_gate_active = payload.terrain_gate_state or current_terrain.terrain_gate_active

        # If terrain gate is active, decisions are suppressed
        decision = "ignore" if terrain_gate_active else payload.decision

        spray_record = SprayDecision(
            rover_id=payload.rover_id,
            detection_id=payload.detection_id,
            timestamp=time.time(),
            decision=decision,
            confidence_at_decision=payload.confidence_at_decision,
            terrain_gate_state=terrain_gate_active,
            pos_x=payload.pos_x,
            pos_y=payload.pos_y,
        )
        try:
            session.add(spray_record)
            await session.commit()
            await session.refresh(spray_record)
        except Exception:
            await session.rollback()
            raise

        # Record into HAL simulated spray actuator audit log
        hal_manager.spray.record_spray_decision(
            class_label=f"detection_{payload.detection_id or 'direct'}",
            confidence=payload.confidence_at_decision,
            pos_x=payload.pos_x,
            pos_y=payload.pos_y,
            timestamp=spray_record.timestamp,
        )

        # Update Prometheus metrics
        terrain_label = "suppressed" if terrain_gate_active else "nominal"
        SPRAY_DECISIONS_TOTAL.labels(decision=decision, terrain_state=terrain_label).inc()
        if terrain_gate_active and payload.decision == "spray":
            TERRAIN_GATE_SUPPRESSIONS_TOTAL.labels(reason="spray_decision").inc()

        return spray_record

    async def list_spray_decisions(
        self, session: AsyncSession, limit: int = 50, offset: int = 0
    ) -> list[SprayDecision]:
        """List recent simulated spray decision logs."""
        stmt = select(SprayDecision).order_by(SprayDecision.timestamp.desc()).offset(offset).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def generate_report(self, session: AsyncSession) -> SprayReportResponse:
        """Generate aggregate report of all spray decisions and gate suppressions."""
        total_stmt = select(func.count(SprayDecision.id))
        total_count = (await session.execute(total_stmt)).scalar() or 0

        spray_stmt = select(func.count(SprayDecision.id)).where(SprayDecision.decision == "spray")
        spray_count = (await session.execute(spray_stmt)).scalar() or 0

        ignore_stmt = select(func.count(SprayDecision.id)).where(SprayDecision.decision == "ignore")
        ignore_count = (await session.execute(ignore_stmt)).scalar() or 0

        suppressed_stmt = select(func.count(SprayDecision.id)).where(
            SprayDecision.terrain_gate_state.is_(True)
        )
        suppressed_count = (await session.execute(suppressed_stmt)).scalar() or 0

        avg_conf_stmt = select(func.avg(SprayDecision.confidence_at_decision))
        avg_conf = (await session.execute(avg_conf_stmt)).scalar() or 0.0

        return SprayReportResponse(
            total_decisions=total_count,
            spray_count=spray_count,
            ignore_count=ignore_count,
            terrain_suppressed_count=suppressed_count,
            average_confidence=round(float(avg_conf), 3),
        )


spray_service = SprayService()
