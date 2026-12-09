"""
Atomic file persistence and power-loss recovery helpers.

Guarantees per AGENTS.md:
- No corrupted model, adapter, or prototype files if power is lost mid-write.
- Temp file written in the target directory, flushed + fsynced, then atomically
  renamed over the destination via ``os.replace``.
- Startup recovery removes stale ``*.tmp`` fragments left by an interrupted
  write and resets any previously ``running`` rovers to stopped-and-safe
  ``idle`` state.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.models.entities import Rover

logger = logging.getLogger("backend.core.persistence")


def atomic_write_bytes(target_path: str | Path, payload: bytes) -> Path:
    """Write ``payload`` atomically using temp-file + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target_path: str | Path, data: Any) -> Path:
    """Serialize ``data`` to JSON and persist atomically."""
    encoded = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
    return atomic_write_bytes(target_path, encoded)


def cleanup_orphaned_temp_files(directory: str | Path) -> list[str]:
    """Remove leftover ``*.tmp`` files created by interrupted atomic writes."""
    root = Path(directory)
    if not root.exists():
        return []

    removed: list[str] = []
    for tmp_file in root.rglob("*.tmp"):
        try:
            tmp_file.unlink()
            removed.append(str(tmp_file))
        except OSError as exc:
            logger.warning("Failed to remove orphan temp file %s: %s", tmp_file, exc)

    if removed:
        logger.warning(
            "Power-loss recovery removed %d orphaned temporary file(s): %s",
            len(removed),
            removed,
        )
    return removed


async def recover_in_progress_state(
    session: AsyncSession,
    state_dir: str | Path = "models/state",
) -> dict[str, Any]:
    """
    Execute startup power-loss recovery:
      1. Clean up orphaned ``*.tmp`` write fragments in ``state_dir``.
      2. Transition any rovers left in ``running`` state back to stopped-and-safe ``idle``.
    """
    cleaned_files = cleanup_orphaned_temp_files(state_dir)

    result = await session.execute(update(Rover).where(Rover.status == "running").values(status="idle"))
    await session.commit()
    reset_rovers = int(getattr(result, "rowcount", 0) or 0)

    if reset_rovers > 0 or cleaned_files:
        logger.warning(
            "Power-loss startup recovery completed: reset_rovers=%d, cleaned_tmp_files=%d",
            reset_rovers,
            len(cleaned_files),
        )

    return {
        "reset_rovers": reset_rovers,
        "cleaned_tmp_files": cleaned_files,
    }
