"use client";

import React, { useState } from "react";
import { api } from "@/lib/api";
import { TelemetryData, TerrainProfileType } from "@/types/mission";
import { AlertOctagon, Radio, Mountain, ShieldAlert } from "lucide-react";

interface HeaderProps {
  telemetry: TelemetryData;
  connectionStatus: "connected" | "connecting" | "offline";
  simulateHardware: boolean;
  onTerrainChange?: (terrain: TerrainProfileType) => void;
  onEstopToggle?: (active: boolean) => void;
}

export const Header: React.FC<HeaderProps> = ({
  telemetry,
  connectionStatus,
  simulateHardware,
  onTerrainChange,
  onEstopToggle,
}) => {
  const [isChangingTerrain, setIsChangingTerrain] = useState(false);
  const [isChangingEstop, setIsChangingEstop] = useState(false);

  const handleTerrainClick = async (profile: TerrainProfileType) => {
    setIsChangingTerrain(true);
    try {
      await api.setRoverCommand("start", profile, `Terrain switched to ${profile}`);
      if (onTerrainChange) onTerrainChange(profile);
    } catch {
      // Local fallback in simulated mode
      if (onTerrainChange) onTerrainChange(profile);
    } finally {
      setIsChangingTerrain(false);
    }
  };

  const handleEstopClick = async () => {
    setIsChangingEstop(true);
    const newEstopState = !telemetry.estop_active;
    try {
      await api.setRoverCommand(
        newEstopState ? "e_stop" : "resume",
        undefined,
        newEstopState ? "Console E-Stop triggered" : "Console E-Stop released"
      );
      if (onEstopToggle) onEstopToggle(newEstopState);
    } catch {
      if (onEstopToggle) onEstopToggle(newEstopState);
    } finally {
      setIsChangingEstop(false);
    }
  };

  return (
    <header className="border-b border-panelBorder pb-3 flex flex-wrap items-center justify-between gap-3 text-textWarm">
      {/* Brand & Rover Identity */}
      <div className="flex items-center gap-3">
        <div
          className={`w-2.5 h-2.5 rounded-full ${
            connectionStatus === "connected"
              ? "bg-signalGreen animate-pulse"
              : connectionStatus === "connecting"
              ? "bg-accentAmber animate-pulse"
              : "bg-alertClay"
          }`}
          title={`Telemetry Stream: ${connectionStatus}`}
        />
        <div className="flex flex-col">
          <div className="flex items-center gap-2">
            <h1 className="font-heading text-base font-bold tracking-tight text-textWarm">
              EDGE WEED
            </h1>
            <span className="text-textMuted text-xs font-mono px-1.5 py-0.5 rounded bg-panel border border-panelBorder">
              {telemetry.rover_id.toUpperCase()}
            </span>
          </div>
          <span className="text-[11px] text-textMuted font-sans">
            MISSION CONSOLE &middot; 4-WHEEL ROCKER CHASSIS
          </span>
        </div>
      </div>

      {/* Center: Terrain Profile Selector & Safety Controls */}
      <div className="flex items-center gap-3">
        {/* Terrain Profile Selector */}
        <div className="flex items-center gap-1 bg-panel border border-panelBorder rounded p-1 text-xs font-mono">
          <span className="text-textMuted text-[10px] px-1.5 flex items-center gap-1">
            <Mountain className="w-3 h-3 text-accentAmber" />
            TERRAIN:
          </span>
          {(["flat", "rutted", "muddy"] as TerrainProfileType[]).map((prof) => {
            const isActive = telemetry.terrain_profile === prof;
            return (
              <button
                key={prof}
                onClick={() => handleTerrainClick(prof)}
                disabled={isChangingTerrain}
                className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors uppercase ${
                  isActive
                    ? "bg-accentAmber text-bgDeep font-bold"
                    : "text-textMuted hover:text-textWarm hover:bg-bgDeep"
                }`}
              >
                {prof}
              </button>
            );
          })}
        </div>

        {/* E-Stop Latch */}
        <button
          onClick={handleEstopClick}
          disabled={isChangingEstop}
          aria-label={telemetry.estop_active ? "Disengage Emergency Stop" : "Engage Emergency Stop"}
          className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs font-mono font-bold tracking-wider transition-all border ${
            telemetry.estop_active
              ? "bg-alertClay text-textWarm border-alertClay animate-pulse"
              : "bg-panel text-alertClay border-alertClay/40 hover:bg-alertClay/20"
          }`}
        >
          {telemetry.estop_active ? (
            <>
              <ShieldAlert className="w-3.5 h-3.5" />
              E-STOP LATCHED
            </>
          ) : (
            <>
              <AlertOctagon className="w-3.5 h-3.5" />
              E-STOP
            </>
          )}
        </button>
      </div>

      {/* Right Instrumentation Diagnostics */}
      <div className="flex items-center gap-3 text-xs font-mono">
        <div className="flex items-center gap-1.5 bg-panel border border-panelBorder px-2.5 py-1 rounded">
          <Radio className="w-3.5 h-3.5 text-accentAmber" />
          <span className="text-textMuted text-[11px]">HAL:</span>
          <span className="text-accentAmber font-semibold">
            {simulateHardware ? "SIMULATOR" : "JETSON ORIN"}
          </span>
        </div>

        <div className="flex items-center gap-1.5 bg-panel border border-panelBorder px-2.5 py-1 rounded">
          <span className="text-textMuted text-[11px]">BATTERY:</span>
          <span
            className={`font-semibold ${
              telemetry.battery_pct > 20 ? "text-signalGreen" : "text-alertClay"
            }`}
          >
            {telemetry.battery_pct}%
          </span>
        </div>
      </div>
    </header>
  );
};
