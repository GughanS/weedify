"use client";

import React from "react";
import { TelemetryData } from "@/types/mission";
import { AlertTriangle, ShieldCheck, Gauge, Layers } from "lucide-react";

interface TelemetryPanelProps {
  telemetry: TelemetryData;
  registeredClasses: string[];
}

export const TelemetryPanel: React.FC<TelemetryPanelProps> = ({
  telemetry,
  registeredClasses,
}) => {
  const isTiltExcessive = Math.abs(telemetry.pitch_deg) > 15 || Math.abs(telemetry.roll_deg) > 15;
  const isSlipExcessive = telemetry.wheel_slip_pct > 25;

  return (
    <div className="flex flex-col gap-3">
      {/* 1. Terrain Gate State Panel (Calm dim-and-explain per Section B) */}
      <div
        className={`border rounded p-3.5 transition-colors ${
          telemetry.terrain_gate_suppressed
            ? "bg-panel border-alertClay/60"
            : "bg-panel border-panelBorder"
        }`}
      >
        <div className="flex items-center justify-between border-b border-panelBorder pb-2 mb-2.5">
          <div className="flex items-center gap-1.5">
            <AlertTriangle
              className={`w-3.5 h-3.5 ${
                telemetry.terrain_gate_suppressed ? "text-alertClay" : "text-signalGreen"
              }`}
            />
            <span className="font-heading text-xs font-semibold tracking-wider text-textMuted uppercase">
              Terrain Gate Status
            </span>
          </div>
          <span
            className={`text-[10px] font-mono px-2 py-0.5 rounded font-bold uppercase ${
              telemetry.terrain_gate_suppressed
                ? "bg-alertClay/20 text-alertClay border border-alertClay/40"
                : "bg-signalGreen/20 text-signalGreen border border-signalGreen/40"
            }`}
          >
            {telemetry.terrain_gate_suppressed ? "SUPPRESSED" : "NOMINAL"}
          </span>
        </div>

        {/* Calm Explanation message */}
        {telemetry.terrain_gate_suppressed ? (
          <div className="bg-bgDeep/70 border border-alertClay/30 rounded p-2.5 text-xs font-sans text-textWarm leading-relaxed">
            <strong className="text-alertClay font-mono block text-[11px] mb-0.5">
              Spray decisions and novelty confirmation suppressed:
            </strong>
            {telemetry.suppression_reason
              ? telemetry.suppression_reason.replace(/_/g, " ")
              : isSlipExcessive
              ? "Excessive wheel slip detected on drive actuators. Frames queued for stabilization."
              : isTiltExcessive
              ? "Platform tilt exceeds 15° threshold. Frames queued for stabilization."
              : "Platform unstabilized. Queued for deferred re-evaluation."}
          </div>
        ) : (
          <p className="text-[11px] text-textMuted font-sans leading-normal">
            Platform within nominal bounds (tilt &le; 15&deg;, wheel slip &le; 25%). Perception gating and decision triggers active.
          </p>
        )}
      </div>

      {/* 2. Tilt & Stability Artificial Horizon Readout */}
      <div className="bg-panel border border-panelBorder rounded p-3.5 flex flex-col gap-2.5">
        <div className="flex items-center justify-between border-b border-panelBorder pb-2">
          <div className="flex items-center gap-1.5">
            <Gauge className="w-3.5 h-3.5 text-accentAmber" />
            <span className="font-heading text-xs font-semibold tracking-wider text-textMuted uppercase">
              Attitude & Wheel Dynamics
            </span>
          </div>
          <span className="text-[10px] font-mono text-textMuted">10 HZ IMU</span>
        </div>

        {/* Dynamic Attitude Bar Gauge */}
        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
          {/* Pitch */}
          <div className="bg-bgDeep border border-panelBorder rounded p-2 flex flex-col gap-1">
            <div className="flex justify-between items-center text-[10px] text-textMuted">
              <span>PITCH TILT</span>
              <span className={Math.abs(telemetry.pitch_deg) > 15 ? "text-alertClay" : "text-textWarm"}>
                {telemetry.pitch_deg > 0 ? `+${telemetry.pitch_deg}°` : `${telemetry.pitch_deg}°`}
              </span>
            </div>
            {/* Visual horizon tilt bar */}
            <div className="h-1.5 bg-panel border border-panelBorder rounded-full overflow-hidden relative">
              <div
                className="h-full bg-accentAmber transition-all duration-100 absolute"
                style={{
                  left: "50%",
                  width: `${Math.min(50, Math.abs(telemetry.pitch_deg) * 2.5)}%`,
                  transform: telemetry.pitch_deg < 0 ? "translateX(-100%)" : "none",
                }}
              />
            </div>
          </div>

          {/* Roll */}
          <div className="bg-bgDeep border border-panelBorder rounded p-2 flex flex-col gap-1">
            <div className="flex justify-between items-center text-[10px] text-textMuted">
              <span>ROLL TILT</span>
              <span className={Math.abs(telemetry.roll_deg) > 15 ? "text-alertClay" : "text-textWarm"}>
                {telemetry.roll_deg > 0 ? `+${telemetry.roll_deg}°` : `${telemetry.roll_deg}°`}
              </span>
            </div>
            <div className="h-1.5 bg-panel border border-panelBorder rounded-full overflow-hidden relative">
              <div
                className="h-full bg-accentAmber transition-all duration-100 absolute"
                style={{
                  left: "50%",
                  width: `${Math.min(50, Math.abs(telemetry.roll_deg) * 2.5)}%`,
                  transform: telemetry.roll_deg < 0 ? "translateX(-100%)" : "none",
                }}
              />
            </div>
          </div>
        </div>

        {/* Wheel Slip Readout */}
        <div className="bg-bgDeep border border-panelBorder rounded p-2 flex flex-col gap-1 text-xs font-mono">
          <div className="flex justify-between items-center text-[10px] text-textMuted">
            <span>WORST WHEEL SLIP</span>
            <span className={telemetry.wheel_slip_pct > 25 ? "text-alertClay font-bold" : "text-signalGreen"}>
              {telemetry.wheel_slip_pct.toFixed(1)}% / 25.0% THRESHOLD
            </span>
          </div>
          <div className="h-1.5 bg-panel border border-panelBorder rounded-full overflow-hidden">
            <div
              className={`h-full transition-all duration-100 ${
                telemetry.wheel_slip_pct > 25 ? "bg-alertClay" : "bg-signalGreen"
              }`}
              style={{ width: `${Math.min(100, telemetry.wheel_slip_pct * 2)}%` }}
            />
          </div>
        </div>
      </div>

      {/* 3. Registered Prototype Classes Inspector */}
      <div className="bg-panel border border-panelBorder rounded p-3.5 flex flex-col gap-2">
        <div className="flex items-center justify-between border-b border-panelBorder pb-1.5">
          <div className="flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-accentAmber" />
            <span className="font-heading text-xs font-semibold tracking-wider text-textMuted uppercase">
              Learned Weed Species
            </span>
          </div>
          <span className="text-[10px] font-mono text-signalGreen">
            {registeredClasses.length} REGISTERED
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto pt-1">
          {registeredClasses.length > 0 ? (
            registeredClasses.map((cls) => (
              <span
                key={cls}
                className="text-[10px] font-mono px-2 py-0.5 rounded bg-bgDeep border border-panelBorder text-textWarm flex items-center gap-1"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-signalGreen" />
                {cls}
              </span>
            ))
          ) : (
            <span className="text-[11px] text-textMuted font-mono py-1">
              No field species confirmed yet.
            </span>
          )}
        </div>
      </div>

      {/* 4. Ethical Scope Boundary Badge */}
      <div className="bg-panel/70 border border-panelBorder/70 rounded p-2.5 flex items-start gap-2 text-[10px] text-textMuted leading-normal">
        <ShieldCheck className="w-3.5 h-3.5 text-signalGreen flex-shrink-0 mt-0.5" />
        <span>
          <strong className="text-textWarm font-semibold">Scope Boundary:</strong> Spray actuation is strictly simulated and audited for research verification. No autonomous machinery or chemical spraying is active.
        </span>
      </div>
    </div>
  );
};
