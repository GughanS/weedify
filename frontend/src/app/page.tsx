"use client";

import React, { useEffect, useState } from "react";
import { Terminal, Shield, AlertTriangle, Compass, CheckCircle2 } from "lucide-react";

export default function MissionConsole() {
  const [health, setHealth] = useState<{ status: string; simulate_hardware: boolean } | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((res) => res.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: "offline", simulate_hardware: true }));
  }, []);

  return (
    <main className="min-h-screen bg-bgDeep text-textWarm p-4 lg:p-6 flex flex-col gap-4">
      {/* Platform Header / Instrumentation Bar */}
      <header className="border-b border-panelBorder pb-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-3 h-3 rounded-full bg-signalGreen animate-pulse" />
          <h1 className="font-heading text-lg font-bold tracking-tight">
            EDGE WEED <span className="text-textMuted font-normal text-sm">MISSION CONSOLE</span>
          </h1>
          <span className="px-2 py-0.5 text-xs font-mono rounded bg-panel border border-panelBorder text-textMuted">
            ROVER-01
          </span>
        </div>

        <div className="flex items-center gap-4 text-xs font-mono">
          <div className="flex items-center gap-1.5 text-textMuted">
            <span>HAL:</span>
            <span className="text-accentAmber font-semibold">
              {health?.simulate_hardware ? "SIMULATOR" : "HARDWARE"}
            </span>
          </div>
          <div className="flex items-center gap-1.5 text-textMuted">
            <span>SYSTEM:</span>
            <span className="text-signalGreen font-semibold">
              {health?.status ? health.status.toUpperCase() : "CONNECTING"}
            </span>
          </div>
        </div>
      </header>

      {/* Main Mission Console Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 flex-1">
        {/* HERO SPLIT VIEW: Camera & Field Map (8 cols) */}
        <div className="lg:col-span-8 flex flex-col gap-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 h-full">
            {/* Live Camera View */}
            <div className="bg-panel border border-panelBorder rounded flex flex-col p-3 min-h-[320px]">
              <div className="flex items-center justify-between border-b border-panelBorder pb-2 mb-3">
                <span className="font-heading text-xs font-semibold tracking-wider text-textMuted flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5 text-accentAmber" />
                  OPTICAL SENSOR STREAM
                </span>
                <span className="text-[11px] font-mono text-signalGreen">60 FPS</span>
              </div>
              <div className="flex-1 bg-bgDeep border border-panelBorder/60 rounded flex items-center justify-center relative overflow-hidden">
                <div className="absolute inset-0 bg-[radial-gradient(#273A2E_1px,transparent_1px)] [background-size:16px_16px] opacity-40" />
                <span className="font-mono text-xs text-textMuted z-10">
                  AWAITING CAMERA FRAMES [SIMULATOR]
                </span>
              </div>
            </div>

            {/* Field Dead-Reckoning Map */}
            <div className="bg-panel border border-panelBorder rounded flex flex-col p-3 min-h-[320px]">
              <div className="flex items-center justify-between border-b border-panelBorder pb-2 mb-3">
                <span className="font-heading text-xs font-semibold tracking-wider text-textMuted flex items-center gap-1.5">
                  <Compass className="w-3.5 h-3.5 text-accentAmber" />
                  DEAD-RECKONING MAP (NO GNSS)
                </span>
                <span className="text-[11px] font-mono text-textMuted">ODOM TRACKING</span>
              </div>
              <div className="flex-1 bg-bgDeep border border-panelBorder/60 rounded flex items-center justify-center relative">
                <div className="absolute inset-0 bg-[linear-gradient(to_right,#1C2920_1px,transparent_1px),linear-gradient(to_bottom,#1C2920_1px,transparent_1px)] bg-[size:24px_24px] opacity-40" />
                <span className="font-mono text-xs text-textMuted z-10">
                  LOCAL TRAJECTORY CANVAS
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* TELEMETRY & ADAPTATION INSTRUMENTS (4 cols) */}
        <div className="lg:col-span-4 flex flex-col gap-4">
          {/* Species Confirmation Section */}
          <div className="bg-panel border border-panelBorder rounded p-4">
            <div className="flex items-center justify-between border-b border-panelBorder pb-2 mb-3">
              <span className="font-heading text-xs font-semibold tracking-wider text-textMuted flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-accentAmber" />
                FIELD ADAPTATION GATE
              </span>
              <span className="text-[11px] font-mono text-accentAmber">STANDBY</span>
            </div>
            <p className="text-xs text-textMuted leading-relaxed">
              Candidate regions satisfying novelty and temporal consistency thresholds will appear here for single-tap operator confirmation.
            </p>
          </div>

          {/* Terrain & Uncertainty Gate Monitor */}
          <div className="bg-panel border border-panelBorder rounded p-4">
            <div className="flex items-center justify-between border-b border-panelBorder pb-2 mb-3">
              <span className="font-heading text-xs font-semibold tracking-wider text-textMuted flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 text-signalGreen" />
                TERRAIN STABILITY
              </span>
              <span className="text-[11px] font-mono text-signalGreen">NOMINAL</span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs font-mono">
              <div className="bg-bgDeep p-2 rounded border border-panelBorder">
                <span className="text-textMuted block text-[10px]">PITCH / ROLL TILT</span>
                <span className="text-textWarm font-semibold">0.0°</span>
              </div>
              <div className="bg-bgDeep p-2 rounded border border-panelBorder">
                <span className="text-textMuted block text-[10px]">WHEEL SLIP</span>
                <span className="text-textWarm font-semibold">0.0%</span>
              </div>
            </div>
          </div>

          {/* Scope & Safety Status */}
          <div className="bg-panel border border-panelBorder rounded p-4">
            <div className="flex items-center gap-2 mb-2">
              <Shield className="w-3.5 h-3.5 text-accentAmber" />
              <span className="font-heading text-xs font-semibold tracking-wider text-textMuted">
                ETHICAL SCOPE BOUNDARY
              </span>
            </div>
            <p className="text-[11px] text-textMuted leading-normal">
              Autonomous chemical spray actuation disabled. All spray decisions are strictly evaluated, verified, and logged in simulated mode.
            </p>
          </div>
        </div>
      </div>
    </main>
  );
}

