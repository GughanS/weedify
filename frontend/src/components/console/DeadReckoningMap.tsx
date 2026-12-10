"use client";

import React, { useMemo } from "react";
import { TelemetryData } from "@/types/mission";
import { PositionPoint } from "@/lib/useTelemetry";
import { Compass, Navigation } from "lucide-react";

interface DeadReckoningMapProps {
  telemetry: TelemetryData;
  trackHistory: PositionPoint[];
}

export const DeadReckoningMap: React.FC<DeadReckoningMapProps> = ({ telemetry, trackHistory }) => {
  // Field coordinate bounds: 20m x 20m centered at (0, 0)
  const rangeMeters = 16;
  const viewBoxSize = 400;

  // Convert (x, y) meters to SVG canvas coordinates
  const toSvgCoords = (x: number, y: number) => {
    const half = viewBoxSize / 2;
    const scale = half / (rangeMeters / 2);
    // Invert Y for cartesian field coordinates
    return {
      svgX: half + x * scale,
      svgY: half - y * scale,
    };
  };

  const currentRoverPos = toSvgCoords(telemetry.pos_x, telemetry.pos_y);

  // Path string for dead-reckoned trail
  const pathD = useMemo(() => {
    if (trackHistory.length === 0) return "";
    return trackHistory
      .map((pt, idx) => {
        const { svgX, svgY } = toSvgCoords(pt.x, pt.y);
        return `${idx === 0 ? "M" : "L"} ${svgX.toFixed(1)} ${svgY.toFixed(1)}`;
      })
      .join(" ");
  }, [trackHistory]);

  return (
    <div className="bg-panel border border-panelBorder rounded flex flex-col p-3.5 min-h-[420px] relative select-none overflow-hidden">
      {/* Map Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-panelBorder pb-2.5 mb-3">
        <div className="flex items-center gap-2">
          <Compass className="w-3.5 h-3.5 text-accentAmber" />
          <span className="font-heading text-xs font-semibold tracking-wider text-textMuted uppercase">
            Dead-Reckoning Local Map
          </span>
          <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-bgDeep text-textMuted border border-panelBorder">
            NO GNSS / ODOM ONLY
          </span>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono text-textMuted">
          <span>X: <strong className="text-textWarm">{telemetry.pos_x.toFixed(2)}m</strong></span>
          <span>Y: <strong className="text-textWarm">{telemetry.pos_y.toFixed(2)}m</strong></span>
          <span>HDG: <strong className="text-accentAmber">{telemetry.heading_deg.toFixed(0)}°</strong></span>
        </div>
      </div>

      {/* SVG Canvas Map Area */}
      <div className="flex-1 bg-bgDeep border border-panelBorder/70 rounded relative overflow-hidden flex items-center justify-center min-h-[300px]">
        <svg
          viewBox={`0 0 ${viewBoxSize} ${viewBoxSize}`}
          className="w-full h-full max-h-[360px]"
          aria-label="Rover dead-reckoning trajectory map"
        >
          <defs>
            {/* Field Grid Pattern: 2m grid lines */}
            <pattern
              id="fieldGrid"
              width={viewBoxSize / 8}
              height={viewBoxSize / 8}
              patternUnits="userSpaceOnUse"
            >
              <path
                d={`M ${viewBoxSize / 8} 0 L 0 0 0 ${viewBoxSize / 8}`}
                fill="none"
                stroke="#1C2920"
                strokeWidth="1.2"
              />
            </pattern>
          </defs>

          {/* Grid background */}
          <rect width={viewBoxSize} height={viewBoxSize} fill="url(#fieldGrid)" />

          {/* Concentric distance range rings (4m, 8m) */}
          <circle
            cx={viewBoxSize / 2}
            cy={viewBoxSize / 2}
            r={viewBoxSize * 0.25}
            fill="none"
            stroke="#273A2E"
            strokeDasharray="3 3"
            strokeWidth="1"
          />
          <circle
            cx={viewBoxSize / 2}
            cy={viewBoxSize / 2}
            r={viewBoxSize * 0.45}
            fill="none"
            stroke="#273A2E"
            strokeDasharray="4 4"
            strokeWidth="1"
          />

          {/* Origin Axes */}
          <line
            x1={viewBoxSize / 2}
            y1={10}
            x2={viewBoxSize / 2}
            y2={viewBoxSize - 10}
            stroke="#273A2E"
            strokeWidth="1"
          />
          <line
            x1={10}
            y1={viewBoxSize / 2}
            x2={viewBoxSize - 10}
            y2={viewBoxSize / 2}
            stroke="#273A2E"
            strokeWidth="1"
          />

          {/* Origin Marker */}
          <circle cx={viewBoxSize / 2} cy={viewBoxSize / 2} r="3" fill="#6FBF8B" opacity="0.4" />
          <text
            x={viewBoxSize / 2 + 5}
            y={viewBoxSize / 2 - 5}
            fill="#9CAE9F"
            fontSize="9"
            fontFamily="'Space Grotesk', monospace"
          >
            (0,0)
          </text>

          {/* Dead-reckoned Trajectory Path */}
          {pathD && (
            <path
              d={pathD}
              fill="none"
              stroke="#E3A23C"
              strokeWidth="2"
              strokeOpacity="0.75"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Historical Waypoint Dots */}
          {trackHistory.slice(-20).map((pt, idx) => {
            const { svgX, svgY } = toSvgCoords(pt.x, pt.y);
            return (
              <circle
                key={idx}
                cx={svgX}
                cy={svgY}
                r="1.5"
                fill="#E3A23C"
                opacity={0.3 + (idx / 20) * 0.6}
              />
            );
          })}

          {/* Rover Marker Group: 4-Wheel Rocker Chassis Representation */}
          <g
            transform={`translate(${currentRoverPos.svgX}, ${currentRoverPos.svgY}) rotate(${telemetry.heading_deg})`}
            className="transition-transform duration-100 ease-linear"
          >
            {/* Chassis Body */}
            <rect
              x="-9"
              y="-12"
              width="18"
              height="24"
              rx="3"
              fill="#1C2920"
              stroke="#6FBF8B"
              strokeWidth="2"
            />

            {/* 4 Independent Wheels (rocker chassis) */}
            <rect x="-13" y="-12" width="3.5" height="7" rx="1" fill="#E3A23C" /> {/* FL */}
            <rect x="9.5" y="-12" width="3.5" height="7" rx="1" fill="#E3A23C" /> {/* FR */}
            <rect x="-13" y="5" width="3.5" height="7" rx="1" fill="#E3A23C" />   {/* RL */}
            <rect x="9.5" y="5" width="3.5" height="7" rx="1" fill="#E3A23C" />    {/* RR */}

            {/* Heading pointer triangle */}
            <polygon points="0,-16 -4,-12 4,-12" fill="#6FBF8B" />
          </g>
        </svg>

        {/* Compass Heading Rose in corner */}
        <div className="absolute top-2.5 right-2.5 bg-panel/80 backdrop-blur-sm border border-panelBorder px-2 py-1 rounded flex items-center gap-1.5 text-[10px] font-mono text-textMuted pointer-events-none">
          <Navigation
            className="w-3 h-3 text-accentAmber"
            style={{ transform: `rotate(${telemetry.heading_deg}deg)` }}
          />
          <span>{telemetry.heading_deg.toFixed(0)}°</span>
        </div>

        {/* Legend / Range Scale in corner */}
        <div className="absolute bottom-2.5 left-2.5 bg-panel/80 backdrop-blur-sm border border-panelBorder px-2.5 py-1 rounded text-[10px] font-mono text-textMuted flex items-center gap-2 pointer-events-none">
          <div className="w-8 h-0.5 bg-textMuted" />
          <span>2.0m SCALE</span>
        </div>
      </div>
    </div>
  );
};
