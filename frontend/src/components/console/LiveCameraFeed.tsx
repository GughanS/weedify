"use client";

import React from "react";
import { DetectionItem, NovelCandidate } from "@/types/mission";
import { Camera, Crosshair, Sparkles } from "lucide-react";

interface LiveCameraFeedProps {
  detections: DetectionItem[];
  activeCandidate: NovelCandidate | null;
  onSimulateCandidateTrigger?: () => void;
  terrainGateSuppressed: boolean;
}

export const LiveCameraFeed: React.FC<LiveCameraFeedProps> = ({
  detections,
  activeCandidate,
  onSimulateCandidateTrigger,
  terrainGateSuppressed,
}) => {
  return (
    <div className="bg-panel border border-panelBorder rounded flex flex-col p-3.5 min-h-[420px] relative select-none overflow-hidden">
      {/* Viewport Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-panelBorder pb-2.5 mb-3">
        <div className="flex items-center gap-2">
          <Camera className="w-3.5 h-3.5 text-accentAmber" />
          <span className="font-heading text-xs font-semibold tracking-wider text-textMuted uppercase">
            Optical Sensor Stream
          </span>
          <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-bgDeep text-textMuted border border-panelBorder">
            RGB 640x480
          </span>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono">
          {terrainGateSuppressed && (
            <span className="text-[10px] text-alertClay border border-alertClay/40 bg-alertClay/10 px-1.5 py-0.5 rounded">
              GATE SUPPRESSED
            </span>
          )}
          <span className="text-[11px] text-signalGreen">30 FPS</span>
        </div>
      </div>

      {/* Optical Viewport Canvas Area */}
      <div className="flex-1 bg-bgDeep border border-panelBorder/70 rounded relative overflow-hidden flex flex-col items-center justify-center min-h-[300px]">
        {/* Subtle Farmland / Ground Texture Simulation */}
        <div className="absolute inset-0 bg-[radial-gradient(#273A2E_1.5px,transparent_1.5px)] [background-size:20px_20px] opacity-40 pointer-events-none" />

        {/* Optical Crosshair Reticle in center */}
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none opacity-20">
          <Crosshair className="w-20 h-20 text-accentAmber stroke-1" />
        </div>

        {/* Scanline indicator line */}
        <div className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-transparent via-signalGreen/40 to-transparent pointer-events-none animate-pulse" />

        {/* Overlaid Detection Boxes */}
        <div className="absolute inset-0 p-4 pointer-events-none">
          {detections.slice(0, 6).map((det) => {
            const leftPct = `${Math.max(5, Math.min(85, det.bbox_x * 100))}%`;
            const topPct = `${Math.max(8, Math.min(80, det.bbox_y * 100))}%`;
            const widthPct = `${Math.max(12, Math.min(45, det.bbox_w * 100))}%`;
            const heightPct = `${Math.max(12, Math.min(45, det.bbox_h * 100))}%`;
            const opacity = Math.max(0.4, det.confidence);

            const isNovel = det.class_label.includes("novel") || det.class_label === "unknown";

            return (
              <div
                key={det.id}
                style={{
                  left: leftPct,
                  top: topPct,
                  width: widthPct,
                  height: heightPct,
                  opacity,
                }}
                className={`absolute border transition-opacity duration-300 rounded-sm pointer-events-auto ${
                  isNovel
                    ? "border-accentAmber bg-accentAmber/10 shadow-[0_0_12px_rgba(227,162,60,0.2)]"
                    : "border-signalGreen bg-signalGreen/10"
                }`}
              >
                {/* Detection Label Badge */}
                <div
                  className={`absolute -top-5 left-0 px-1.5 py-0.5 text-[10px] font-mono font-medium rounded-t flex items-center gap-1 ${
                    isNovel ? "bg-accentAmber text-bgDeep" : "bg-signalGreen text-bgDeep"
                  }`}
                >
                  <span>{det.class_label}</span>
                  <span className="opacity-80">{(det.confidence * 100).toFixed(0)}%</span>
                </div>
              </div>
            );
          })}

          {/* Active Novel Candidate Highlight if present */}
          {activeCandidate && (
            <div
              style={{
                left: `${activeCandidate.bbox[0] * 100}%`,
                top: `${activeCandidate.bbox[1] * 100}%`,
                width: `${activeCandidate.bbox[2] * 100}%`,
                height: `${activeCandidate.bbox[3] * 100}%`,
              }}
              className="absolute border-2 border-accentAmber bg-accentAmber/15 rounded-sm shadow-[0_0_15px_rgba(227,162,60,0.4)] pointer-events-auto"
            >
              <div className="absolute -top-6 left-0 px-2 py-0.5 text-[10px] font-mono font-bold bg-accentAmber text-bgDeep rounded-t flex items-center gap-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-alertClay animate-ping" />
                CANDIDATE: {activeCandidate.candidate_label}
              </div>
            </div>
          )}
        </div>

        {/* Viewport Overlay HUD metadata (bottom) */}
        <div className="absolute bottom-2 inset-x-3 flex items-center justify-between text-[10px] font-mono text-textMuted bg-panel/80 px-2.5 py-1 rounded border border-panelBorder/40 backdrop-blur-sm pointer-events-none">
          <div className="flex items-center gap-2">
            <span>DETECTIONS: {detections.length}</span>
            <span>&middot;</span>
            <span>INT8 YOLOv8n</span>
          </div>
          <div className="flex items-center gap-2">
            <span>CLIP ViT-B/16 DISTILLED</span>
          </div>
        </div>

        {/* Interactive trigger button for testing demonstration */}
        {onSimulateCandidateTrigger && !activeCandidate && (
          <button
            onClick={onSimulateCandidateTrigger}
            className="absolute top-3 right-3 text-[11px] font-mono bg-panel/90 hover:bg-panel border border-panelBorder hover:border-accentAmber text-textMuted hover:text-accentAmber px-2 py-1 rounded transition-colors flex items-center gap-1.5 shadow-sm"
          >
            <Sparkles className="w-3 h-3 text-accentAmber" />
            Simulate Novel Weed
          </button>
        )}
      </div>
    </div>
  );
};
