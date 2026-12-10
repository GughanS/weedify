"use client";

import React, { useState } from "react";
import { AdaptationEventItem, SprayDecisionItem } from "@/types/mission";
import { History, Crosshair } from "lucide-react";

interface MissionLogsProps {
  adaptationEvents: AdaptationEventItem[];
  sprayDecisions: SprayDecisionItem[];
}

export const MissionLogs: React.FC<MissionLogsProps> = ({
  adaptationEvents,
  sprayDecisions,
}) => {
  const [activeTab, setActiveTab] = useState<"adaptation" | "spray">("adaptation");

  return (
    <div className="bg-panel border border-panelBorder rounded flex flex-col p-3.5 min-h-[260px]">
      {/* Tab Switcher Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-panelBorder pb-2.5 mb-3">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setActiveTab("adaptation")}
            className={`font-heading text-xs font-semibold uppercase tracking-wider flex items-center gap-1.5 pb-1 border-b-2 transition-colors ${
              activeTab === "adaptation"
                ? "border-accentAmber text-textWarm"
                : "border-transparent text-textMuted hover:text-textWarm"
            }`}
          >
            <History className="w-3.5 h-3.5 text-accentAmber" />
            Adaptation Events ({adaptationEvents.length})
          </button>

          <button
            onClick={() => setActiveTab("spray")}
            className={`font-heading text-xs font-semibold uppercase tracking-wider flex items-center gap-1.5 pb-1 border-b-2 transition-colors ml-4 ${
              activeTab === "spray"
                ? "border-accentAmber text-textWarm"
                : "border-transparent text-textMuted hover:text-textWarm"
            }`}
          >
            <Crosshair className="w-3.5 h-3.5 text-signalGreen" />
            Simulated Spray Audit Log ({sprayDecisions.length})
          </button>
        </div>
      </div>

      {/* Log Feed Table Container */}
      <div className="flex-1 overflow-y-auto max-h-[260px] text-xs font-mono pr-1">
        {activeTab === "adaptation" ? (
          /* Adaptation History */
          adaptationEvents.length > 0 ? (
            <div className="flex flex-col gap-1.5">
              {adaptationEvents.map((event) => {
                const dateStr = new Date(event.timestamp * 1000).toLocaleTimeString();
                return (
                  <div
                    key={event.id}
                    className="bg-bgDeep border border-panelBorder/70 rounded p-2.5 flex flex-wrap items-center justify-between gap-2 hover:border-panelBorder transition-colors"
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="text-textMuted text-[10px]">{dateStr}</span>
                      <strong className="text-textWarm font-semibold">{event.class_name}</strong>
                    </div>

                    <div className="flex items-center gap-3 text-[11px]">
                      {/* Update Path Badge */}
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase ${
                          event.update_path === "fast_prototype"
                            ? "bg-signalGreen/20 text-signalGreen border border-signalGreen/40"
                            : event.update_path === "slow_injection"
                            ? "bg-accentAmber/20 text-accentAmber border border-accentAmber/40"
                            : "bg-alertClay/20 text-alertClay border border-alertClay/40"
                        }`}
                      >
                        {event.update_path.replace("_", " ")}
                      </span>

                      <span className="text-textMuted">
                        LATENCY: <strong className="text-textWarm">{event.latency_ms.toFixed(1)}ms</strong>
                      </span>

                      <span className="text-textMuted">
                        CONFIRMED: <strong className="text-textWarm">#{event.confirmation_count_at_trigger}</strong>
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="h-28 flex items-center justify-center text-textMuted text-xs font-mono">
              Awaiting operator adaptation confirmations...
            </div>
          )
        ) : (
          /* Simulated Spray Decisions Log */
          sprayDecisions.length > 0 ? (
            <div className="flex flex-col gap-1.5">
              {sprayDecisions.map((decision) => {
                const dateStr = new Date(decision.timestamp * 1000).toLocaleTimeString();
                const isSpray = decision.decision === "spray";
                return (
                  <div
                    key={decision.id}
                    className="bg-bgDeep border border-panelBorder/70 rounded p-2.5 flex flex-wrap items-center justify-between gap-2 hover:border-panelBorder transition-colors"
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="text-textMuted text-[10px]">{dateStr}</span>
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase ${
                          isSpray
                            ? "bg-signalGreen/20 text-signalGreen border border-signalGreen/40"
                            : "bg-bgDeep text-textMuted border border-panelBorder"
                        }`}
                      >
                        {isSpray ? "SIMULATED SPRAY" : "IGNORED"}
                      </span>
                      <span className="text-textMuted text-[10px]">
                        POS: ({decision.pos_x.toFixed(1)}m, {decision.pos_y.toFixed(1)}m)
                      </span>
                    </div>

                    <div className="flex items-center gap-3 text-[11px]">
                      <span className="text-textMuted">
                        CONF: <strong className="text-textWarm">{(decision.confidence_at_decision * 100).toFixed(0)}%</strong>
                      </span>
                      <span className="text-textMuted text-[10px]">
                        TERRAIN: <span className="text-textWarm uppercase">{decision.terrain_gate_state}</span>
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="h-28 flex items-center justify-center text-textMuted text-xs font-mono">
              No simulated spray decisions logged yet.
            </div>
          )
        )}
      </div>
    </div>
  );
};
