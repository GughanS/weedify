"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { TelemetryData } from "@/types/mission";

const WS_URL = process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000/api/telemetry/live";

export interface PositionPoint {
  x: number;
  y: number;
  heading: number;
  timestamp: number;
}

export function useTelemetry() {
  const [telemetry, setTelemetry] = useState<TelemetryData>({
    rover_id: "rover-01",
    timestamp: Date.now() / 1000,
    pos_x: 0,
    pos_y: 0,
    heading_deg: 0,
    pitch_deg: 0,
    roll_deg: 0,
    wheel_slip_pct: 0,
    terrain_profile: "flat",
    terrain_gate_suppressed: false,
    suppression_reason: null,
    estop_active: false,
    battery_pct: 94,
    wheel_speeds: {
      commanded: { fl: 0.8, fr: 0.8, rl: 0.8, rr: 0.8 },
      observed: { fl: 0.79, fr: 0.8, rl: 0.79, rr: 0.8 },
    },
  });

  const [connectionStatus, setConnectionStatus] = useState<"connected" | "connecting" | "offline">("connecting");
  const [trackHistory, setTrackHistory] = useState<PositionPoint[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<NodeJS.Timeout | null>(null);
  const simStepRef = useRef(0);

  // Simulated fallback generator when disconnected so console is fully inspectable offline
  const runSimulatedTick = useCallback(() => {
    simStepRef.current += 1;
    const step = simStepRef.current;
    const radius = 6.0;
    const speed = 0.05;
    const angle = step * speed;

    const x = Number((Math.cos(angle) * radius).toFixed(2));
    const y = Number((Math.sin(angle) * (radius * 0.7)).toFixed(2));
    const heading = (Math.atan2(Math.cos(angle) * 0.7, -Math.sin(angle)) * (180 / Math.PI) + 360) % 360;

    const pitch = Number((Math.sin(step * 0.1) * 3.5).toFixed(1));
    const roll = Number((Math.cos(step * 0.15) * 2.8).toFixed(1));
    const slip = Number((4.0 + Math.sin(step * 0.2) * 3.0).toFixed(1));

    setTelemetry((prev) => {
      const updated: TelemetryData = {
        ...prev,
        timestamp: Date.now() / 1000,
        pos_x: x,
        pos_y: y,
        heading_deg: Number(heading.toFixed(1)),
        pitch_deg: pitch,
        roll_deg: roll,
        wheel_slip_pct: slip,
        terrain_gate_suppressed: Math.abs(pitch) > 15 || slip > 25,
        suppression_reason: slip > 25 ? "high_wheel_slip" : null,
      };
      return updated;
    });

    setTrackHistory((prev) => {
      const nextPoint = { x, y, heading, timestamp: Date.now() };
      const slice = prev.length >= 80 ? prev.slice(prev.length - 79) : prev;
      return [...slice, nextPoint];
    });
  }, []);

  useEffect(() => {
    let isMounted = true;
    let fallbackInterval: NodeJS.Timeout | null = null;

    function connect() {
      if (!isMounted) return;
      setConnectionStatus("connecting");

      try {
        const ws = new WebSocket(WS_URL);
        wsRef.current = ws;

        ws.onopen = () => {
          if (!isMounted) return;
          setConnectionStatus("connected");
          if (fallbackInterval) {
            clearInterval(fallbackInterval);
            fallbackInterval = null;
          }
        };

        ws.onmessage = (event) => {
          if (!isMounted) return;
          try {
            const data = JSON.parse(event.data);
            // Handle both MQTT wrapped and raw JSON messages
            const raw = data.payload || data;
            if (raw.pos_x !== undefined && raw.pos_y !== undefined) {
              const payload: TelemetryData = {
                rover_id: raw.rover_id ?? "rover-01",
                timestamp: raw.timestamp ?? Date.now() / 1000,
                pos_x: raw.pos_x,
                pos_y: raw.pos_y,
                heading_deg: raw.heading_deg ?? 0,
                pitch_deg: raw.pitch_deg ?? raw.tilt_deg ?? 0,
                roll_deg: raw.roll_deg ?? 0,
                wheel_slip_pct: raw.wheel_slip_pct ?? 0,
                terrain_profile: raw.terrain_profile ?? "flat",
                terrain_gate_suppressed: Boolean(raw.terrain_gate_suppressed ?? raw.terrain_gate_active),
                suppression_reason: raw.suppression_reason ?? null,
                estop_active: Boolean(raw.estop_active),
                battery_pct: raw.battery_pct ?? 94,
              };
              setTelemetry(payload);
              setTrackHistory((prev) => {
                const pt = {
                  x: payload.pos_x,
                  y: payload.pos_y,
                  heading: payload.heading_deg || 0,
                  timestamp: payload.timestamp * 1000,
                };
                const slice = prev.length >= 80 ? prev.slice(prev.length - 79) : prev;
                return [...slice, pt];
              });
            }
          } catch {
            // Ignore malformed ping frames
          }
        };

        ws.onclose = () => {
          if (!isMounted) return;
          setConnectionStatus("offline");
          // Start simulated fallback ticks while disconnected
          if (!fallbackInterval) {
            fallbackInterval = setInterval(runSimulatedTick, 150);
          }
          // Retry connecting in 3s
          reconnectTimerRef.current = setTimeout(connect, 3000);
        };

        ws.onerror = () => {
          if (!isMounted) return;
          ws.close();
        };
      } catch {
        if (!isMounted) return;
        setConnectionStatus("offline");
        if (!fallbackInterval) {
          fallbackInterval = setInterval(runSimulatedTick, 150);
        }
        reconnectTimerRef.current = setTimeout(connect, 3000);
      }
    }

    connect();

    return () => {
      isMounted = false;
      if (wsRef.current) {
        wsRef.current.close();
      }
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
      }
      if (fallbackInterval) {
        clearInterval(fallbackInterval);
      }
    };
  }, [runSimulatedTick]);

  return {
    telemetry,
    connectionStatus,
    trackHistory,
  };
}
