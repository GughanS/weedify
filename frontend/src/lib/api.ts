/**
 * Mission Console Typed API Client
 * Connects to FastAPI backend endpoints specified in SPEC.md Section D.
 */

import {
  AdaptationEventItem,
  ClassPrototypeItem,
  DetectionItem,
  SprayDecisionItem,
  SystemHealth,
  TerrainProfileType,
} from "@/types/mission";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers || {}),
    },
  });

  if (!res.ok) {
    const errorBody = await res.text().catch(() => "");
    throw new Error(`API ${options?.method || "GET"} ${endpoint} failed (${res.status}): ${errorBody}`);
  }

  return res.json() as Promise<T>;
}

export const api = {
  getHealth: async (): Promise<SystemHealth> => {
    return fetchJson<SystemHealth>("/api/health");
  },

  getTerrainState: async (): Promise<{
    tilt_deg: number;
    wheel_slip_pct: number;
    terrain_gate_active: boolean;
    suppression_reason: string | null;
  }> => {
    return fetchJson("/api/rover/terrain-state");
  },

  setRoverCommand: async (
    command: "start" | "pause" | "e_stop" | "resume",
    terrainProfile?: TerrainProfileType,
    reason?: string
  ): Promise<{
    rover_id: string;
    status: string;
    active_profile: string;
    last_command: string;
    timestamp: number;
  }> => {
    return fetchJson("/api/rover/command", {
      method: "POST",
      body: JSON.stringify({
        command,
        terrain_profile: terrainProfile,
        reason,
      }),
    });
  },

  getDetections: async (limit = 30): Promise<DetectionItem[]> => {
    return fetchJson<DetectionItem[]>(`/api/detections?limit=${limit}`);
  },

  createDetection: async (payload: {
    rover_id: string;
    image_ref: string;
    class_label: string;
    confidence: number;
    bbox_x: number;
    bbox_y: number;
    bbox_w: number;
    bbox_h: number;
    source?: "student" | "fast_prototype" | "slow_injection" | "teacher";
  }): Promise<DetectionItem> => {
    return fetchJson<DetectionItem>("/api/detections", {
      method: "POST",
      body: JSON.stringify({ ...payload, source: payload.source ?? "student" }),
    });
  },

  confirmAdaptation: async (
    detectionId: number,
    action: "confirm" | "reject",
    correctedClassLabel?: string
  ): Promise<AdaptationEventItem | { status: string; message: string }> => {
    return fetchJson<AdaptationEventItem | { status: string; message: string }>("/api/adaptation/confirm", {
      method: "POST",
      body: JSON.stringify({
        detection_id: detectionId,
        action,
        corrected_class_label: correctedClassLabel,
      }),
    });
  },

  getAdaptationEvents: async (limit = 20): Promise<AdaptationEventItem[]> => {
    return fetchJson<AdaptationEventItem[]>(`/api/adaptation/events?limit=${limit}`);
  },

  getSprayDecisions: async (limit = 20): Promise<SprayDecisionItem[]> => {
    return fetchJson<SprayDecisionItem[]>(`/api/spray-decisions?limit=${limit}`);
  },

  getClassPrototypes: async (): Promise<ClassPrototypeItem[]> => {
    try {
      return await fetchJson<ClassPrototypeItem[]>("/api/models/current");
    } catch {
      return [];
    }
  },
};
