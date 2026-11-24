/**
 * Mission Console Domain Types
 * Strict typing adhering to SPEC.md Section D schemas.
 */

export type TerrainProfileType = "flat" | "rutted" | "muddy";

export type UpdatePathType = "fast_prototype" | "slow_injection" | "tano_fallback";

export type DecisionType = "spray" | "ignore";

export interface WheelSpeeds {
  fl: number;
  fr: number;
  rl: number;
  rr: number;
}

export interface TelemetryData {
  rover_id: string;
  timestamp: number;
  pos_x: number;
  pos_y: number;
  heading_deg: number;
  pitch_deg: number;
  roll_deg: number;
  wheel_slip_pct: number;
  terrain_profile: TerrainProfileType;
  terrain_gate_suppressed: boolean;
  suppression_reason: string | null;
  estop_active: boolean;
  battery_pct: number;
  wheel_speeds?: {
    commanded: WheelSpeeds;
    observed: WheelSpeeds;
  };
}

export interface DetectionItem {
  id: number;
  rover_id: string;
  timestamp: number;
  image_ref: string | null;
  class_label: string;
  confidence: number;
  bbox_x: number;
  bbox_y: number;
  bbox_w: number;
  bbox_h: number;
  source: string;
  is_novel?: boolean;
}

export interface NovelCandidate {
  detection_id: number;
  candidate_label: string;
  confidence: number;
  similarity_to_prototypes: number;
  consecutive_frames: number;
  bbox: [number, number, number, number]; // [x, y, w, h] normalized
  crop_data_url?: string;
  timestamp: number;
}

export interface AdaptationEventItem {
  id: number;
  rover_id: string;
  timestamp: number;
  class_name: string;
  update_path: UpdatePathType;
  latency_ms: number;
  peak_memory_delta_mb: number;
  confirmation_count_at_trigger: number;
}

export interface SprayDecisionItem {
  id: number;
  rover_id: string;
  detection_id: number | null;
  timestamp: number;
  decision: DecisionType;
  confidence_at_decision: number;
  terrain_gate_state: string;
  pos_x: number;
  pos_y: number;
}

export interface ClassPrototypeItem {
  id: number;
  class_name: string;
  confirmed_count: number;
  last_updated_at: string;
}

export interface RoverState {
  id: string;
  name: string;
  status: string;
  current_terrain: TerrainProfileType;
  estop_latched: boolean;
  last_heartbeat: number;
}

export interface SystemHealth {
  status: string;
  simulate_hardware: boolean;
}
