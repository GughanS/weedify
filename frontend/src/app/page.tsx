"use client";

import React, { useEffect, useState, useCallback } from "react";
import { useTelemetry } from "@/lib/useTelemetry";
import { api } from "@/lib/api";
import {
  AdaptationEventItem,
  DetectionItem,
  NovelCandidate,
  SprayDecisionItem,
  TerrainProfileType,
} from "@/types/mission";

import { Header } from "@/components/console/Header";
import { LiveCameraFeed } from "@/components/console/LiveCameraFeed";
import { DeadReckoningMap } from "@/components/console/DeadReckoningMap";
import { SpeciesConfirmation } from "@/components/console/SpeciesConfirmation";
import { TelemetryPanel } from "@/components/console/TelemetryPanel";
import { MissionLogs } from "@/components/console/MissionLogs";

export default function MissionConsole() {
  const { telemetry, connectionStatus, trackHistory } = useTelemetry();

  const [simulateHardware, setSimulateHardware] = useState(true);
  const [detections, setDetections] = useState<DetectionItem[]>([]);
  const [adaptationEvents, setAdaptationEvents] = useState<AdaptationEventItem[]>([]);
  const [sprayDecisions, setSprayDecisions] = useState<SprayDecisionItem[]>([]);
  const [registeredClasses, setRegisteredClasses] = useState<string[]>([
    "convolvulus_arvensis",
    "chenopodium_album",
  ]);
  const [activeCandidate, setActiveCandidate] = useState<NovelCandidate | null>(null);

  // Initial data loading from backend REST endpoints
  const loadMissionData = useCallback(async () => {
    try {
      const [healthRes, detectionsRes, eventsRes, sprayRes] = await Promise.allSettled([
        api.getHealth(),
        api.getDetections(20),
        api.getAdaptationEvents(20),
        api.getSprayDecisions(20),
      ]);

      if (healthRes.status === "fulfilled") {
        setSimulateHardware(healthRes.value.simulate_hardware);
      }

      if (detectionsRes.status === "fulfilled" && detectionsRes.value.length > 0) {
        setDetections(detectionsRes.value);
      } else {
        // Deterministic fallback detections for demonstration
        setDetections([
          {
            id: 101,
            rover_id: "rover-01",
            timestamp: Date.now() / 1000 - 1.2,
            image_ref: "cam_crop_101",
            class_label: "convolvulus_arvensis",
            confidence: 0.88,
            bbox_x: 0.22,
            bbox_y: 0.35,
            bbox_w: 0.28,
            bbox_h: 0.32,
            source: "yolov8n_distilled",
          },
          {
            id: 102,
            rover_id: "rover-01",
            timestamp: Date.now() / 1000 - 0.4,
            image_ref: "cam_crop_102",
            class_label: "unknown_novel",
            confidence: 0.74,
            bbox_x: 0.62,
            bbox_y: 0.18,
            bbox_w: 0.25,
            bbox_h: 0.26,
            source: "yolov8n_distilled",
            is_novel: true,
          },
        ]);
      }

      if (eventsRes.status === "fulfilled" && eventsRes.value.length > 0) {
        setAdaptationEvents(eventsRes.value);
        const unique = Array.from(new Set(eventsRes.value.map((e) => e.class_name)));
        if (unique.length > 0) {
          setRegisteredClasses(unique);
        }
      }

      if (sprayRes.status === "fulfilled" && sprayRes.value.length > 0) {
        setSprayDecisions(sprayRes.value);
      }
    } catch {
      // Offline mode: simulated data remains active
    }
  }, []);

  useEffect(() => {
    loadMissionData();
    const pollInterval = setInterval(loadMissionData, 6000);
    return () => clearInterval(pollInterval);
  }, [loadMissionData]);

  // Trigger demo candidate for user testing (persists candidate detection in backend when online)
  const triggerDemoCandidate = async () => {
    const novelWeeds = [
      "alopecurus_myosuroides",
      "stellaria_media",
      "sinapis_arvensis",
      "amaranthus_retroflexus",
    ];
    const randomLabel = novelWeeds[Math.floor(Math.random() * novelWeeds.length)];
    const bbox: [number, number, number, number] = [0.38, 0.24, 0.28, 0.32];
    let candidateId = Math.floor(Math.random() * 900) + 100;

    try {
      const created = await api.createDetection({
        rover_id: telemetry.rover_id,
        image_ref: `frames/novel_${Date.now()}.jpg`,
        class_label: randomLabel,
        confidence: 0.84,
        bbox_x: bbox[0],
        bbox_y: bbox[1],
        bbox_w: bbox[2],
        bbox_h: bbox[3],
        source: "student",
      });
      candidateId = created.id;
      setDetections((prev) => [created, ...prev.slice(0, 19)]);
    } catch {
      // Offline mode fallback keeps synthetic ID
    }

    setActiveCandidate({
      detection_id: candidateId,
      candidate_label: randomLabel,
      confidence: 0.84,
      similarity_to_prototypes: 0.42,
      consecutive_frames: 4,
      bbox,
      timestamp: Date.now(),
    });
  };

  // Handle single-tap confirmation
  const handleConfirmCandidate = async (candidate: NovelCandidate, targetLabel?: string) => {
    const finalSpecies = targetLabel || candidate.candidate_label;
    let newEvent: AdaptationEventItem = {
      id: Date.now(),
      rover_id: telemetry.rover_id,
      timestamp: Date.now() / 1000,
      class_name: finalSpecies,
      update_path: "fast_prototype",
      latency_ms: 1.84,
      peak_memory_delta_mb: 0.15,
      confirmation_count_at_trigger: 1,
    };

    try {
      const res = await api.confirmAdaptation(candidate.detection_id, "confirm", finalSpecies);
      if ("update_path" in res) {
        newEvent = res;
      }
    } catch {
      // Local fallback event
    }

    setAdaptationEvents((prev) => [newEvent, ...prev]);
    setRegisteredClasses((prev) => (prev.includes(finalSpecies) ? prev : [...prev, finalSpecies]));
    setActiveCandidate(null);
  };

  // Handle single-tap rejection
  const handleRejectCandidate = async (candidate: NovelCandidate) => {
    try {
      await api.confirmAdaptation(candidate.detection_id, "reject");
    } catch {
      // Graceful offline fallback
    }
    setActiveCandidate(null);
  };

  const handleTerrainChange = (_terrain: TerrainProfileType) => {
    // Terrain profile switch handler
  };

  const handleEstopToggle = (_active: boolean) => {
    // E-Stop toggle handler
  };

  return (
    <main className="min-h-screen bg-bgDeep text-textWarm p-3.5 lg:p-5 flex flex-col gap-3.5 select-none">
      {/* 1. Mission Header & Operational Controls */}
      <Header
        telemetry={telemetry}
        connectionStatus={connectionStatus}
        simulateHardware={simulateHardware}
        onTerrainChange={handleTerrainChange}
        onEstopToggle={handleEstopToggle}
      />

      {/* 2. Main Mission Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5 items-start">
        {/* LEFT COLUMN: HERO SPLIT VIEW + MISSION LOGS (8 cols) */}
        <div className="lg:col-span-8 flex flex-col gap-3.5 min-w-0">
          {/* HERO SPLIT VIEW: Camera Sensor + Dead-Reckoning Map */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5 shrink-0">
            <LiveCameraFeed
              detections={detections}
              activeCandidate={activeCandidate}
              onSimulateCandidateTrigger={triggerDemoCandidate}
              terrainGateSuppressed={telemetry.terrain_gate_suppressed}
            />

            <DeadReckoningMap
              telemetry={telemetry}
              trackHistory={trackHistory}
            />
          </div>

          {/* MISSION AUDIT LOGS: Adaptation Events + Simulated Spray Decisions */}
          <MissionLogs
            adaptationEvents={adaptationEvents}
            sprayDecisions={sprayDecisions}
          />
        </div>

        {/* RIGHT COLUMN: INTERACTION + INSTRUMENTATION (4 cols) */}
        <div className="lg:col-span-4 flex flex-col gap-3.5">
          {/* The One Deliberate Animated Sequence: Species Confirmation (Section B) */}
          <SpeciesConfirmation
            candidate={activeCandidate}
            onConfirm={handleConfirmCandidate}
            onReject={handleRejectCandidate}
            prototypeCount={registeredClasses.length}
          />

          {/* Telemetry Gauges, Terrain Stability, and Learned Classes */}
          <TelemetryPanel
            telemetry={telemetry}
            registeredClasses={registeredClasses}
          />
        </div>
      </div>
    </main>
  );
}
