"use client";

import React, { useState, useEffect } from "react";
import { motion, AnimatePresence, MotionConfig } from "framer-motion";
import { NovelCandidate } from "@/types/mission";
import { Check, X, Sparkles, Database, Tag } from "lucide-react";

interface SpeciesConfirmationProps {
  candidate: NovelCandidate | null;
  onConfirm: (candidate: NovelCandidate, correctedLabel?: string) => Promise<void>;
  onReject: (candidate: NovelCandidate) => Promise<void>;
  prototypeCount: number;
}

export const SpeciesConfirmation: React.FC<SpeciesConfirmationProps> = ({
  candidate,
  onConfirm,
  onReject,
  prototypeCount,
}) => {
  const [correctedLabel, setCorrectedLabel] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [learnedMessage, setLearnedMessage] = useState<string | null>(null);
  const [isAnimatingToBank, setIsAnimatingToBank] = useState(false);

  useEffect(() => {
    if (candidate) {
      setCorrectedLabel(candidate.candidate_label);
      setLearnedMessage(null);
      setIsAnimatingToBank(false);
    }
  }, [candidate]);

  // Keyboard accessibility: 'Enter' or 'c' to confirm, 'Escape' or 'r' to reject
  useEffect(() => {
    if (!candidate || isSubmitting || learnedMessage) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      // Ignore if user is actively typing in an input
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        if (e.key === "Enter") {
          e.preventDefault();
          handleConfirmClick();
        }
        return;
      }

      if (e.key === "Enter" || e.key.toLowerCase() === "c") {
        e.preventDefault();
        handleConfirmClick();
      } else if (e.key === "Escape" || e.key.toLowerCase() === "r") {
        e.preventDefault();
        handleRejectClick();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [candidate, isSubmitting, learnedMessage, correctedLabel]);

  const handleConfirmClick = async () => {
    if (!candidate || isSubmitting) return;
    setIsSubmitting(true);
    setIsAnimatingToBank(true);

    const targetSpecies = correctedLabel.trim() || candidate.candidate_label;

    try {
      await onConfirm(candidate, targetSpecies);
      setLearnedMessage(`Learned: ${targetSpecies}`);
      setTimeout(() => {
        setLearnedMessage(null);
        setIsAnimatingToBank(false);
      }, 2500);
    } catch {
      setIsAnimatingToBank(false);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleRejectClick = async () => {
    if (!candidate || isSubmitting) return;
    setIsSubmitting(true);
    try {
      await onReject(candidate);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <MotionConfig reducedMotion="user">
    <div className="bg-panel border border-panelBorder rounded p-4 relative flex flex-col gap-3">
      {/* Panel Header */}
      <div className="flex items-center justify-between border-b border-panelBorder pb-2">
        <div className="flex items-center gap-2">
          <Sparkles className="w-3.5 h-3.5 text-accentAmber" />
          <h2 className="font-heading text-xs font-semibold tracking-wider text-textWarm uppercase">
            Field Adaptation Confirmation
          </h2>
        </div>

        {/* Prototype Bank Target Indicator */}
        <div
          id="prototype-bank-indicator"
          className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-bgDeep border border-panelBorder text-xs font-mono"
        >
          <Database className="w-3 h-3 text-signalGreen" />
          <span className="text-textMuted text-[10px]">BANK:</span>
          <span className="text-signalGreen font-bold font-instrumentation">
            {prototypeCount}
          </span>
        </div>
      </div>

      {/* Main Content State */}
      <div className="min-h-[190px] flex flex-col justify-center">
        <AnimatePresence mode="wait">
          {learnedMessage ? (
            /* Specific Learned State Banner (Section B) */
            <motion.div
              key="learned-state"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25, ease: "easeOut" }}
              className="flex flex-col items-center justify-center p-6 bg-bgDeep border border-signalGreen/40 rounded text-center gap-2"
            >
              <div className="w-8 h-8 rounded-full bg-signalGreen/20 border border-signalGreen flex items-center justify-center text-signalGreen mb-1">
                <Check className="w-4 h-4 stroke-[3]" />
              </div>
              <span className="font-heading text-sm font-bold text-signalGreen tracking-wide">
                {learnedMessage}
              </span>
              <p className="text-[11px] text-textMuted font-mono">
                Prototype vector updated &middot; active on next frame
              </p>
            </motion.div>
          ) : candidate ? (
            /* Active Confirmation Flow */
            <motion.div
              key={candidate.detection_id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96 }}
              transition={{ duration: 0.22, ease: "easeInOut" }}
              className="flex flex-col gap-3"
            >
              <div className="flex gap-3 items-start">
                {/* Visual Candidate Crop Patch with Fly-to-Bank animation */}
                <motion.div
                  animate={
                    isAnimatingToBank
                      ? {
                          scale: [1, 0.7, 0.2],
                          y: [0, -40, -100],
                          x: [0, 80, 160],
                          opacity: [1, 0.9, 0],
                        }
                      : {}
                  }
                  transition={{ duration: 0.45, ease: "easeInOut" }}
                  className="w-20 h-20 rounded bg-bgDeep border border-accentAmber/60 flex flex-col items-center justify-center relative overflow-hidden flex-shrink-0"
                >
                  {/* Subtle simulated leaf crop pattern */}
                  <div className="absolute inset-0 bg-[radial-gradient(#E3A23C_1px,transparent_1px)] [background-size:8px_8px] opacity-25" />
                  <Tag className="w-6 h-6 text-accentAmber opacity-70 z-10" />
                  <span className="text-[9px] font-mono text-accentAmber z-10 mt-1">
                    ROI CROP
                  </span>
                </motion.div>

                {/* Candidate Diagnostics */}
                <div className="flex-1 flex flex-col gap-1.5 text-xs font-mono">
                  <div className="flex items-center justify-between">
                    <span className="text-textMuted text-[10px]">UNCERTAINTY GATE:</span>
                    <span className="text-accentAmber font-semibold">NOVEL SPECIES</span>
                  </div>

                  {/* Species Name Input / Quick Label Field */}
                  <div className="flex flex-col gap-1">
                    <label
                      htmlFor="species-label-input"
                      className="text-[10px] text-textMuted flex items-center gap-1"
                    >
                      SPECIES CLASSIFICATION:
                    </label>
                    <input
                      id="species-label-input"
                      type="text"
                      value={correctedLabel}
                      onChange={(e) => setCorrectedLabel(e.target.value)}
                      placeholder="e.g. blackgrass, fat_hen"
                      className="bg-bgDeep border border-panelBorder rounded px-2.5 py-1 text-xs text-textWarm font-mono focus:border-accentAmber focus:outline-none focus:ring-1 focus:ring-accentAmber"
                    />
                  </div>

                  <div className="flex items-center justify-between text-[10px] text-textMuted pt-1">
                    <span>
                      CONF: <strong className="text-textWarm">{(candidate.confidence * 100).toFixed(0)}%</strong>
                    </span>
                    <span>
                      TEMPORAL: <strong className="text-signalGreen">{candidate.consecutive_frames} FRAMES</strong>
                    </span>
                  </div>
                </div>
              </div>

              {/* Action Buttons: Confirm & Reject */}
              <div className="grid grid-cols-2 gap-2 pt-1">
                <button
                  onClick={handleConfirmClick}
                  disabled={isSubmitting}
                  className="flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-accentAmber text-bgDeep font-heading text-xs font-bold tracking-wider hover:bg-accentAmber/90 focus:outline-none focus:ring-2 focus:ring-accentAmber focus:ring-offset-2 focus:ring-offset-bgDeep transition-all"
                  aria-label="Confirm novel species (Enter or C)"
                >
                  <Check className="w-3.5 h-3.5 stroke-[2.5]" />
                  CONFIRM [C]
                </button>

                <button
                  onClick={handleRejectClick}
                  disabled={isSubmitting}
                  className="flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-bgDeep text-textMuted border border-panelBorder font-heading text-xs font-semibold hover:text-textWarm hover:border-alertClay/60 focus:outline-none focus:ring-2 focus:ring-alertClay focus:ring-offset-2 focus:ring-offset-bgDeep transition-all"
                  aria-label="Dismiss candidate (Esc or R)"
                >
                  <X className="w-3.5 h-3.5" />
                  REJECT [R]
                </button>
              </div>
            </motion.div>
          ) : (
            /* Standby State */
            <motion.div
              key="standby-state"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex flex-col items-center justify-center text-center p-4 gap-1.5"
            >
              <span className="text-xs font-mono text-textMuted">GATE STANDBY</span>
              <p className="text-[11px] text-textMuted max-w-[280px] leading-relaxed">
                Candidate regions satisfying novelty (&lt; 0.65 similarity) and consistency (3+ frames) appear here for operator confirmation.
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
    </MotionConfig>
  );
};
