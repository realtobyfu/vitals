import type { Metadata } from "next";
import { LabView } from "@/components/lab/LabView";

export const metadata: Metadata = {
  title: "Steering Lab — Vitals",
  description:
    "Baseline vs feature-steered generations, side by side, with per-token internals for both.",
};

export default function LabPage() {
  return <LabView />;
}
