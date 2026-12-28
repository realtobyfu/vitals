import { LabView } from "@/components/lab/LabView";
import { pageMetadata } from "@/lib/metadata";

export const metadata = pageMetadata({
  title: "Steering Lab — Vitals",
  description:
    "Baseline vs feature-steered generations, side by side, with per-token internals for both. The examples are authored, not model output.",
  path: "/lab",
});

export default function LabPage() {
  return <LabView />;
}
