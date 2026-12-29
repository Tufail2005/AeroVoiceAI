import { notFound } from "next/navigation";
import MicEvalRecorder from "@/components/MicEvalRecorder";

export default function DevMicEvalPage() {
  if (process.env.NODE_ENV === "production") {
    notFound();
  }
  return <MicEvalRecorder />;
}
