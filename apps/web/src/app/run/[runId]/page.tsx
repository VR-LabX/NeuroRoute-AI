import { getRun } from "@/lib/api";
import RunView from "@/components/RunView";
import type { Run } from "@/types";

export const dynamic = "force-dynamic";

export default async function RunPage({
  params,
}: {
  params: Promise<{ runId: string }>;
}) {
  const { runId } = await params;
  let run: Run | null = null;
  try {
    run = await getRun(runId);
  } catch {
    run = null;
  }
  return <RunView runId={runId} initialRun={run} />;
}
