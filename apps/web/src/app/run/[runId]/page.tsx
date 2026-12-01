export const dynamic = "force-dynamic";

import { getRun } from "@/lib/api";
import RunView from "@/components/RunView";
import type { Run } from "@/types";

export default async function RunPage({
  params,
}: {
  params: Promise<{ runId: string }>;
}) {
  const { runId } = await params;
  const run = await getRun(runId);

  return <RunView runId={runId} initialRun={run} />;
}
