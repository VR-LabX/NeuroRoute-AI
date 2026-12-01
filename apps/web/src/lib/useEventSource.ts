import { useEffect, useRef, useCallback } from "react";
import { subscribeToEvents } from "./api";
import type { RunEvent } from "@/types";

export function useEventSource(
  runId: string | null,
  onEvent: (event: RunEvent) => void,
  onClose?: () => void
) {
  const onEventRef = useRef(onEvent);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onEventRef.current = onEvent;
    onCloseRef.current = onClose;
  }, [onEvent, onClose]);

  useEffect(() => {
    if (!runId) return;

    const cleanup = subscribeToEvents(runId, (e) => onEventRef.current(e), () =>
      onCloseRef.current?.()
    );
    return cleanup;
  }, [runId]);
}
