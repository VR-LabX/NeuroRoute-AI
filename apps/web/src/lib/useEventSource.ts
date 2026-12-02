import { useEffect, useRef } from "react";
import { subscribeToEvents } from "./api";
import type { RunEvent } from "@/types";

export function useEventSource(
  runId: string | null,
  onEvent: (event: RunEvent) => void,
  onClose?: () => void,
  onOpen?: () => void,
  reconnectKey = 0
) {
  const onEventRef = useRef(onEvent);
  const onCloseRef = useRef(onClose);
  const onOpenRef = useRef(onOpen);

  useEffect(() => {
    onEventRef.current = onEvent;
    onCloseRef.current = onClose;
    onOpenRef.current = onOpen;
  }, [onEvent, onClose, onOpen]);

  useEffect(() => {
    if (!runId) return;

    const cleanup = subscribeToEvents(
      runId,
      (e) => onEventRef.current(e),
      () => onCloseRef.current?.(),
      () => onOpenRef.current?.()
    );
    return cleanup;
  }, [runId, reconnectKey]);
}
