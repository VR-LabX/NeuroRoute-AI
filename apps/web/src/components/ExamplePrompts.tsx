"use client";

import { useCallback } from "react";

interface ExamplePromptsProps {
  onSelect: (text: string) => void;
}

const EXAMPLES: Array<{ label: string; text: string; hint: string }> = [
  {
    label: "Simple task",
    text: "What is 2 + 2 * 3?",
    hint: "Routes to calculator",
  },
  {
    label: "Document question",
    text: "What does the document say about neurons?",
    hint: "Routes to retrieval + model",
  },
  {
    label: "Multi-step research",
    text: "What is the latest news about AI inference?",
    hint: "Routes to retrieval + model",
  },
];

export default function ExamplePrompts({ onSelect }: ExamplePromptsProps) {
  const handleSelect = useCallback(
    (text: string) => onSelect(text),
    [onSelect]
  );

  return (
    <div className="mt-4 flex flex-wrap gap-2">
      {EXAMPLES.map((ex) => (
        <button
          key={ex.label}
          onClick={() => handleSelect(ex.text)}
          className="flex items-center gap-2 px-3 py-2 text-sm rounded-lg border border-zinc-200 bg-white hover:bg-zinc-50 hover:border-zinc-300 transition-colors"
        >
          <div>
            <div className="font-medium text-zinc-800">{ex.label}</div>
            <div className="text-[10px] text-zinc-500">{ex.hint}</div>
          </div>
        </button>
      ))}
    </div>
  );
}
