"use client";

import { MODES, type Mode } from "@/lib/types";

export default function ModeSwitch({
  value,
  onChange,
}: {
  value: Mode;
  onChange: (mode: Mode) => void;
}) {
  const active = MODES.find((mode) => mode.id === value);
  return (
    <div className="space-y-2">
      <div role="group" aria-label="Retrieval mode" className="flex flex-wrap gap-1.5">
        {MODES.map((mode) => (
          <button
            key={mode.id}
            type="button"
            onClick={() => onChange(mode.id)}
            aria-pressed={mode.id === value}
            className={`rounded-full border px-3 py-1 text-xs transition ${
              mode.id === value
                ? "border-sky-500 bg-sky-500/10 text-sky-200"
                : "border-slate-700 text-slate-400 hover:border-slate-500 hover:text-slate-200"
            }`}
          >
            {mode.label}
          </button>
        ))}
      </div>
      <p className="text-xs text-slate-500">{active?.hint}</p>
    </div>
  );
}
