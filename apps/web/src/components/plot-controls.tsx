"use client";

/** The zoom buttons of an interactive plot: real buttons, so a keyboard, a screen reader and a finger can use them. */
export function ZoomControls({
  onIn,
  onOut,
  onReset,
  zoomed,
}: {
  onIn: () => void;
  onOut: () => void;
  onReset: () => void;
  zoomed: boolean;
}) {
  const cls =
    "rounded border border-rule bg-raised px-2.5 py-1 text-sm hover:bg-sunk disabled:opacity-50";
  return (
    <div className="mt-1 flex flex-wrap items-center gap-2" role="group" aria-label="Zoom">
      <button type="button" className={cls} onClick={onIn} aria-label="Zoom in">
        +
      </button>
      <button type="button" className={cls} onClick={onOut} aria-label="Zoom out">
        &minus;
      </button>
      <button type="button" className={cls} onClick={onReset} disabled={!zoomed}>
        Reset
      </button>
      <span className="text-xs text-muted">
        Drag a box to zoom (mouse), arrow keys to move the cursor, + and - to zoom, 0 to reset.
      </span>
    </div>
  );
}
