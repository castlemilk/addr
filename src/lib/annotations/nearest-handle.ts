/** Neighbouring points can be closer together than the touch targets around
 * them. Resolve only the overlapping targets, in screen space, on press. */
export function nearestHandle({ currentTarget, clientX, clientY }: {
  currentTarget: HTMLElement | SVGElement;
  clientX: number;
  clientY: number;
}) {
  let nearest = currentTarget;
  let distance = Infinity;
  for (const element of currentTarget.ownerDocument.elementsFromPoint(clientX, clientY)) {
    const handle = element.closest<HTMLElement | SVGElement>("[data-point-index]");
    if (!handle || handle.parentElement !== currentTarget.parentElement) continue;
    const bounds = handle.getBoundingClientRect();
    const d = Math.hypot(clientX - bounds.left - bounds.width / 2, clientY - bounds.top - bounds.height / 2);
    if (d < distance) {
      nearest = handle;
      distance = d;
    }
  }
  return { handle: nearest, index: Number(nearest.dataset.pointIndex) };
}
