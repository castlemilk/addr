// The list under a search box opens downwards. On a phone the menu bar and the keyboard take the bottom of the window,
// so a box that stands low moves up to the top of it and takes its list with it.
const LIST=340,BAR=65,GAP=12;

export function makeRoomBelow(box:HTMLElement|null|undefined) {
  if (!box || !window.matchMedia("(max-width:760px)").matches) return;
  const {top,bottom}=box.getBoundingClientRect();
  if (top>GAP && window.innerHeight-BAR-bottom<LIST) window.scrollBy(0,top-GAP);
}
