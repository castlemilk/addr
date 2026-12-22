import { useRef, useState, type KeyboardEvent, type MouseEvent, type PointerEvent } from "react";
import type { Position } from "../../../lib/annotations/model";

type View = {x:number;y:number;scale:number};
type Drag = {pointer:number;start:DOMPoint;view:View};
export function fit(points:Position[],minWidth:number):View {
  let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity;
  for (const [x,y] of points) {
    left=Math.min(left,x);right=Math.max(right,x);
    top=Math.min(top,y);bottom=Math.max(bottom,y);
  }
  const scale = Math.min(280/Math.max(minWidth,right-left),144/Math.max(minWidth*.8,bottom-top));
  return {x:(left+right)/2,y:(top+bottom)/2,scale};
}

export function svgPoint(event:MouseEvent<SVGSVGElement>) {
  const matrix = event.currentTarget.getScreenCTM();
  return matrix && new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse());
}

// Coordinates stay in local metres so zoom, pan and a resize can never change
// an observation. A drag is navigation, even while a drawing tool is active.
export function useCheckViewport(site:View,feature?:View) {
  const [custom,setCustom] = useState<View>();
  const down = useRef<Drag | null>(null);
  const moved = useRef(false);
  const view = custom ?? (feature && feature.scale > 4*site.scale ? feature : site);
  const {x,y,scale} = view;
  const tx = 180-x*scale, ty = 92-y*scale;
  const min = site.scale/3, max = 90;
  const zoom = (factor:number) => setCustom({...view,scale:Math.min(max,Math.max(min,scale*factor))});
  function onPointerDown(e:PointerEvent<SVGSVGElement>) {
    if (!e.isPrimary || e.button!==0) return;
    const start = svgPoint(e);
    moved.current = false;
    if (start) down.current = {start,view,pointer:e.pointerId};
  }
  function onPointerMove(e:PointerEvent<SVGSVGElement>) {
    const drag = down.current;
    if (!drag || e.pointerId!==drag.pointer || !e.buttons) return;
    const point = svgPoint(e);
    if (!point) return;
    const dx = point.x-drag.start.x,dy = point.y-drag.start.y;
    if (!moved.current && Math.hypot(dx,dy)<4) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    moved.current = true;
    setCustom({x:drag.view.x-dx/scale,y:drag.view.y-dy/scale,scale});
  }
  function stop(e:PointerEvent<SVGSVGElement>) {
    if (down.current?.pointer===e.pointerId) down.current = null;
  }
  function onClickCapture(e:MouseEvent<SVGSVGElement>) {
    if (moved.current) {e.stopPropagation();moved.current=false;}
  }
  function onKeyDown(e:KeyboardEvent<SVGSVGElement>) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const step = 30/scale;
    switch (e.key) {
      case "ArrowUp": setCustom({...view,y:y-step});break;
      case "ArrowDown": setCustom({...view,y:y+step});break;
      case "ArrowLeft": setCustom({...view,x:x-step});break;
      case "ArrowRight": setCustom({...view,x:x+step});break;
      case "Home": setCustom(site);break;
      case "+": case "=": zoom(1.5);break;
      case "-": zoom(1/1.5);break;
      default:return;
    }
    e.preventDefault();
  }
  return {tx,ty,scale,atMin:scale<=min,atMax:scale>=max,zoom,fitSite:()=>setCustom(site),focus:()=>setCustom(feature),
    events:{onPointerDown,onPointerMove,onPointerUp:stop,onPointerCancel:stop,onClickCapture,onKeyDown}};
}
