import { Marker, type Map as PropertyMap } from "maplibre-gl";
import type { Transect } from "@/lib/elevation";

type Point={x:number;y:number};
type Connector={a:Point;b:Point};

function clears(r:DOMRect,{a,b}:Connector) {
  // Allow for the ring beyond the end of the dashed line.
  if (b.x>=r.left-16 && b.x<=r.right+16 && b.y>=r.top-16 && b.y<=r.bottom+16)return false;
  const x=r.left+r.width/2, y=r.top+r.height/2;
  const w=r.width/2+5, h=r.height/2+5;
  const dx=b.x-a.x, dy=b.y-a.y;
  // Separating axes are the screen axes and the normal to the connector.
  return x+w<Math.min(a.x,b.x) || x-w>Math.max(a.x,b.x) ||
    y+h<Math.min(a.y,b.y) || y-h>Math.max(a.y,b.y) ||
    Math.abs(dx*(y-a.y)-dy*(x-a.x))>Math.abs(dx)*h+Math.abs(dy)*w;
}

function apart(a:DOMRect,b:DOMRect) {
  return a.left>=b.right+4 || a.top>=b.bottom+4 || a.right<=b.left-4 || a.bottom<=b.top-4;
}

// Keep a height next to its point. Prefer a free position above or below,
// then a small offset. Never cover a pin label, even on a busy view.
function place(profile:Point,canvas:DOMRect,marker:DOMRect,occupied:DOMRect[],gaps:Connector[],index:number,numberBox?:DOMRect) {
  const {x,y}=profile,{width,height}=marker;
  const w=width/2,h=height/2;
  if(x<canvas.left || x>canvas.right || y<canvas.top || y>canvas.bottom)return;
  const side=index===1 ? -1 : 1;
  const slots:DOMRect[]=[];
  const add=(cx:number,cy:number)=>{
    const left=Math.max(canvas.left+4,Math.min(canvas.right-width-4,cx-w));
    const top=cy-h;
    if(top<canvas.top+4 || top+height>canvas.bottom-4)return;
    const rect=new DOMRect(left,top,width,height);
    if(occupied.every(r=>apart(rect,r)))slots.push(rect);
  };
  for(const offset of [5,18,32]){
    for(const s of [side,-side]){
      const cy=y+s*(h+offset);
      add(x,cy);
      // A short diagonal can fit between a site endpoint and the next
      // caption even when neither side has room for a whole label.
      add(x-w/2,cy);
      add(x+w/2,cy);
      if(offset===5){
        add(x-w-5,cy);
        add(x+w+5,cy);
      }
    }
  }
  slots.sort((a,b)=>Math.hypot(a.x+w-x,a.y+h-y)-Math.hypot(b.x+w-x,b.y+h-y));
  const free=slots.filter(r=>gaps.every(g=>clears(r,g)));
  return free.find(r=>!numberBox || apart(r,numberBox)) ?? free[0] ?? slots[0];
}

export function groundLabels(map:PropertyMap,section:Transect) {
  const container=map.getCanvasContainer();
  const labels=section.ends.map((point,i)=>{
    const anchor=document.createElement("div");
    anchor.className="ground-anchor";
    const label=document.createElement("span");
    label.className="ground-marker";
    label.textContent=(i ? "B " : "A ")+(i ? section.samples.at(-1)! : section.samples[0]).toFixed(1)+" m";
    anchor.append(label);
    const marker=new Marker({element:anchor,subpixelPositioning:true}).setLngLat(point).addTo(map);
    return {point,marker,anchor,label};
  });

  let frame=0;
  const layout=()=>{
    frame=0;
    // Batch DOM reads before positioning either caption. Check the displayed
    // lines, which can change independently of the selected property.
    const canvas=map.getCanvas().getBoundingClientRect();
    const number=container.querySelector<HTMLElement>(".map-selected-number");
    const numberBox=number?.getBoundingClientRect();
    const occupied=Array.from(container.querySelectorAll(
      ".map-pin-distance:not([hidden]),.map-selected,.map-water-end,.map-water-point[aria-current]"),
      node=>node.getBoundingClientRect());
    const lines=Array.from(container.querySelectorAll<SVGPathElement>("[data-map-gap] path:last-child")).flatMap(path=>{
      if(!path.getAttribute("d"))return [];
      const ctm=path.getScreenCTM();
      if(!ctm)return [];
      const at=(d:number)=>path.getPointAtLength(d).matrixTransform(ctm);
      return [{a:at(0),b:at(path.getTotalLength())}];
    });
    const sizes=labels.map(({label})=>label.getBoundingClientRect());
    labels.forEach(({anchor,point,label},i)=>{
      const p=map.project(point);
      const x=canvas.left+p.x,y=canvas.top+p.y;
      const slot=map.getZoom()>=17 && place({x,y},canvas,sizes[i],occupied,lines,i,numberBox);
      anchor.style.visibility=slot ? "visible" : "hidden";
      if(!slot)return;
      occupied.push(slot);
      const dx=slot.left+slot.width/2-x,dy=slot.top+slot.height/2-y;
      label.style.transform=`translate(-50%,-50%) translate(${dx}px,${dy}px)`;
      anchor.style.setProperty("--length",Math.hypot(dx,dy)+"px");
      anchor.style.setProperty("--angle",Math.atan2(dy,dx)+"rad");
    });
    // Prefer both heights on a crowded map. The red pin stays visible and
    // its number can return as soon as the camera has room for it again.
    if(number && numberBox)number.style.visibility=occupied.every(r=>apart(numberBox,r)) ? "" : "hidden";
  };
  const update=()=>{if(!frame)frame=requestAnimationFrame(layout);};
  update();
  map.on("move",update);
  map.on("sourcedata",update);
  map.on("terrain",update);
  map.on("idle",update);
  return ()=>{
    cancelAnimationFrame(frame);
    map.off("move",update);
    map.off("sourcedata",update);
    map.off("terrain",update);
    map.off("idle",update);
    container.querySelector<HTMLElement>(".map-selected-number")?.style.removeProperty("visibility");
    labels.forEach(({marker})=>marker.remove());
  };
}
