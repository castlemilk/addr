import type { Shape } from "../explorer/types";
import type { Shadow } from "./shadow";
import { centre, type Flow, type Surface } from "./runoff";
import { nice } from "../explorer/display";
import { lerp, nearestOnSegment, type XY } from "./geometry";
import { flowArrows, flowThreshold, isCommunity, layers, lineLabel, recordKey, utilityColour, isService, type Layer, type Panel } from "./layers";
import { spaced, type Face, type Landscape, type Projection, type crownModels } from "./scene";
import type { Boundary, GroundInput, RecordLine } from "./types";
import type { PlanArea } from "./planning";

type Context = CanvasRenderingContext2D;
type Project = (p:XY) => XY;
export type PickPath = { record: RecordLine; points: XY[] };
export type Drawing = {
  scene:Landscape; camera:Projection; records:RecordLine[]; hidden:Layer[]; selected?:string;
  panel:Panel; nearby:boolean; roofs:Face[]; crowns:ReturnType<typeof crownModels>;
  footprint:XY[]; sketch?:XY[]; cursor?:XY; invalid:boolean; height:number;
  surface?:Surface; flow?:Flow; contacts:string[]; shadow:Shadow;
  transect?:[XY,XY]; outlet?: XY; report?:boolean;
  ground?:{points:XY[]; shapes:Shape[]; type:GroundInput["type"]; moving?:boolean};
  planning?: { area:PlanArea; focus:number; code:string; boundaries:Boundary[]; line?:string };
};

function path(points: XY[], project: Project, close = true) {
  const p = new Path2D();
  points.forEach((v,i) => {
    const [x,y] = project(v);
    if (!i) p.moveTo(x,y); else p.lineTo(x,y);
  });
  if (close) p.closePath();
  return p;
}
function area(rings: XY[][], project: Project) {
  const p = new Path2D();
  for (const ring of rings) p.addPath(path(ring,project));
  return p;
}
function stroke(c: Context, p: Path2D, colour: string, width: number, dash: number[] = []) {
  c.lineWidth = width;
  c.strokeStyle = colour;
  c.setLineDash(dash);
  c.stroke(p);
  if (dash.length) c.setLineDash([]);
}
function fill(c: Context, p: Path2D, colour: string) {
  c.fillStyle = colour;
  c.fill(p,"evenodd");
}
const identity = (p: XY) => p;
function line(c: Context, a: XY, b: XY, color:string, width=1, dash:number[]=[]) {
  stroke(c,path([a,b],identity,false),color,width,dash);
}
function dot(c: Context, [x,y]:XY, r:number, colour:string, outline = "white", width = 1.5) {
  const p = new Path2D();
  p.arc(x,y,r,0,2*Math.PI);
  fill(c,p,colour);
  stroke(c,p,outline,width);
}
function label(c: Context, [x,y]:XY, text:string, colour:string, offset:XY = [0,-26]) {
  c.save();
  c.font = "600 11px system-ui, sans-serif";
  const w = c.measureText(text).width+18, h = 24;
  const cx = x+offset[0], cy = y+offset[1];
  const p = new Path2D();
  p.roundRect(cx-w/2,cy-h/2,w,h,6);
  if (offset[0] || offset[1]) {
    line(c,[x,y],[cx,cy],colour,1);
    dot(c,[x,y],3,colour);
  }
  c.shadowColor = "#102f3317";
  c.shadowBlur = 8;
  c.shadowOffsetY = 3;
  fill(c,p,"#fffffffa");
  c.shadowColor = "transparent";
  stroke(c,p,"#173f4129",1);
  c.fillStyle = colour;
  c.textBaseline = "middle";
  c.textAlign = "center";
  c.fillText(text,cx,cy+.5);
  c.restore();
}

function plane(c:Context, w:number, h:number, projection:Projection, span:number, centre:XY) {
  const { deck,scale } = projection;
  const step = [1,2,5,10,20,50,100,200].find(v => v*scale>23)??500;
  const visible = Math.hypot(w,h)/scale;
  const length = projection.view==="plan" ? visible : Math.max(span,visible);
  const [x,y] = projection.view==="plan" ? projection.flat([w/2,h/2]) : centre;
  const n = Math.ceil(length/step);
  const lines = new Path2D();
  for (let i=-n;i<=n;i++) {
    const east = Math.round(x/step)*step + i*step, north = Math.round(y/step)*step + i*step;
    lines.moveTo(...deck([east,y-length])); lines.lineTo(...deck([east,y+length]));
    lines.moveTo(...deck([x-length,north])); lines.lineTo(...deck([x+length,north]));
  }
  stroke(c,lines,"#577d7921",.75);
}

// Render the height field as real projected triangles. Interpolated edges
// are clipped to the original outline, independent of the rainfall raster.
function terrain(c:Context, d:Drawing, outline:Path2D) {
  const {scene,camera,hidden} = d;
  const { grid, min, max, interval } = scene;
  fill(c,outline,"#d7e7d4");
  if (!grid) return;
  c.save();
  c.clip(outline,"evenodd");
  const { values,rows,cols } = grid;
  const vertices = values.map((v,i) => v==null ? null : camera.point(centre(grid,i),v));
  const contours = new Path2D(), major = new Path2D();
  const colour = (t:number) => `hsl(${164-87*t} ${26+9*t}% ${62+19*t}%)`;
  function triangle(i:number,j:number,k:number) {
    const a = vertices[i], b = vertices[j], e = vertices[k];
    const za = values[i], zb = values[j], ze = values[k];
    if (!a || !b || !e || za==null || zb==null || ze==null) return;
    const p = path([a,b,e],identity);
    const shade = colour(Math.max(0,Math.min(1,((za+zb+ze)/3-min)/Math.max(max-min,.5))));
    fill(c,p,shade);
    stroke(c,p,shade,.8);
    if (hidden.includes("contours")) return;
    const floor = Math.min(za,zb,ze), top = Math.max(za,zb,ze);
    // An exactly flat minimum is common in the contour-derived DEM. Its
    // edge follows raster steps, not a further measured contour.
    for (let level=Math.ceil(floor/interval)*interval;level<top;level+=interval) {
      if (level<=min+.005 || level>=max-.005) continue;
      const cuts:XY[] = [];
      function edge(u:XY,v:XY,low:number,high:number) {
        if ((low<=level)!==(high<=level)) cuts.push(lerp(u,v,(level-low)/(high-low)));
      }
      edge(a,b,za,zb); edge(b,e,zb,ze); edge(e,a,ze,za);
      if (cuts.length===2) {
        const target = Number.isInteger(level) ? major : contours;
        target.moveTo(...cuts[0]); target.lineTo(...cuts[1]);
      }
    }
  }
  for (let row=0;row<rows-1;row++) for (let col=0;col<cols-1;col++) {
    const i = row*cols+col;
    triangle(i,i+1,i+cols);
    triangle(i+1,i+cols+1,i+cols);
  }
  stroke(c,contours,"#37625073",.9);
  stroke(c,major,"#37625099",1.25);
  c.restore();
}

function land(c:Context, d:Drawing, outline:Path2D, picks:PickPath[]) {
  const { camera,scene,hidden } = d;
  const { point,deck,view } = camera;
  const flat: Project = p => point(p);
  const ground = area(scene.rings,deck);
  c.save();
  c.shadowColor = view==="cut" ? "#203c4325" : "#274c4b42";
  c.shadowOffsetY = view==="plan" ? 5 : 13;
  c.shadowBlur = view==="plan" ? 12 : 30;
  fill(c,ground,view==="cut" ? "#dce9e8" : "#d6e6e0");
  c.restore();
  if (view==="cut") {
    proposal(c,d,true);
    services(c,d,true,picks);
    stroke(c,ground,"#59817f",1.5,[5,4]);
    for (const [ring] of scene.frame.lots) {
      const stride = Math.ceil(ring.length/10);
      ring.forEach((p,i) => {
        if (i%stride===0) line(c,point(p),deck(p),"#496f7188",1,[4,4]);
      });
    }
  }
  if (!hidden.includes("street")) {
    for (const rings of scene.frame.strip) {
      const p = area(rings,flat);
      fill(c,p,"#a7cfa377");
      stroke(c,p,"#66997a99",1,[3,3]);
    }
    for (const rings of scene.frame.paving) {
      const p = area(rings,flat);
      fill(c,p,"#f5f4ea");
      stroke(c,p,"#7b898688",.8);
    }
  }
  if (view!=="plan") {
    const base = scene.min-Math.min(scene.span*.042,2.4);
    const bottom = (p: XY) => point(p,base);
    fill(c,area(scene.rings,bottom),"#82958b");
    for (const ring of scene.rings) for (let i=0;i<ring.length;i++) {
      const a = ring[i], b = ring[(i+1)%ring.length];
      const top = point(a), next = point(b);
      const face = path([top,next,bottom(b),bottom(a)],identity);
      const shade = (a[0]-b[0])*(a[1]-b[1])<0 ? "#819387" : "#9bad9b";
      fill(c,face,shade); stroke(c,face,shade,.65);
      line(c,lerp(top,bottom(a),.74),lerp(next,bottom(b),.74),"#647b7166",1);
    }
  }
  terrain(c,d,outline);
  stroke(c,outline,"#fff",3.8);
  stroke(c,outline,"#24554e",1.6);
}

function planning(c:Context,d:Drawing,outline:Path2D) {
  if (!d.planning) return;
  const {area:plan,focus,boundaries,line:active} = d.planning;
  const {scene,camera,hidden} = d;
  const {point} = camera;
  const draw: Project = p=>point(p);
  const region = (polys:XY[][][])=>area(polys.flat().map(r=>spaced(r)),draw);
  c.save();
  c.clip(outline,"evenodd");
  const fillArea = plan.controls[focus] && !hidden.includes("control") ? region(plan.controls[focus]) : undefined;
  if (fillArea) {
    fill(c,fillArea,"#7862b442");
    stroke(c,fillArea,layers.control.colour,3);
  }
  if (plan.changed && !hidden.includes("setbacks")) {
    const interior = region(plan.remaining);
    const excluded = new Path2D(outline);
    excluded.addPath(interior);
    fill(c,excluded,"#bc784b2b");
    c.save();
    c.clip(excluded,"evenodd");
    const {width,height} = camera.size;
    c.beginPath();
    for (let i=-height;i<width;i+=9) {
      c.moveTo(i,height);
      c.lineTo(i+height,0);
    }
    c.strokeStyle = "#95421560";
    c.lineWidth = 1;
    c.stroke();
    c.restore();
    fill(c,interior,"#00ac7d29");
    stroke(c,interior,"#ffffffcc",3.6);
    stroke(c,interior,layers.setbacks.colour,2,[6,3]);
  }
  c.restore();

  if (!hidden.includes("parcel")) {
    // Fieldnote symbols use the corresponding mapped vertex. The source
    // coordinates use a different datum and never move the site outline.
    const endpoints = new Map<string,XY>();
    for (const edge of boundaries) {
      const pts = edge.geometry.coordinates.map(scene.frame.local);
      if (edge.from) endpoints.set(edge.from.pfi,pts[0]);
      if (edge.to) endpoints.set(edge.to.pfi,pts[pts.length-1]);
      const g = path(spaced(pts,1,false),draw,false);
      stroke(c,g,layers.parcel.colour,1.6,[4,4]);
    }
    const selected = boundaries.find(b=>b.pfi===active);
    if (selected) {
      const pts = selected.geometry.coordinates.map(scene.frame.local);
      const g = path(spaced(pts,1,false),draw,false);
      stroke(c,g,"#fff",6);
      stroke(c,g,layers.parcel.colour,3.6);
    }
    for (const pos of endpoints.values()) dot(c,draw(pos),4.5,layers.parcel.colour);
  }
  if (!hidden.includes("streetEdge")) for (const road of plan.streets) {
    const g = path(spaced(road,1,false),draw,false);
    stroke(c,g,layers.streetEdge.colour,3,[9,4]);
  }
  // Keep small, subpixel intersections locatable at the normal site zoom.
  if (fillArea) stroke(c,fillArea,layers.control.colour,1.5);
}

// Attach names to mapped edges. Reserve room for controls, edit handles and
// other labels in screen space, even when a sliver is less than one pixel wide.
function planningLabels(c:Context,d:Drawing) {
  if (!d.planning || d.panel!=="planning" || d.sketch) return;
  const {area,code,focus,line:active,boundaries} = d.planning;
  const {camera,scene,hidden} = d;
  const {width,height} = camera.size;
  const draw:Project = p=>camera.point(p);
  const occupied = d.footprint.map(p=>({point:draw(p),w:58,h:42}));
  function mark(edge:XY[],text:string,colour:string) {
    if (edge.length<2) return;
    const visible = edge.map(draw).filter(([x,y])=>x>12 && x<width-12 && y>48 && y<height-26);
    if (!visible.length) return;
    const half = Math.min(110,Math.max(30,text.length*3.6+12));
    for (const anchor of visible) {
      const [x,y] = anchor;
      const side = x<width/2?-1:1;
      for (const [dx,dy] of [[side*(half+14),-32],[side*(half+14),28],[0,-34],[0,34],[-side*(half+12),-26]]) {
        const cx = x+dx, cy = y+dy;
        if (cx<half+8 || cx>width-half-8 || cy<74 || cy>height-51 ||
            (cx>width-62-half && cy>height-155) || (cx<44+half && cy<112)) continue;
        if (occupied.some(({point:[u,v],w,h})=>Math.abs(cx-u)<w+half && Math.abs(cy-v)<h+15)) continue;
        label(c,anchor,text,colour,[dx,dy]);
        occupied.push({point:[cx,cy],w:half,h:15});
        return;
      }
    }
  }
  function along(points:XY[]) {
    const samples = spaced(points,1,false);
    const mid = Math.floor(samples.length/2);
    return samples.length ? [samples[mid],...samples] : [];
  }
  const selected = boundaries.find(b=>b.pfi===active);
  if (selected && !hidden.includes("parcel")) {
    mark(along(selected.geometry.coordinates.map(scene.frame.local)),selected.lengthM.toFixed(2)+" m",layers.parcel.colour);
  }
  if (!hidden.includes("control") && area.controls[focus]) {
    const ring = area.controls[focus].flatMap(([outer])=>spaced(outer));
    const score = (p:XY)=>{
      const [x,y] = draw(p);
      return Math.hypot(x-width*.35,y-height*.27);
    };
    mark(ring.sort((p,q)=>score(p)-score(q)),code,layers.control.colour);
  }
  if (width>475 && !hidden.includes("streetEdge")) {
    const roads = new Set<string>();
    for (const [i,edge] of area.streets.entries()) {
      const road = area.roads[i];
      if (!road || roads.has(road)) continue;
      roads.add(road);
      mark(along(edge),nice(road),layers.streetEdge.colour);
    }
  }
}

function shade(c:Context,d:Drawing,outline:Path2D) {
  const {shadow,camera,scene,panel,surface} = d;
  if (!surface || !shadow.mask.length || panel!=="proposal" || d.sketch || d.invalid) return;
  const {grid} = surface;
  c.save();
  c.clip(outline,"evenodd");
  const shape = new Path2D(), overlap = new Path2D(), half = grid.step/2;
  for (const i of shadow.mask) {
    const [x,y] = centre(grid,i);
    const target = shadow.existing && shadow.existing[i]!=="S" ? overlap : shape;
    target.addPath(path([[x-half,y-half],[x+half,y-half],[x+half,y+half],[x-half,y+half]],p=>camera.point(p)));
  }
  const visible = new Path2D();
  visible.rect(0,0,camera.size.width,camera.size.height);
  for (const rings of scene.frame.buildings) visible.addPath(area(rings,p=>camera.point(p)));
  c.clip(visible,"evenodd");
  if (shadow.existing) {
    if (!d.hidden.includes("overlap")) fill(c,overlap,layers.overlap.colour+"ad");
    if (!d.hidden.includes("newShade")) fill(c,shape,layers.newShade.colour+"d9");
  } else fill(c,shape,"#31335478");
  c.restore();
}

function structures(c:Context,d:Drawing) {
  const { camera,scene,hidden,roofs,crowns } = d;
  const { point,view } = camera;
  const ground = (p:XY) => point(p);
  for (const key of ["planning","study","buildings"] as const) {
    if (hidden.includes(key)) continue;
    for (const rings of scene.frame[key]) {
      const p = area(rings.map(r=>spaced(r)),ground);
      fill(c,p,layers[key].colour+(key==="buildings" ? "60":"40"));
      stroke(c,p,layers[key].colour,1.6,key==="study"?[6,3]:[]);
    }
  }
  const faces:Face[] = [];
  if (!hidden.includes("trees")) for (const crown of crowns) {
    if (view==="plan" || !crown.faces.length) {
      const p = area([crown.ring,...crown.holes],ground);
      fill(c,p,"#45856855");
      stroke(c,p,"#3e785a",1,[3,2]);
    } else {
      const {stem} = crown;
      if (stem) line(c,point(stem.centre,stem.base),point(stem.centre,stem.top),"#745b3cc9",Math.max(1,stem.radius*2*camera.scale));
      faces.push(...crown.faces);
    }
  }
  if (!hidden.includes("roof")) faces.push(...roofs);
  const sorted = faces.map(face => ({...face, depth:face.corners.reduce((s,v)=>s+camera.depth(v),0)/face.corners.length}));
  sorted.sort((a,b)=>a.depth-b.depth);
  c.save();
  // Keep the independently sourced building footprint visible through the roof plan.
  if (view==="plan") c.globalAlpha = .52;
  for (const {corners,colour} of sorted) {
    const p = path(corners.map(([x,y,z])=>point([x,y],z)),identity);
    fill(c,p,colour); stroke(c,p,colour,.7);
  }
  c.restore();
}
function water(c:Context,d:Drawing,outline:Path2D) {
  const { surface,flow,camera } = d;
  if (!surface || !flow || d.panel!=="rain") return;
  const { grid,cells } = surface;
  const { point,scale } = camera;
  const cellSize = grid.step*scale;
  const every = Math.max(1,Math.ceil((camera.view==="model"?32:22)/cellSize));
  c.save();
  c.clip(outline,"evenodd");
  if (!d.hidden.includes("surfaceWater")) for (const { i,area } of cells) {
    const [x,y] = centre(grid,i), half = grid.step/2;
    const residual = flow.water[i]/area;
    if (residual>flowThreshold.remaining) {
      const patch = path([[x-half,y-half],[x+half,y-half],[x+half,y+half],[x-half,y+half]],p=>point(p));
      fill(c,patch,`rgba(18,103,181,${Math.min(.82,.16+residual/60)})`);
    }
  }
  if (!d.hidden.includes("flowArrows")) {
    const {arrows,peak}=flowArrows(surface,flow,every);
    const size = Math.min(16,cellSize*every*.72);
    const arrow = new Path2D();
    arrow.moveTo(-size*.45,0); arrow.lineTo(size*.45,0);
    arrow.lineTo(size*.12,-size*.22); arrow.moveTo(size*.45,0); arrow.lineTo(size*.12,size*.22);
    for (const {i,length} of arrows) {
      const p = centre(grid,i), a = point(p);
      const b = point([p[0]+flow.east[i]/length,p[1]+flow.north[i]/length]);
      const angle = Math.atan2(b[1]-a[1],b[0]-a[0]);
      const strength = Math.sqrt(length/peak);
      c.save(); c.translate(...a); c.rotate(angle);
      stroke(c,arrow,"#eeffffc9",2.9+strength);
      stroke(c,arrow,layers.flowArrows.colour,1.2+strength);
      c.restore();
    }
  }
  c.restore();
  if (d.hidden.includes("mainExits")) return;
  const outlets = cells.filter(({i})=>flow.leaving[i]>flowThreshold.exit).sort((a,b)=>flow.leaving[b.i]-flow.leaving[a.i]);
  const placed:XY[] = [];
  for (const {i} of outlets) {
    const p = point(centre(grid,i));
    if (placed.length===5) break;
    if (placed.some(q=>Math.hypot(q[0]-p[0],q[1]-p[1])<31)) continue;
    placed.push(p);
    dot(c,p,3+3*Math.sqrt(flow.leaving[i]/flow.leaving[outlets[0].i]),layers.mainExits.colour);
  }
}

function services(c:Context,d:Drawing,below:boolean,picks:PickPath[]) {
  const { camera,scene,selected,contacts } = d;
  // Keep the inspected record above neighbouring and overlapping routes.
  const focus=selected && d.records.find(r=>recordKey(r)===selected);
  const ordered=focus ? [...d.records.filter(r=>r!==focus),focus] : d.records;
  for (const record of ordered) {
    const key = recordKey(record), active = key===selected, contact = contacts.includes(key);
    const underground = camera.view==="cut" && isService(record);
    if (below!==underground) continue;
    const project = below ? camera.deck : (p: XY) => camera.point(p);
    const community = isCommunity(record);
    const colour = utilityColour(record), outer = record.relation==="nearby";
    for (const raw of scene.frame.paths(record)) {
      const route = below || camera.view==="plan" ? raw : spaced(raw,1,false);
      const points = route.map(project);
      picks.push({record,points});
      const lineWidth = active ? 4.8 : contact ? 4 : community ? 2.6 : outer ? 1.7 : 3;
      c.save();
      c.globalAlpha = active || contact || community ? 1 : outer ? .46 : .95;
      if (points.length===1) {
        if (community) dot(c,points[0],active ? 7 : 5,"white",colour,active ? 4 : 2.5);
        else dot(c,points[0],active ? 7 : 4,colour);
      } else {
        const p = path(points,identity,false);
        const dash = community ? [2,5] : record.group==="easement" ? [7,4] : record.layer.includes("service") ? [4,3] : [];
        if (active) stroke(c,p,colour+"36",13);
        stroke(c,p,"#ffffffdb",lineWidth+2.4,dash);
        stroke(c,p,colour,lineWidth,dash);
        if ((active || !outer) && below) stroke(c,p,"#ffffff7d",1);
      }
      c.restore();
    }
    if (active && camera.crossing) {
      for (const segment of camera.crossing) {
        const points=segment.map(project);
        const trace=path(points,identity,false);
        stroke(c,trace,"white",9);
        stroke(c,trace,colour,6);
        dot(c,points[0],4,"white",colour,2);
        dot(c,points[points.length-1],4,"white",colour,2);
      }
    }
  }
}

function groundPatch(c:Context,d:Drawing) {
  const {camera,ground,sketch,cursor,invalid} = d;
  if (!ground) return;
  const vertices = sketch??ground.points;
  if (!vertices.length) return;
  const project = (p:XY)=>camera.point(p);
  const colour = invalid ? "#ac3022" : "#006553";
  const outline = path(camera.view==="plan" ? vertices : spaced(vertices),project,!sketch);
  if (sketch || ground.moving) {
    if (vertices.length>2) fill(c,outline,invalid ? "#b5332644" : "#00897152");
  } else {
    for (const shape of ground.shapes) {
      const part = area(shape.map(ring=>camera.view==="plan" ? ring : spaced(ring)),project);
      fill(c,part,ground.type==="garden" ? "#4aac5a8a" : "#169e9c75");
      stroke(c,part,colour,1);
    }
  }
  stroke(c,outline,"white",4,[6,4]);
  stroke(c,outline,colour,2,[6,4]);
  if (sketch && cursor) {
    line(c,project(vertices[vertices.length-1]),project(cursor),colour,1.7,[5,3]);
    if (vertices.length>1) line(c,project(cursor),project(vertices[0]),colour,1.2,[4,5]);
  }
  if (camera.view==="plan" && !d.report) vertices.forEach((p,i)=>dot(c,project(p),i===0 && sketch ? 6 : 4,"white",colour,2));
}

function proposal(c:Context,d:Drawing,deck=false) {
  const {camera,scene,footprint,cursor} = d;
  const sketch = d.ground ? undefined : d.sketch;
  const invalid = !d.ground && d.invalid;
  const vertices = sketch??footprint;
  if (!vertices.length) return;
  const ground = deck ? camera.deck : (p:XY)=>camera.point(p);
  const lineColour = invalid ? "#bc3428" : "#9f480b";
  const base = path(vertices,ground,!sketch);
  if (deck) {
    fill(c,base,"#f1a53d55");
    stroke(c,base,lineColour,1.8,[4,4]);
    return;
  }
  if (!sketch && camera.view!=="plan") {
    const level = d.shadow.sun.topAhd ?? Math.max(...vertices.map(scene.height))+d.height;
    const top = (p:XY) => camera.point(p,level);
    vertices.forEach((p,i) => {
      const q = vertices[(i+1)%vertices.length];
      const wall = path([ground(p),ground(q),top(q),top(p)],identity);
      fill(c,wall,"#d6893dac");
      stroke(c,wall,lineColour,.9);
    });
    const roof = path(vertices,top);
    fill(c,roof,"#ffca76f0");
    stroke(c,roof,lineColour,1.7);
  } else {
    if (vertices.length>2) fill(c,base,invalid?"#f89f9177":"#ffb13d70");
    if (!sketch && !invalid && d.planning?.area.changed && !d.hidden.includes("setbacks")) {
      c.save();
      c.clip(base);
      const outside = area(d.planning.area.remaining.flat(),ground);
      outside.rect(0,0,camera.size.width,camera.size.height);
      fill(c,outside,"#b34124a0");
      c.restore();
    }
    stroke(c,base,"#fff",4.5);
    stroke(c,base,lineColour,2);
    if (sketch && cursor) {
      line(c,ground(vertices[vertices.length-1]),ground(cursor),lineColour,1.5,[5,3]);
      if (vertices.length>1) line(c,ground(cursor),ground(vertices[0]),lineColour,1.2,[4,5]);
    }
    if (d.outlet || d.ground || d.report) return;
    vertices.forEach((p,i)=>dot(c,ground(p),i===0 && sketch?6:4.5,"white",lineColour,2));
    if (vertices.length<=8) {
      const placed:XY[] = [];
      const dots = vertices.map(ground);
      for (let i=0;i<vertices.length-(sketch?1:0);i++) {
        const p = vertices[i], q = vertices[(i+1)%vertices.length];
        const length = Math.hypot(q[0]-p[0],q[1]-p[1]);
        if (length*camera.scale<51) continue;
        const mid = ground(lerp(p,q,.5));
        const close = ([x,y]:XY,w:number,h:number)=>Math.abs(x-mid[0])<w && Math.abs(y-mid[1])<h;
        if (dots.some(v=>close(v,30,19)) || placed.some(v=>close(v,55,28))) continue;
        placed.push(mid);
        label(c,mid,Number(length.toFixed(1))+" m",lineColour,[0,0]);
      }
    }
  }
}

export function drawScene(canvas: HTMLCanvasElement,d: Drawing) {
  const {camera,scene,selected,transect} = d;
  const { width, height } = camera.size;
  const picks: PickPath[] = [];
  const c = canvas.getContext("2d");
  if (!c || !width || !height) return picks;
  const density = d.report ? 2 : Math.min(2,window.devicePixelRatio||1);
  if (canvas.width!==Math.round(width*density) || canvas.height!==Math.round(height*density)) {
    canvas.width = Math.round(width*density);
    canvas.height = Math.round(height*density);
  }
  c.setTransform(density,0,0,density,0,0);
  c.clearRect(0,0,width,height);
  c.lineCap = c.lineJoin = "round";
  const outline = area(scene.rings,p=>camera.point(p));
  plane(c,width,height,camera,scene.span,scene.mid);
  land(c,d,outline,picks);
  planning(c,d,outline);
  shade(c,d,outline);
  // Flow directions are sampled at ground level. In 3D the roof and trees
  // should occlude them. Plan view deliberately shows the underlying grid.
  if (camera.view!=="plan") water(c,d,outline);
  structures(c,d);
  services(c,d,false,picks);
  if (camera.view==="plan") water(c,d,outline);
  if (camera.view!=="plan") groundPatch(c,d);
  proposal(c,d);
  if (camera.view==="plan") groundPatch(c,d);
  planningLabels(c,d);
  if (d.outlet && !d.sketch) {
    const base = camera.point(d.outlet);
    const top = camera.point(d.outlet,d.shadow.sun.topAhd??scene.height(d.outlet));
    if (camera.view!=="plan") {
      line(c,top,base,"white",5);
      line(c,top,base,"#073e60",2.5);
      dot(c,top,4,"#073e60");
    }
    dot(c,base,11,"#0a416840","white",1);
    dot(c,base,7,"#073e60","white",2);
    dot(c,base,2.5,"#85e3f8","#85e3f8",0);
  }
  if (transect) {
    const [a,b] = transect.map(p=>camera.point(p));
    const cut = path(spaced(transect,1,false),p=>camera.point(p),false);
    stroke(c,cut,"white",4);
    stroke(c,cut,"#133d45",2,[5,4]);
    if (camera.view==="cut") {
      const [u,v] = transect.map(p=>camera.deck(p));
      line(c,a,u,"#395957",1,[3,4]); line(c,b,v,"#395957",1,[3,4]);
      line(c,u,v,"#395957",1.5,[4,5]);
    }
    label(c,a,"A","#153d40",[0,0]); label(c,b,"B","#153d40",[0,0]);
  } else if (scene.grid && camera.view!=="plan" && d.panel!=="planning" && !d.footprint.length && !d.sketch) {
    for (const p of [scene.high,scene.low]) {
      if (scene.max-scene.min<.1) break;
      const screen = camera.point(p);
      if (screen[0]>40 && screen[0]<width-40 && screen[1]>42 && screen[1]<height-32) {
        const above = screen[1]<height/2 ? screen[1]>87 : screen[1]>height-78;
        label(c,screen,scene.height(p).toFixed(1)+" m","#224b45",[0,above?-24:24]);
      }
    }
  }
  if (selected && !d.sketch && !transect) {
    const parts = picks.filter(p=>recordKey(p.record)===selected);
    const routes = camera.crossing && parts.length ? camera.crossing.map(part=>part.map(p=>camera.point(p))) : parts.map(p=>p.points);
    const visible = routes.flatMap(points=>points.length===1 ? points : spaced(points,6,false))
      .filter(([x,y])=>x>4 && x<width-4 && y>4 && y<height-4);
    if (visible.length) {
      const distance = ([x,y]:XY) => Math.hypot(x-width*.42,y-height*.64);
      visible.sort((a,b)=>distance(a)-distance(b));
      const [x,y] = visible[0], record = parts[0].record;
      // Leave the upper toolbar, compass and lower zoom buttons clear on
      // phones. Keep a leader to the real point even at the viewport edge.
      const cy = Math.max(80,Math.min(height-65,y+(y>height*.6 ? -30 : 30)));
      const left = cy<116 ? 117 : 76, right = width-(cy>height-144 ? 130 : 76);
      const cx = Math.max(left,Math.min(right,x));
      label(c,[x,y],lineLabel(record),utilityColour(record),[cx-x,cy-y]);
    }
  }
  return picks;
}

export function pickRecord(picks: PickPath[], p:XY) {
  let best: RecordLine | undefined, distance = 10;
  for (const {record,points} of picks) {
    for (let i=0;i<points.length;i++) {
      const q = nearestOnSegment(p,points[i],points[i+1]??points[i]);
      // A pole and its line can share the same coordinates.
      const d = Math.hypot(q[0]-p[0],q[1]-p[1]) - (points.length===1 ? 2 : 0);
      if (d<=distance) { distance = d; best = record; }
    }
  }
  return best;
}
