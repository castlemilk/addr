import { localMercator } from "../local-mercator";
import { addressParts } from "../explorer/display";
import { blockColour, blockScales, heatLabel, type BlockMetric } from "./heat";
import { category, insetGroup, type WaterMatch, type LineMatch, type Outline, type SewerMatch, type SiteResults } from "./types";

/** Map units are metres east and south from the register corner or a supplied photo origin. */
export type XY=[number,number];
export type Box={left:number;top:number;right:number;bottom:number};
export type View={x:number;y:number;scale:number};
export type Size={width:number;height:number};
/** Land that carries no reading: the ground between lots, sites outside a selection, the rest of a
 * clipped site, and a site with no value. The last also gets faint lines, so it never reads as a low one. */
export const landColours={ground:"#f2f1fb",outside:"#e4e3f1",rest:"#cfcde3",unknown:"#e6e5ee"};
export const floodColours={neither:"#c9c6e4",planningOnly:"#d74368",studyOnly:"#0a78be",both:"#7450b9",incomplete:"#e6e5ee"};
export const groundColours={buffered:"#146951",lotOnly:"#207cc5",slopeOnly:"#df943c",missing:"#e6e5ee"};
export const crossingColours={retained:"#4d4eaa",below:"#148584",unavailable:"#c56a19"};
export const crossingColour=(match:LineMatch)=>crossingColours[insetGroup(match)];
export const sewerColours={inside:"#b85619",boundary:"#6f4fa6",nearby:"#137990"};
export const sewerColour=(match:SewerMatch)=>match.inside ? sewerColours.inside : match.boundary ? sewerColours.boundary : sewerColours.nearby;
export const drainageColours=["#254882","#007d78","#559dc4"];
export function drainageColour(match:WaterMatch) {
  const nearby="distanceM" in match ? match : match.nearby;
  if (nearby) return drainageColours[nearby.distanceM===0 ? 0 : nearby.distanceM<=30 ? 1 : 2];
  const catchments="catchments" in match ? match.catchments : [];
  return drainageColours[catchments.length>=3 ? 0 : catchments.length===2 ? 1 : 2];
}
export const fullPhotoColour="#105a62";
export const themes={
  flood:{label:"Flood comparison",colours:Object.values(floodColours),unit:"",max:0},
  heat:{label:heatLabel,colours:blockScales.heat.colours,unit:"°C",max:0},
  hydro:{label:"Vicmap Hydro",colours:drainageColours,unit:"",max:0},
  drainage:{label:"Drainage",colours:drainageColours,unit:"",max:0},
  utilities:{label:"Service crossings",colours:Object.values(crossingColours),unit:"",max:0},
  sewer:{label:"Sewer checks",colours:Object.values(sewerColours),unit:"",max:0},
  photos:{label:"Photo overlap",colours:["#f4cb86","#ccbf72","#94bc83","#61b399","#259b91"],unit:"%",max:100},
  control:{label:"Mapped control",colours:["#c5bee9","#a39ce2","#8176cf","#604eb1","#3b286f"],unit:"%",max:100},
  planning:{label:"Flood controls",colours:["#dddcec","#ffc2c4","#fb808f","#d83c67","#9b1d54"],unit:"%",max:100},
  study:{label:"1% AEP study",colours:["#dddcec","#abdffc","#5fb7ec","#037dca","#15428a"],unit:"%",max:100},
  footprint:{label:"Building cover",colours:["#deece5","#a4ced7","#5794a9","#315a77","#192b4a"],unit:"%",max:60},
  coverage:{label:"Terrain coverage",colours:Object.values(groundColours),unit:"",max:0},
  grade:{label:"Ground slope",colours:["#dff0e4","#bdd693","#e6b94a","#d97338","#97313c"],unit:"%",max:20},
  canopy:{label:"Canopy cover",colours:["#e6e3c6","#b8d686","#66ba7e","#188269","#06493e"],unit:"%",max:60},
  strip:{label:"Nature strip width",colours:["#dae7d0","#aadfbd","#55c1ac","#267c89","#154d6a"],unit:" m",max:10},
  trees:{label:"Tree evidence",colours:["#c9c6e4","#dd7240"],unit:"",max:0},
};
export type Theme=keyof typeof themes;
export const contains=(b:Box,x:number,y:number)=>x>=b.left && x<=b.right && y>=b.top && y<=b.bottom;
const visible=(a:Box,b:Box)=>a.left<=b.right && a.right>=b.left && a.top<=b.bottom && a.bottom>=b.top;
const span=(b:Box)=>(b.right-b.left)*(b.bottom-b.top);
const blank=():Box=>({left:Infinity,top:Infinity,right:-Infinity,bottom:-Infinity});
function extend(box:Box,x:number,y:number) {
  box.left=Math.min(box.left,x); box.right=Math.max(box.right,x);
  box.top=Math.min(box.top,y); box.bottom=Math.max(box.bottom,y);
}

export function fit(bounds:Box,size:Size,padding=48):View {
  return {x:(bounds.left+bounds.right)/2,y:(bounds.top+bounds.bottom)/2,
    scale:Math.max(.015,Math.min(16,(size.width-padding*2)/Math.max(24,bounds.right-bounds.left),
      (size.height-padding*2)/Math.max(24,bounds.bottom-bounds.top)))};
}

export function screen(view:View,size:Size,[x,y]:XY):XY {
  return [(x-view.x)*view.scale+size.width/2,(y-view.y)*view.scale+size.height/2];
}
export function world(view:View,size:Size,[x,y]:XY):XY {
  return [(x-size.width/2)/view.scale+view.x,(y-size.height/2)/view.scale+view.y];
}

function pathFor(rings:Outline["rings"],project:(point:XY)=>XY) {
  const path=new Path2D(),box=blank();
  for (const {path:coords} of rings) {
    for(let i=0;i<coords.length;i+=2) {
      const [x,y]=project([coords[i]/1e7,coords[i+1]/1e7]);
      extend(box,x,y);
      if (i) path.lineTo(x,y); else path.moveTo(x,y);
    }
    path.closePath();
  }
  return {path,box};
}

export function district(data:SiteResults,photoOrigin?:{lon:number;lat:number}) {
  const {metresLon,metresLat,bounds:[w,s,e,n]}=data.release;
  const photo=photoOrigin && localMercator(photoOrigin);
  const project=([x,y]:XY):XY=>{
    if (!photo) return [(x-w)*metresLon,(n-y)*metresLat];
    const [east,north]=photo.project(x,y);
    return [east,-north];
  };
  const invert=([x,y]:XY):XY=>photo ? photo.unproject(x,-y) : [x/metresLon+w,n-y/metresLat];
  const bounds=blank();
  const sites=data.outlines.map(row=>{
    const {path,box}=pathFor(row.rings,project);
    extend(bounds,box.left,box.top); extend(bounds,box.right,box.bottom);
    // A box centre or polygon centroid can be in another block, especially
    // for courtyards and sites with several disconnected pieces.
    const pin=row.addressPin?.length===2 ? project([row.addressPin[0]/1e7,row.addressPin[1]/1e7]) : undefined;
    return {row,box,pin,path,label:addressParts(row.label).street,addressId:row.id};
  }).sort((a,b)=>span(b.box)-span(a.box));
  const roads=data.streets.map(street=>{
    const path=new Path2D(),box=blank(),points:XY[]=[];
    let longest=0,angle=0,centre:XY=[0,0];
    for(let i=0;i<street.path.length;i+=2) {
      const [x,y]=project([street.path[i],street.path[i+1]]);
      extend(box,x,y);
      const last=points.at(-1);
      if (!last) path.moveTo(x,y);
      else {
        path.lineTo(x,y);
        const dx=x-last[0],dy=y-last[1],length=Math.hypot(dx,dy);
        if (length>longest) {
          longest=length; centre=[(x+last[0])/2,(y+last[1])/2];
          angle=Math.atan2(dy,dx)+(dx<0 ? Math.PI : 0);
        }
      }
      points.push([x,y]);
    }
    return {box,path,angle,centre,major:street.major,name:street.name,longest};
  });
  const heat=(data.heatBlocks??[]).flatMap(b=>b.values ? [{...pathFor(b.rings,project),values:b.values}] : []);
  const [left,top]=project([w,n]),[right,bottom]=project([e,s]);
  const window={left,top,right,bottom};
  return {bounds,window,heat,sites,roads,project,invert,byId:new Map(sites.map(s=>[s.row.id,s]))};
}
export type District=ReturnType<typeof district>;

// Reuse the projection and paths. Only the registered marker, its label
// and the address to open change for sites on more than one street.
export function streetPins(map:District,addresses?:SiteResults["streetMatches"]):District {
  if (!addresses || !Object.keys(addresses).length) return map;
  const byId=new Map(map.byId);
  const sites=map.sites.map(site=>{
    const address=addresses[site.row.id];
    if (!address) return site;
    const marked={...site,pin:map.project([address.lon,address.lat]),label:addressParts(address.name).street,addressId:address.id};
    byId.set(site.row.id,marked);
    return marked;
  });
  return {...map,sites,byId};
}

export const maxScale=40;
type ReviewGroup={at:XY;bounds:Box;points:{id:number;index:number}[]};

// A single point stays at its measured pixel. Keep the original one-based
// photo link even when filtering removes earlier points on the same site.
export function reviewGroups(reviews:SiteResults["photoReviews"],kind:string,map:Pick<District,"project">,view:View,size:Size) {
  const groups:ReviewGroup[]=[];
  let total=0;
  for (const [key,review] of Object.entries(reviews)) {
    for (const [index,spot] of review.spots.entries()) {
      if (kind!=="flagged" && spot.kind!==kind) continue;
      total++;
      const xy=map.project([spot.lon,spot.lat]);
      const at=screen(view,size,xy);
      if (at[0]<0 || at[1]<0 || at[0]>size.width || at[1]>size.height) continue;
      let group=groups.find(g=>Math.hypot(at[0]-g.at[0],at[1]-g.at[1])<42);
      if (!group) {
        group={at,bounds:blank(),points:[]};
        groups.push(group);
      }
      extend(group.bounds,...xy);
      group.points.push({id:Number(key),index});
    }
  }
  return {groups,total};
}

export function zoomToReviews({left,right,top,bottom}:Box,view:View,size:Size):View {
  // Spread a group enough for individual taps while retaining its neighbours.
  const scale=Math.min(Math.min(size.width-144,176)/Math.max(1,right-left),
    Math.min(size.height-170,176)/Math.max(1,bottom-top));
  return {x:(left+right)/2,y:(top+bottom)/2,scale:Math.min(maxScale,Math.max(view.scale*1.5,scale))};
}

export function fitSites(map:District,ids:number[],size:Size,padding=42) {
  const bounds=blank();
  for (const id of ids) {
    const box=map.byId.get(id)?.box;
    if (!box) continue;
    extend(bounds,box.left,box.top);
    extend(bounds,box.right,box.bottom);
  }
  return Number.isFinite(bounds.left) ? fit(bounds,size,padding) : undefined;
}

export function clipPaths(rows:SiteResults["clips"],project:District["project"]) {
  const result=new Map<number,Record<string,Path2D>>();
  for(const {id,kind,rings} of rows) {
    const entry=result.get(id)??{};
    entry[kind]=pathFor(rings,project).path;
    result.set(id,entry);
  }
  return result;
}

export function colour(row:Outline,theme:Theme,themePercent?:number,sewer?:SewerMatch,crossing?:LineMatch,water?:WaterMatch) {
  if (theme==="heat") return "#1c1a45"; // Address markers only. Polygons use blockColour.
  if (theme==="drainage" || theme==="hydro") return water ? drainageColour(water) : landColours.outside;
  if (theme==="utilities") return crossing ? crossingColour(crossing) : landColours.outside;
  if (theme==="sewer") return sewer ? sewerColour(sewer) : landColours.outside;
  if (theme==="flood") return floodColours[category(row.planningPercent,row.studyPercent)];
  if (theme==="coverage") return groundColours[row.groundCoverage as keyof typeof groundColours]??groundColours.missing;
  if (theme==="trees") return row.checks.includes("trees") ? themes.trees.colours[1] : themes.trees.colours[0];
  const value=theme==="control" || theme==="photos" ? themePercent : theme==="planning" ? row.planningPercent : theme==="study" ? row.studyPercent :
    theme==="grade" ? row.gradePercent : theme==="canopy" ? row.canopyPercent :
      theme==="footprint" ? row.footprintPercent : row.stripWidthM;
  if (value==null) return landColours.unknown;
  if (theme==="photos" && value===100) return fullPhotoColour;
  const {colours,max}=themes[theme];
  return colours[Math.min(colours.length-1,Math.floor(value/max*colours.length))];
}

/** Groups that share a map also differ by pattern, and by the shape of their pins. The key repeats both. */
export type Mark="plain"|"slash"|"back"|"cross"|"missing";
const floodMarks={neither:"plain",planningOnly:"slash",studyOnly:"back",both:"cross",incomplete:"missing"} as const;
export function markFor(row:Outline,theme:Theme,themePercent?:number,sewer?:SewerMatch,crossing?:LineMatch):Mark {
  if (theme==="flood") return floodMarks[category(row.planningPercent,row.studyPercent)];
  if (theme==="sewer") return sewer?.inside ? "slash" : sewer?.boundary ? "cross" : "plain";
  if (theme==="utilities" && crossing) return ({retained:"slash",below:"cross",unavailable:"plain"} as const)[insetGroup(crossing)];
  if (theme==="trees") return row.checks.includes("trees") ? "slash" : "plain";
  const shown=colour(row,theme,themePercent,sewer,crossing);
  return shown===landColours.unknown ? "missing" : "plain";
}

const tiles=new Map<string,HTMLCanvasElement>();
function tile(mark:Exclude<Mark,"plain">,ratio:number) {
  const key=mark+ratio,ready=tiles.get(key);
  if (ready) return ready;
  const el=document.createElement("canvas"),side=8,ctx=el.getContext("2d")!;
  el.width=el.height=side*ratio;
  ctx.scale(ratio,ratio);
  ctx.strokeStyle=mark==="missing" ? "#b3b0d0" : "#ffffffb8";ctx.lineWidth=mark==="missing" ? .9 : 1.5;
  ctx.beginPath();
  // Each line runs past the tile so the joins stay clean at the corners.
  for (const x of [-side,0,side]) {
    if (mark!=="back") { ctx.moveTo(x-1,side+1);ctx.lineTo(x+side+1,-1); }
    if (mark==="back" || mark==="cross") { ctx.moveTo(x-1,-1);ctx.lineTo(x+side+1,side+1); }
  }
  ctx.stroke();
  tiles.set(key,el);
  return el;
}

function pinShape(ctx:CanvasRenderingContext2D,[x,y]:XY,r:number,mark:Mark) {
  ctx.beginPath();
  if (mark==="slash") ctx.rect(x-r*.88,y-r*.88,r*1.76,r*1.76);
  else if (mark==="cross") { ctx.moveTo(x,y-r*1.3);ctx.lineTo(x+r*1.3,y);ctx.lineTo(x,y+r*1.3);ctx.lineTo(x-r*1.3,y);ctx.closePath(); }
  else if (mark==="back") { ctx.moveTo(x,y-r*1.25);ctx.lineTo(x+r*1.2,y+r);ctx.lineTo(x-r*1.2,y+r);ctx.closePath(); }
  else ctx.arc(x,y,r,0,Math.PI*2);
}

export function showMatchPins(matches:Set<number>|undefined,theme:Theme,scale:number):matches is Set<number> {
  return !!matches && matches.size<=150 && scale<(theme==="photos" ? .4 : 1);
}

// At district scale a visible pin can be larger than the lot itself.
// Resolve the nearest visible pin before testing overlapping site polygons.
export function hitMatchPin(map:District,matches:Set<number>,point:XY,scale:number,selected?:number) {
  let chosen:District["sites"][number]|undefined;
  let distance=5;
  for (const id of matches) {
    const site=map.byId.get(id);
    if (!site?.pin || id===selected) continue;
    const d=scale*Math.hypot(site.pin[0]-point[0],site.pin[1]-point[1]);
    if (d<distance) { chosen=site; distance=d; }
  }
  return chosen;
}

type PaintOptions={size:Size;view:View;theme:Theme;selected?:number;selectedPin?:XY;matches?:Set<number>;themePercent?:SiteResults["controlPercent"];sewerMatches?:SiteResults["sewerMatches"];utilityMatches?:SiteResults["utilityMatches"];drainageMatches?:Record<string,WaterMatch>;
  heatMetric?:BlockMetric;heatCode?:string;
  layers?:ReturnType<typeof clipPaths>;mark?:boolean;background?:boolean;hidden:string[]};

export function paintDistrict(ctx:CanvasRenderingContext2D,map:District,
  {size,view,theme,selected,selectedPin,matches,themePercent,sewerMatches,utilityMatches,drainageMatches,heatMetric="heat",heatCode,layers,mark=true,background=false,hidden}:PaintOptions) {
  const {width,height}=size,{scale}=view;
  const px=1/scale,ratio=ctx.canvas.width/width;
  const [left,top]=world(view,size,[0,0]),[right,bottom]=world(view,size,[width,height]);
  const frame={left,top,right,bottom};
  const roads=map.roads.filter(r=>visible(r.box,frame));
  const sites=map.sites.filter(s=>visible(s.box,frame));
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.fillStyle=landColours.ground;
  ctx.fillRect(0,0,width,height);
  ctx.save();
  ctx.translate(width/2,height/2);
  ctx.scale(scale,scale);ctx.translate(-view.x,-view.y);
  ctx.lineCap="round";ctx.lineJoin="round";
  const stroke=(path:Path2D,colour:string,width:number)=>{
    ctx.lineWidth=width*px;ctx.strokeStyle=colour;ctx.stroke(path);
  };
  const fill=(path:Path2D,colour:string)=>{ctx.fillStyle=colour;ctx.fill(path,"evenodd");};
  const grain=Math.ceil(ratio),patterns=new Map<Mark,CanvasPattern|null>();
  // The lines keep their size on screen. Below this scale a lot is too small to hold one.
  const hatch=(path:Path2D,mark:Mark)=>{
    if (mark==="plain" || scale<.25) return;
    if (!patterns.has(mark)) {
      const pattern=ctx.createPattern(tile(mark,grain),"repeat");
      pattern?.setTransform(new DOMMatrix().scale(px/grain));
      patterns.set(mark,pattern);
    }
    const pattern=patterns.get(mark);
    if (pattern) { ctx.fillStyle=pattern;ctx.fill(path,"evenodd"); }
  };
  const heat=theme==="heat" && !background;
  const filteredHeat=heat && matches && matches.size<map.sites.length;
  if (heat) {
    // The published polygons extend beyond the query window. Only draw
    // where all blocks were requested. Never fill a lot with a pin value.
    const b=map.window;
    ctx.save();ctx.beginPath();ctx.rect(0,0,b.right,b.bottom);ctx.clip();
    for (const {path,box,values} of map.heat) {
      if (!visible(box,frame)) continue;
      fill(path,blockColour(values,heatMetric));
      stroke(path,"#fffef5be",Math.min(1.7,.48+scale*.9));
    }
    if (filteredHeat) {
      ctx.fillStyle="#f2f6f25c";
      ctx.fillRect(0,0,b.right,b.bottom);
    }
    ctx.restore();
  }
  for(const road of roads) {
    ctx.strokeStyle=heat ? "#fffef6bd" : "white";
    ctx.lineWidth=heat ? Math.min(road.major ? 9 : 5,(road.major ? 7 : 3)*px) : road.major ? 11 : 6.4;
    ctx.stroke(road.path);
    if (!heat) {
      ctx.strokeStyle="#d3d1e6";
      ctx.lineWidth=road.major ? 5 : 2.4;
      ctx.stroke(road.path);
    }
  }
  const siteColour=(row:Outline)=>colour(row,theme,themePercent?.[row.id],sewerMatches?.[row.id],utilityMatches?.[row.id],drainageMatches?.[row.id]);
  const siteMark=(row:Outline)=>markFor(row,theme,themePercent?.[row.id],sewerMatches?.[row.id],utilityMatches?.[row.id]);
  for (const {row,path} of sites) {
    const active=!background && (!matches || matches.has(row.id));
    if (heat) {
      if (filteredHeat && active) {
        fill(path,"#1c1a455c");
        stroke(path,"#1c1a45",Math.max(.55,Math.min(1.65,scale*2)));
      } else if (scale>.45) stroke(path,"#59301651",Math.min(.8,scale*.65));
      continue;
    }
    let layer=layers?.get(row.id);
    if (layer && selected===row.id && hidden.length) {
      layer={...layer};
      for (const name of hidden) delete layer[name];
    }
    const detailed=layers && ["flood","study","planning","strip","footprint","control"].includes(theme);
    fill(path,background ? "#dfddef" : !active ? landColours.outside : detailed ? landColours.rest : siteColour(row));
    if (active && !detailed) hatch(path,siteMark(row));
    if (layer && active && detailed) {
      if (theme==="control") {
        if (layer.control) {
          fill(layer.control,themes.control.colours[4]);
          if (scale>1) stroke(layer.control,"#261a54",1);
        }
      } else if (theme==="strip") {
        if (layer.strip) fill(layer.strip,colour(row,theme));
        if (layer.path) fill(layer.path,"#fff5cf");
        if (layer.crossing) fill(layer.crossing,"#a0856d");
      } else if (theme!=="footprint") {
        if (layer.planning && theme!=="study") fill(layer.planning,theme==="flood" ? floodColours.planningOnly : colour(row,theme));
        if (layer.planning && theme==="flood") hatch(layer.planning,"slash");
        if (layer.study && theme!=="planning") fill(layer.study,theme==="flood" ? floodColours.studyOnly : colour(row,theme));
        if (layer.study && theme==="flood") hatch(layer.study,"back");
        if (theme==="flood" && layer.planning && layer.study) {
          ctx.save(); ctx.clip(layer.planning,"evenodd"); fill(layer.study,floodColours.both);hatch(layer.study,"cross");ctx.restore();
        }
      }
      if (layer.footprint && (scale>.65 || theme==="footprint")) {
        fill(layer.footprint,theme==="footprint" ? colour(row,theme) : "#1c1a4547");
        if (scale>1) stroke(layer.footprint,"#ffffffa8",.7);
      }
    }
    stroke(path,"#ffffff",Math.min(.85,scale*.7));
  }
  const block=heat && heatCode && map.heat.find(b=>b.values.code===heatCode);
  if (block) {
    ctx.save();
    stroke(block.path,"#fffefa",3.8);
    ctx.setLineDash([6*px,4*px]);
    stroke(block.path,"#1c1a45",2.3);
    ctx.restore();
  }
  if (showMatchPins(matches,theme,scale)) {
    for (const {row,pin} of sites) if (pin && matches.has(row.id) && (!mark || selected!==row.id)) {
      pinShape(ctx,pin,4*px,siteMark(row));
      ctx.fillStyle=heat || theme==="photos" || theme==="drainage" || theme==="hydro" || theme==="sewer" || theme==="utilities" ? siteColour(row) : "#1c1a45";
      ctx.fill();ctx.strokeStyle="white";ctx.lineWidth=px*1.25;ctx.stroke();
    }
  }
  const showMajor=(theme==="drainage" || theme==="hydro" || heat) && !background;
  if (scale>.48 || background || showMajor) {
    const labels:XY[]=[];
    const compact=showMajor && scale<=.48;
    const candidates=compact ? roads.filter(r=>r.major).sort((a,b)=>b.longest-a.longest) : roads;
    const markers=showMajor && showMatchPins(matches,theme,scale)
      ? sites.filter(s=>matches.has(s.row.id) && s.pin).map(s=>s.pin!) : [];
    const named=new Set<string>();
    ctx.font="600 "+((compact ? 11 : 12)*px)+"px system-ui";
    ctx.textAlign="center";ctx.textBaseline="middle";
    for(const {centre:[x,y],angle,name,major} of candidates) {
      if (heat && name.toLowerCase()==="unnamed") continue;
      if (!(major || scale>(heat ? 1.1 : 2)) || !contains(frame,x,y) || labels.some(([a,b])=>Math.hypot(x-a,y-b)<128*px)) continue;
      if (background || showMajor) {
        const margin=ctx.measureText(name).width/2+10*px;
        const dx=margin*Math.abs(Math.cos(angle))+9*px,dy=margin*Math.abs(Math.sin(angle))+9*px;
        if (heat && ((x-dx<207*px+left && y-dy<top+72*px) ||
            (selectedPin && Math.abs(x-selectedPin[0])<dx+82*px && Math.abs(y-selectedPin[1])<dy+64*px))) continue;
        if (named.has(name) || x-dx<left || x+dx>right || y-dy<top || y+dy>bottom ||
            (x-dx<left+58*px && y-dy<top+65*px) || (x+dx>right-63*px && y+dy>bottom-143*px) ||
            (x-dx<left+157*px && y+dy>bottom-48*px)) continue;
        if (showMajor && ((x+dx>right-64*px && y-dy<top+217*px) || y+dy>bottom-68*px ||
            markers.some(([a,b])=>Math.abs(a-x)<dx && Math.abs(b-y)<dy))) continue;
        named.add(name);
      }
      labels.push([x,y]);ctx.save();ctx.translate(x,y);ctx.rotate(angle);
      ctx.lineWidth=3*px;ctx.strokeStyle="#ffffff";ctx.strokeText(name,0,0);ctx.fillStyle="#5b5a82";ctx.fillText(name,0,0);
      ctx.restore();
    }
  }
  const chosen=selected && map.byId.get(selected);
  if (chosen) {
    if (heat) fill(chosen.path,"#ffffff7d");
    // Yellow inside ink stays visible over every layer's light and dark fills.
    stroke(chosen.path,"#1c1a45",5.4);stroke(chosen.path,"#ffd21f",2.6);
    const pin=selectedPin??chosen.pin;
    if (!mark || !pin) { ctx.restore(); return; }
    const [x,y]=pin;
    ctx.beginPath();ctx.arc(x,y,6*px,0,2*Math.PI);
    ctx.fillStyle="#ffd21f";ctx.fill();ctx.lineWidth=2.5*px;ctx.strokeStyle="#1c1a45";ctx.stroke();
  }
  ctx.restore();
}
