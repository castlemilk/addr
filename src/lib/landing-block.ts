import shapes from "@/lib/footer/shapes.json";

type Point=[number,number];
export type Light={azimuth:number;altitude:number};
type Solid={kind:"roof"|"tree";ring:Point[];centre:Point;radius:number;height:number;rise:number;own:boolean};
export type Face={d:string;fill:string};

const rad=Math.PI/180,{abs,cos,hypot,max,min,sin,sqrt,tan}=Math;
/** The lot around the "heat" outlines in shapes.json, in metres east and north. Vicmap property outline. */
const lot:Point[]=[[-12,-18.2],[-4.9,28.7],[12.1,18.1],[4.9,-28.7],[-7.9,-20.8]];
// How much of the surroundings to draw, in metres: west, south, width, depth.
const [west,south,width,depth]=[-60,-42,120,84];

const area=(ring:Point[])=>ring.reduce((sum,[x,y],i)=>{const b=ring[(i+1)%ring.length];return sum+x*b[1]-b[0]*y;},0)/2;
function centre(ring:Point[]):Point {
  let total=0,x=0,y=0;
  ring.forEach((a,i)=>{const b=ring[(i+1)%ring.length],k=a[0]*b[1]-b[0]*a[1];total+=k;x+=(a[0]+b[0])*k;y+=(a[1]+b[1])*k;});
  return total ? [x/(3*total),y/(3*total)] : ring[0];
}
function inside([x,y]:Point,ring:Point[]) {
  let within=false;
  for (let i=0,j=ring.length-1;i<ring.length;j=i++) {
    const [a,b]=ring[i],[c,d]=ring[j];
    if (b>y!==d>y && x<(c-a)*(y-b)/(d-b)+a) within=!within;
  }
  return within;
}
function hull(points:Point[]) {
  const sorted=[...points].sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
  const half=(list:Point[])=>{
    const out:Point[]=[];
    for (const p of list) {
      while (out.length>1) {
        const [o,a]=out.slice(-2);
        if ((a[0]-o[0])*(p[1]-o[1])-(a[1]-o[1])*(p[0]-o[0])>0) break;
        out.pop();
      }
      out.push(p);
    }
    return out.slice(0,-1);
  };
  return [...half(sorted),...half(sorted.reverse())];
}
const scaled=(ring:Point[],[cx,cy]:Point,k:number)=>ring.map(([x,y]):Point=>[cx+(x-cx)*k,cy+(y-cy)*k]);

// Wall, roof and tree heights are assumed. The outlines don't record them.
const solids:Solid[]=(["roofs","trees"] as const).flatMap(key=>(shapes.heat[key] as Point[][]).flatMap(source=>{
  const size=abs(area(source)),ring=area(source)>0 ? source : [...source].reverse(),at=centre(ring),shed=size<46,radius=sqrt(size/Math.PI);
  if (size<(key==="roofs" ? 6 : 4)) return [];
  return [key==="roofs" ? {kind:"roof" as const,ring,centre:at,radius,height:shed ? 2.5 : 3.4,rise:shed ? .7 : 2,own:inside(at,lot)} :
    {kind:"tree" as const,ring,centre:at,radius,height:max(2.6,min(11,2+1.25*radius)),rise:0,own:false}];
}));

/** The ground each shape shades, as an outline. */
function cast({kind,ring,centre:at,height,rise}:Solid,{azimuth,altitude}:Light) {
  const length=1/tan(max(altitude,4)*rad),dx=-sin(azimuth*rad)*length,dy=-cos(azimuth*rad)*length;
  const moved=(points:Point[],z:number)=>points.map(([x,y]):Point=>[x+dx*z,y+dy*z]);
  return hull(kind==="tree" ? [...moved(scaled(ring,at,.8),height*.34),...moved(scaled(ring,at,.55),height*.9)] :
    [...ring,...moved(ring,height),[at[0]+dx*(height+rise),at[1]+dy*(height+rise)]]);
}

const open:Point[]=[];
for (let x=-12;x<12.1;x+=1.6) for (let y=-28.7;y<28.7;y+=1.6)
  if (inside([x,y],lot) && !solids.some(s=>s.own && inside([x,y],s.ring))) open.push([x,y]);
/** How much of the lot's open ground the sun reaches, in percent. */
export function sunShare(light:Light) {
  if (light.altitude<2) return 0;
  const shade=solids.map(s=>cast(s,light)).filter(ring=>ring.some(([x,y])=>hypot(x,y)<60));
  return Math.round(100*open.filter(p=>!shade.some(ring=>inside(p,ring))).length/open.length);
}

const channels=(colour:string)=>[1,3,5].map(i=>parseInt(colour.slice(i,i+2),16));
const mix=(from:string,to:string,t:number)=>{
  const a=channels(from),b=channels(to),k=max(0,min(1,t));
  return "#"+a.map((v,i)=>Math.round(v+(b[i]-v)*k).toString(16).padStart(2,"0")).join("");
};
type Colours={ground:string;lot:string;cast:string;wall:string;roof:string;tree:string;edge:string};
const colours:Record<"night"|"dawn"|"day"|"golden",Colours>={
  night:{ground:"#33427a",lot:"#4d5fa3",cast:"#2a3668",wall:"#8f8fd0",roof:"#6f6fb4",tree:"#26506b",edge:"#54497f"},
  golden:{ground:"#ecd884",lot:"#fff0b0",cast:"#a98fa0",wall:"#ffe9c8",roof:"#fff0dc",tree:"#5f8a47",edge:"#b9713f"},
  dawn:{ground:"#dfe6a6",lot:"#fff7cf",cast:"#9aa7ab",wall:"#fff1e4",roof:"#fff6ee",tree:"#4d9260",edge:"#c58a66"},
  day:{ground:"#d4ecab",lot:"#f7ffcb",cast:"#82b79b",wall:"#ffffff",roof:"#f6f4fb",tree:"#3c9460",edge:"#c79a63"},
};
const OWN="#e2583a",DARK="#26236b",TURN=200*rad,co=cos(TURN),si=sin(TURN);

const at=(x:number,y:number,z=0):Point=>[x*co-y*si,-(x*si+y*co)*.56-z*.86];
const path=(points:Point[])=>"M"+points.map(p=>p.map(v=>v.toFixed(1)).join(" ")).join("L")+"Z";
const flat=(ring:Point[],z=0)=>path(ring.map(([x,y])=>at(x,y,z)));
const slab:Point[]=[[west,south],[west+width,south],[west+width,south+depth],[west,south+depth]];
const near=solids.filter(({centre:[x,y]})=>x>west+3 && x<west+width-3 && y>south+3 && y<south+depth-3)
  .sort((a,b)=>b.centre[0]*si+b.centre[1]*co-a.centre[0]*si-a.centre[1]*co);
const frame=[...slab.map(([x,y])=>at(x,y,-7)),...slab.map(([x,y])=>at(x,y,14))];
const left=min(...frame.map(p=>p[0])),top=min(...frame.map(p=>p[1]));
export const view=[left,top,max(...frame.map(p=>p[0]))-left,max(...frame.map(p=>p[1]))-top].map(v=>v.toFixed(1)).join(" ");

/** The block as a standing model: a slab of ground, the shade on it, then every roof and tree from the back to the front. */
export function standing(light:Light,phase:keyof typeof colours) {
  const c=colours[phase],up=light.altitude>1.5,[sx,sy,sz]=[sin(light.azimuth*rad)*cos(light.altitude*rad),cos(light.azimuth*rad)*cos(light.altitude*rad),sin(light.altitude*rad)];
  const lit=(x:number,y:number,z:number)=>up ? max(0,x*sx+y*sy+z*sz) : .25;
  const faces:Face[]=[],draw=(d:string,fill:string)=>{faces.push({d,fill});};
  for (const {kind,ring,centre:[cx,cy],height,rise,own} of near) {
    if (kind==="tree") {
      draw(flat(ring,height*.46),mix(c.tree,DARK,.5));
      draw(flat(scaled(ring,[cx,cy],.94),height*.68),mix(c.tree,DARK,.22));
      draw(flat(scaled(ring,[cx,cy],.66),height*.88),mix(c.tree,"#ffffff",.16*(.55+.45*lit(0,0,1))));
      continue;
    }
    const base=own ? OWN : c.roof,ridge=scaled(ring,[cx,cy],rise<1 ? .8 : .42),slopes:Face[]=[];
    ring.forEach((a,i)=>{
      const next=(i+1)%ring.length,b=ring[next],length=hypot(b[0]-a[0],b[1]-a[1]) || 1,x=(b[1]-a[1])/length,y=-(b[0]-a[0])/length;
      if (x*si+y*co<0) draw(path([at(...a),at(...b),at(...b,height),at(...a,height)]),mix(mix(c.wall,DARK,.5),c.wall,lit(x,y,0)*1.5+.15));
      slopes.push({d:path([at(...a,height),at(...b,height),at(...ridge[next],height+rise),at(...ridge[i],height+rise)]),
        fill:mix(mix(base,DARK,.42),base,lit(x*.5,y*.5,.86)*1.25)});
    });
    faces.push(...slopes);
    draw(flat(ridge,height+rise),mix(mix(base,DARK,.4),base,lit(0,0,1)*1.3+.1));
  }
  return {faces,lot:flat(lot),shade:up ? solids.map(s=>flat(cast(s,light))).join("") : "",colours:c,ground:flat(slab),
    layers:[-7,-5.25,-3.5,-1.75].map((z,i)=>({d:flat(slab,z),fill:i%2 ? c.edge : mix(c.edge,c.ground,.45)}))};
}
