import { sunPosition } from "../scenarios/simulate";
import shapes from "./shapes.json";

// Draws one frame of the street behind the public footer. The view looks north,
// so the sun crosses in front from right to left. shapes.json holds the estimated
// roof and tree outlines of two Mooroolbark blocks, in metres from each lot. The
// drawing repeats them to fill the view. Wall and tree heights are assumed.
type Rgb=[number,number,number];
type Point=[number,number];
type Outline={
  kind:"roof"|"tree"; ring:Point[]; at:Point; seed:number;
  // Wall height, roof rise and top ring for a roof. Crown radius for a tree.
  height:number; rise:number; radius:number; top:Point[]; edges:[number,number,number][];
};
export type Frame={ width:number;height:number;top:number;time:number;hour:number;pan:number;ratio:number };
type Layer=(width:number,height:number)=>HTMLCanvasElement;

const {abs,ceil,cos,floor,hypot,max,min,sin,sqrt,tan,PI}=Math;
const TURN=PI*2,rad=PI/180;
const MOOROOLBARK={lat:-37.7896,lon:145.3128};
export const sunAt=(hour:number)=>sunPosition(MOOROOLBARK,"summer",hour);

const rgb=(hex:string)=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)) as Rgb;
const INK=rgb("#1c1a45"),NIGHT=rgb("#2b2868"),PLUM=rgb("#575196"),PEACH=rgb("#ffd0bd"),GOLD=rgb("#ffbe5c");
const SUN=rgb("#ffd21f"),SKY=rgb("#bfe4ff"),ROOF=rgb("#e2583a"),LEAF=rgb("#3c9460"),LOT=rgb("#d4ecab");
const LIME=rgb("#f7ffcb"),LILAC=rgb("#c9c6e4"),WHITE=rgb("#ffffff"),PALE=rgb("#8fd0ff"),CORAL=rgb("#ff7a57");

const clamp=(v:number,low=0,high=1)=>max(low,min(high,v));
const smooth=(from:number,to:number,v:number)=>{ const t=clamp((v-from)/(to-from));return t*t*(3-2*t); };
const between=(a:number,b:number,t:number)=>a+(b-a)*t;
const mix=(a:Rgb,b:Rgb,t:number):Rgb=>[between(a[0],b[0],t),between(a[1],b[1],t),between(a[2],b[2],t)];
const css=([r,g,b]:Rgb,alpha=1)=>`rgba(${floor(r)},${floor(g)},${floor(b)},${clamp(alpha).toFixed(3)})`;
function ramp(stops:[number,Rgb][],v:number) {
  for (let i=1;i<stops.length;i++) if (v<=stops[i][0])
    return mix(stops[i-1][1],stops[i][1],clamp((v-stops[i-1][0])/(stops[i][0]-stops[i-1][0])));
  return stops[stops.length-1][1];
}
// The same seed gives the same stars and cars on every visit.
const random=(seed:number)=>()=>(seed=(seed*16807)%2147483647)/2147483647;

const area=(ring:Point[])=>ring.reduce((sum,[x,y],i)=>{ const b=ring[(i+1)%ring.length];return sum+x*b[1]-b[0]*y; },0)/2;
function centre(ring:Point[]):Point {
  let total=0,x=0,y=0;
  ring.forEach((a,i)=>{
    const b=ring[(i+1)%ring.length],k=a[0]*b[1]-b[0]*a[1];
    total+=k;x+=(a[0]+b[0])*k;y+=(a[1]+b[1])*k;
  });
  return total ? [x/(3*total),y/(3*total)] : ring[0];
}
function hull(points:Point[]) {
  const sorted=[...points].sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
  const cross=(o:Point,a:Point,b:Point)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
  const half=(list:Point[])=>{
    const out:Point[]=[];
    for (const p of list) {
      while (out.length>1 && cross(out[out.length-2],out[out.length-1],p)<=0) out.pop();
      out.push(p);
    }
    out.pop();
    return out;
  };
  return [...half(sorted),...half(sorted.reverse())];
}
const scaled=(ring:Point[],at:Point,k:number)=>ring.map(([x,y]):Point=>[at[0]+(x-at[0])*k,at[1]+(y-at[1])*k]);

function trace(c:CanvasRenderingContext2D,points:Point[]) {
  points.forEach(([x,y],i)=>i ? c.lineTo(x,y) : c.moveTo(x,y));
  c.closePath();
}
function fall(c:CanvasRenderingContext2D,from:number,to:number,stops:[number,Rgb,number?][]) {
  const gradient=c.createLinearGradient(0,from,0,to);
  for (const [at,colour,alpha] of stops) gradient.addColorStop(at,css(colour,alpha));
  return gradient;
}
function glow(c:CanvasRenderingContext2D,x:number,y:number,radius:number,colour:Rgb,alpha:number) {
  const gradient=c.createRadialGradient(x,y,0,x,y,radius);
  gradient.addColorStop(0,css(colour,alpha));
  gradient.addColorStop(.35,css(colour,alpha*.38));
  gradient.addColorStop(1,css(colour,0));
  c.fillStyle=gradient;
  c.fillRect(x-radius,y-radius,radius*2,radius*2);
}

type Block=keyof typeof shapes;
function place(id:Block,dx:number,dy:number,turned:boolean) {
  const q=turned ? -1 : 1,out:Outline[]=[];
  for (const kind of ["roof","tree"] as const) for (const source of shapes[id][kind==="roof" ? "roofs" : "trees"] as Point[][]) {
    const size=abs(area(source));
    const ring=(area(source)>0 ? source : [...source].reverse()).map(([x,y]):Point=>[x*q+dx,y*q+dy]);
    const at=centre(ring),seed=abs(sin(at[0]*12.9+at[1]*78.2)*43758)%1;
    if (kind==="tree") {
      const radius=sqrt(size/PI);
      out.push({kind,ring,at,seed,radius,height:clamp(2+1.25*radius,2.6,11),rise:0,top:[],edges:[]});
      continue;
    }
    const shed=size<46,rise=shed ? .7 : 2;
    out.push({kind,ring,at,seed,radius:0,height:shed ? 2.5 : 3.4,rise,top:scaled(ring,at,shed ? .8 : .42),
      edges:ring.map((a,i)=>{
        const b=ring[(i+1)%ring.length],length=hypot(b[0]-a[0],b[1]-a[1]) || 1;
        return [(b[1]-a[1])/length,-(b[0]-a[0])/length,length];
      })});
  }
  return out;
}

// Each row holds a pair of streets. The rows behind repeat the blocks turned round.
function neighbourhood() {
  const near:[Block,number,number,boolean][]=[
    ["heat",-2,0,false],["wind",196,2,false],["wind",-196,4,true],["heat",388,0,true],["heat",-392,0,false],
    ["wind",-20,128,true],["heat",186,132,true],["heat",-212,132,false],["wind",384,132,false],["wind",-408,132,true],
  ];
  const rows=[{y:262,count:7,shift:16,first:0},{y:392,count:9,shift:24,first:1}];
  const far=rows.flatMap(({y,count,shift,first})=>Array.from({length:count},(_,i):[Block,number,number,boolean]=>
    [(i+first)%2 ? "wind" : "heat",(i-(count-1)/2)*198+shift,y,(i+first)%2===1]));
  return [...near,...far].flatMap(entry=>place(...entry)).sort((a,b)=>b.at[1]-a.at[1]);
}

const CAMERA={y:-134,z:31};
const FAR=78;
const ROADS=[-68,66,197,327];

export function createStreet(layer:Layer) {
  const outlines=neighbourhood();
  const behind=outlines.filter(o=>o.at[1]>FAR),front=outlines.filter(o=>o.at[1]<=FAR);
  const star=random(77),stars=Array.from({length:130},()=>[star(),star(),.5+star()*1.1,star()*9]);
  const drive=random(9),cars=Array.from({length:7},(_,i)=>({
    road:[1,0,1,2,1,2,0][i],way:i%2 ? 1 : -1,speed:7+drive()*5,offset:drive()*760,
    colour:[ROOF,WHITE,LILAC,SUN,PALE,WHITE,PLUM][i],
  }));
  let cache:{key:string;hour:number;canvas:HTMLCanvasElement}|undefined;

  /** The far half barely changes between frames. Keep it, and draw it again when the sun has moved. */
  return function draw(c:CanvasRenderingContext2D,frame:Frame) {
    const {width,height,ratio}=frame,key=[width,height,frame.top,ratio].join();
    if (cache?.key!==key || abs(cache.hour-frame.hour)>.05) {
      const canvas=cache?.key===key ? cache.canvas : layer(ceil(width*ratio),ceil(height*ratio));
      cache={key,hour:frame.hour,canvas};
      const back=canvas.getContext("2d");
      if (back) {
        back.setTransform(ratio,0,0,ratio,0,0);
        back.clearRect(0,0,width,height);
        paint(back,{...frame,pan:0},true,behind);
      }
    }
    c.drawImage(cache.canvas,0,0,width,height);
    paint(c,frame,false,front);
  };

  function paint(c:CanvasRenderingContext2D,{width:W,height:H,top,time,hour,pan}:Frame,back:boolean,list:Outline[]) {
    const {azimuth,altitude:up}=sunAt(hour);
    const day=smooth(-5,9,up),low=smooth(-7,1,up)*(1-smooth(6,26,up)),night=1-smooth(-9,3,up),dusk=1-smooth(-3,7,up);
    const morning=hour<12.5,small=W<700,warm=morning ? PEACH : GOLD;
    const horizonY=top+(H-top)*(small ? .17 : .2),focal=(H-horizonY)*1.95,shift=pan*4;
    const screenY=(distance:number,z:number)=>horizonY+(CAMERA.z-z)*focal/distance;
    const project=([x,y]:Point,z=0):Point=>{
      const k=focal/max(6,y-CAMERA.y);
      return [W/2+(x-shift)*k,horizonY+(CAMERA.z-z)*k];
    };

    const horizon=ramp([[-12,NIGHT],[-4,PLUM],[0,morning ? [240,160,170] : [238,134,96]],[7,warm],
      [15,morning ? [252,228,222] : [255,232,184]],[26,SKY]],up);
    const leaf=mix([42,58,110],LEAF,day);
    const ground=mix(mix([38,46,100],LOT,day),warm,low*.3);
    const tarmac=mix([50,48,108],[205,201,228],day);
    if (back) {
      sky();
      land();
    }
    shadows();

    // How much light reaches a face with this normal.
    const flat=cos(up*rad),toSun=[sin(azimuth*rad)*flat,cos(azimuth*rad)*flat,sin(up*rad)];
    const lit=(x:number,y:number,z:number)=>up<=0 ? 0 : max(0,x*toSun[0]+y*toSun[1]+z*toSun[2])*smooth(0,8,up);
    const light=mix(WHITE,warm,low*.8),ambient=between(.24,.62,day);
    const shade=(colour:Rgb,amount:number)=>
      mix(mix(INK,colour,ambient),colour.map((v,i)=>v*light[i]/255) as Rgb,clamp(amount*1.15));
    // Fewer windows stay lit late in the night.
    const awake=hour>12 ? 1-smooth(22,24,hour)*.75 : .22+.45*smooth(4.5,6,hour);
    const lamps:[number,number,number,number][]=[];

    const traffic=cars.filter(car=>(ROADS[car.road]>FAR)===back)
      .map(car=>({...car,x:((car.offset+time*car.speed)%760-380)*car.way,y:ROADS[car.road]-car.way*1.9}))
      .sort((a,b)=>b.y-a.y);
    let next=0;
    for (const o of list) {
      while (next<traffic.length && traffic[next].y>o.at[1]) vehicle(traffic[next++]);
      const distance=o.at[1]-CAMERA.y;
      if (distance<16) continue;
      const k=focal/distance,x=W/2+(o.at[0]-shift)*k;
      if (x<-24*k || x>W+24*k) continue;
      const haze=smooth(230,640,o.at[1])*.8,tone=(colour:Rgb)=>css(mix(colour,horizon,haze));
      if (o.kind==="tree") tree(o,k,distance,tone);
      else house(o,k,distance,tone);
    }
    while (next<traffic.length) vehicle(traffic[next++]);

    c.globalCompositeOperation="lighter";
    for (const [x,y,radius,alpha] of lamps) glow(c,x,y,radius,[255,190,80],alpha);
    if (dusk>.03) streetLights();
    c.globalCompositeOperation="source-over";

    function sky() {
      const from=top-(H-top)*.32;
      c.fillStyle=fall(c,from,horizonY+2,[[0,horizon,0],[.45,horizon,.42],[1,horizon]]);
      c.fillRect(0,0,W,horizonY+2);
      if (night>0) for (const [x,y,size,phase] of stars) {
        c.fillStyle=css(WHITE,night*.9*(.35+.3*sin(time*.7+phase))*(1-y*.6));
        c.fillRect(x*W,between(top*.2,horizonY,y),size,size);
      }
      const radius=small ? 17 : 25,across=((azimuth+180)%360)-180;
      if (up>-6) {
        const x=W/2+W*.46*clamp(across/118,-1.1,1.1),y=horizonY-clamp(up/62,-.3)*(horizonY-top)*.86;
        const colour=mix(CORAL,SUN,smooth(0,16,up));
        glow(c,x,y,radius*(5+3*low),mix(colour,WHITE,.2),.55*smooth(-6,2,up));
        c.fillStyle=css(colour);
        c.beginPath();c.arc(x,y,radius,0,TURN);c.fill();
      }
      if (night>.02) {
        const x=W*.78,y=between(horizonY,top+(horizonY-top)*.3,night);
        glow(c,x,y,radius*4,LILAC,.3*night);
        c.fillStyle=css([255,244,214],night);
        c.beginPath();c.arc(x,y,radius*.72,0,TURN);c.fill();
        c.fillStyle=css(horizon,night*.9);
        c.beginPath();c.arc(x-radius*.3,y-radius*.16,radius*.62,0,TURN);c.fill();
      }
      hills(.17,mix(horizon,mix(leaf,PLUM,.5),.3),0);
      hills(.1,mix(horizon,leaf,.52),4.1);
    }

    function hills(size:number,colour:Rgb,start:number) {
      c.fillStyle=css(colour);
      c.beginPath();c.moveTo(0,horizonY+3);
      for (let x=0;x<=W+12;x+=12) {
        const u=x/W*2.4+start;
        c.lineTo(x,horizonY-size*(H-top)*(.42+.3*sin(u*2.1)+.2*sin(u*4.7+1)+.08*sin(u*11)));
      }
      c.lineTo(W+12,horizonY+3);c.fill();
    }

    function land() {
      const haze=mix(horizon,leaf,.34);
      c.fillStyle=fall(c,horizonY,H,[[0,mix(ground,haze,.75)],[.16,mix(ground,haze,.3)],[.5,ground],
        [1,mix(ground,mix([34,40,92],LIME,day),.35)]]);
      c.fillRect(0,horizonY,W,H-horizonY);
      for (const y of ROADS) {
        const k=smooth(500,120,y);
        for (const [half,colour] of [[5.4,mix(ground,mix(tarmac,WHITE,.6*day+.08),.5+.4*k)],[3.7,mix(ground,tarmac,.5+.5*k)]] as [number,Rgb][]) {
          const from=screenY(y+half-CAMERA.y,0),to=min(H+2,screenY(max(y-half-CAMERA.y,8),0));
          c.fillStyle=css(colour);
          c.fillRect(0,from,W,to-from);
        }
      }
      c.fillStyle=css(mix(tarmac,WHITE,.55));
      for (let x=-150;x<150;x+=9) {
        const [left,from]=project([x,ROADS[0]+.12]),[right,to]=project([x+3.4,ROADS[0]-.12]);
        if (right>0 && left<W) c.fillRect(left,from,right-left,to-from);
      }
      const line=screenY(470-CAMERA.y,0),height=(H-top)*.03;
      c.fillStyle=css(mix(horizon,leaf,.6));
      c.beginPath();c.moveTo(0,line);
      for (let x=0;x<=W+9;x+=9) c.lineTo(x,line-height*(.75+.35*abs(sin(x*.045))+.3*abs(sin(x*.013+2))));
      c.lineTo(W+9,line);c.fill();
    }

    /** One path for every shadow, so overlaps don't darken twice. */
    function shadows() {
      const alpha=.62*smooth(1,7,up);
      if (alpha<=.01) return;
      const length=1/tan(max(up,5.5)*rad),east=-sin(azimuth*rad)*length,north=-cos(azimuth*rad)*length;
      const cast=(ring:Point[],z:number)=>ring.map(([x,y]):Point=>[x+east*z,y+north*z]);
      const near=CAMERA.y+10;
      c.beginPath();
      for (const {kind,ring,at,height,rise} of list) {
        if (at[1]>420) continue;
        const ground=hull(kind==="tree"
          ? [...cast(scaled(ring,at,.8),height*.34),...cast(scaled(ring,at,.55),height*.9)]
          : [...ring,...cast(ring,height),...cast([at],height+rise)]);
        if (ground.every(p=>p[1]<near)) continue;
        const points=ground.map(([x,y])=>project([x,max(y,near)]));
        trace(c,area(points)<0 ? points.reverse() : points);
      }
      const colour=mix([22,20,66],[60,104,92],day);
      c.fillStyle=fall(c,horizonY,H,[[0,colour,alpha*.25],[.3,colour,alpha*.8],[1,colour,alpha]]);
      c.fill("nonzero");
    }

    function tree({at,seed,radius,height}:Outline,k:number,distance:number,tone:(colour:Rgb)=>string) {
      const colour=mix(LEAF,seed>.8 ? [120,170,80] : [42,120,86],seed);
      const r=radius*k,h=height*k,[x,y]=project(at),detail=distance<330;
      if (detail) {
        c.strokeStyle=tone(shade([120,84,70],.1));c.lineWidth=max(.8,r*.16);
        c.beginPath();c.moveTo(x,y);c.lineTo(x,y-h*.6);c.stroke();
      }
      const sway=sin(time*.9+seed*9)*.012,lean=toSun[0]*.2,crown=max(h*.3,r*.55);
      const blob=(fill:Rgb,wide:number,tall:number,rise:number,offset=0)=>{
        c.fillStyle=tone(fill);
        c.beginPath();c.ellipse(x+sway*rise*h+offset*r,y-rise*h,r*wide,crown*tall,0,0,TURN);c.fill();
      };
      blob(shade(colour,0),1,1,.62);
      blob(shade(colour,.32*lit(0,0,1)+.12),.84,.8,.72,lean);
      if (detail) blob(shade(mix(colour,LIME,.2),lit(0,0,1)*.9),.55,.48,.86,lean*1.6);
    }

    function house({ring,seed,height,rise,top:cap,edges}:Outline,k:number,distance:number,tone:(colour:Rgb)=>string) {
      const wall=mix(LILAC,WHITE,.35+.5*seed),shed=rise<1;
      const roof:Rgb=shed ? [176,172,214] : seed<.52 ? ROOF : seed<.74 ? [178,92,84] : seed<.9 ? [112,108,160] : [232,150,110];
      const side=(a:Point,b:Point,from:number,to:number)=>{
        c.beginPath();trace(c,[project(a,from),project(b,from),project(b,to),project(a,to)]);c.fill();
      };
      ring.forEach((a,i)=>{
        const [nx,ny,length]=edges[i],b=ring[(i+1)%ring.length];
        if (ny>=-.05 || min(a[1],b[1])<CAMERA.y+8) return;
        c.fillStyle=tone(shade(wall,lit(nx,ny,0)+.08));
        side(a,b,0,height);
        if (ny<-.6 && length>4 && !shed && distance<460) windows(a,b,i,length);
      });
      // Draw the faces at the back first, then the ones that face the street.
      for (const facing of [false,true]) ring.forEach((a,i)=>{
        const [nx,ny]=edges[i],j=(i+1)%ring.length;
        if (ny<=0!==facing) return;
        c.beginPath();
        trace(c,[project(a,height),project(ring[j],height),project(cap[j],height+rise),project(cap[i],height+rise)]);
        c.fillStyle=tone(shade(roof,lit(nx*.42,ny*.42,.9)));c.fill();
        if (distance<260) {
          c.strokeStyle=tone(shade(mix(roof,WHITE,.3),lit(0,0,1)));c.lineWidth=.6;c.stroke();
        }
      });
      c.beginPath();trace(c,cap.map(p=>project(p,height+rise)));
      c.fillStyle=tone(shade(roof,lit(0,0,1)));c.fill();

      function windows(a:Point,b:Point,wallIndex:number,length:number) {
        const count=min(4,floor(length/3.6)),half=.62/length;
        for (let i=0;i<count;i++) {
          const pick=(seed*97+wallIndex*3.7+i*5.3)%1,at=(i+.5)/count;
          const flicker=(sin(time*.045*(.6+pick)+pick*40)+1)/2;
          const on=dusk*(pick<awake*.8 ? smooth(.12,.2,flicker) : 0);
          const along=(t:number):Point=>[between(a[0],b[0],t),between(a[1],b[1],t)];
          const left=along(at-half),right=along(at+half);
          const glass=mix(shade([110,120,170],.3),mix(SKY,horizon,.4),.3*day);
          c.fillStyle=tone(mix(glass,pick>.92 ? PALE : [255,214,96],on));
          side(left,right,.9,2.3);
          if (on>.4 && distance<300)
            lamps.push([(project(left)[0]+project(right)[0])/2,project(left,1.2)[1],3.4*k,.24*on]);
        }
      }
    }

    function vehicle({x:east,y:north,way,colour}:typeof traffic[number]) {
      if (north-CAMERA.y<8) return;
      const k=focal/(north-CAMERA.y),[x,y]=project([east,north]),w=4.9*k,h=1.75*k;
      if (x<-w*8 || x>W+w*8) return;
      if (dusk>.05) {
        const beam=c.createLinearGradient(x,0,x+way*w*4.6,0);
        beam.addColorStop(0,css([255,240,180],.6*dusk));
        beam.addColorStop(1,css([255,240,180],0));
        c.fillStyle=beam;
        c.beginPath();
        trace(c,[[x+way*w*.5,y-h*.45],[x+way*w*4.6,y-h*.9],[x+way*w*4.6,y+h*.75],[x+way*w*.5,y-h*.1]]);
        c.fill();
      }
      const body=shade(colour,.5);
      c.fillStyle=css([60,104,92],.35*day);c.fillRect(x-w*.5,y-h*.08,w,h*.22);
      c.fillStyle=css(body);
      c.beginPath();c.roundRect(x-w/2,y-h*.72,w,h*.62,h*.2);c.fill();
      c.fillStyle=css(mix(INK,body,.35));
      c.beginPath();trace(c,[[x-w*.3,y-h*.68],[x-w*.18,y-h*1.12],[x+w*.17,y-h*1.12],[x+w*.32,y-h*.68]]);c.fill();
      c.fillStyle=css(INK);
      for (const wheel of [-.29,.29]) { c.beginPath();c.arc(x+w*wheel,y-h*.1,h*.2,0,TURN);c.fill(); }
    }

    function streetLights() {
      for (const road of ROADS) {
        if (road-CAMERA.y<12 || (road>FAR)!==back) continue;
        const k=focal/(road-CAMERA.y);
        for (let x=-380;x<=380;x+=38) {
          const at:Point=[x+road%38,road+5.6],[px,py]=project(at);
          if (px<-60 || px>W+60) continue;
          glow(c,px,py,9*k,[255,205,110],.26*dusk);
          glow(c,px,project(at,6.4)[1],min(26,2*k),[255,226,150],.8*dusk);
        }
      }
    }
  }
}
