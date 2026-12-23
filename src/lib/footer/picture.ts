import { createStreet, sunAt } from "./street";

const DARK=-3; // sun height in degrees where the footer turns to night
const isNight=(hour:number)=>sunAt(hour).altitude<DARK;

/** How far the sun wanders by itself: the day while it is up, the night once it has set. */
export function span(night:boolean):[number,number] {
  if (!night) {
    let from=5,to=22;
    while (sunAt(from).altitude<-1.5) from+=.1;
    while (sunAt(to).altitude<-1.5) to-=.1;
    return [from,to];
  }
  let from=17;
  while (sunAt(from).altitude>DARK-1) from+=.1;
  return [from,28.6];
}

type Change=(hour:number,night:boolean)=>void;
export const FIRST=5,LAST=22;

/** Runs the street in a canvas: its size, its clock and the hour. It draws only while someone can see it. */
export class StreetPicture {
  private draw=createStreet((width,height)=>Object.assign(document.createElement("canvas"),{width,height}));
  private size={width:0,height:0,top:0,ratio:1};
  private range:[number,number]=[FIRST,LAST];
  private phase=0;
  private time=8;
  private pan=0;
  private target=0;
  private hold=0; // seconds to wait after a drag before the sun moves on
  private request=0;
  private last=0;
  private slow=0;
  private lean=1;
  private seen=false;
  private told="";
  private resize:ResizeObserver;
  private watch:IntersectionObserver;

  constructor(private box:HTMLElement,private text:HTMLElement,private canvas:HTMLCanvasElement,
    private context:CanvasRenderingContext2D,private hour:number,private moving:boolean,private change:Change) {
    this.aim(hour);
    this.resize=new ResizeObserver(this.measure);
    this.resize.observe(box);
    this.resize.observe(text);
    this.watch=new IntersectionObserver(entries=>{
      this.seen=entries[entries.length-1].isIntersecting;
      this.wake();
    });
    this.watch.observe(box);
    document.addEventListener("visibilitychange",this.wake);
  }

  dispose() {
    cancelAnimationFrame(this.request);
    this.resize.disconnect();
    this.watch.disconnect();
    document.removeEventListener("visibilitychange",this.wake);
  }

  /** The hour on a clock that runs past midnight, so a drag can start from it. */
  get now() { return this.hour; }

  seek(hour:number) {
    this.aim(Math.max(FIRST,Math.min(LAST,hour)));
    this.hold=6;
    this.paint();
  }

  look(target:number) { this.target=target; }

  move(moving:boolean) {
    this.moving=moving;
    this.wake();
  }

  private aim(hour:number) {
    this.range=span(isNight(hour));
    const [from,to]=this.range;
    this.phase=Math.asin(Math.max(-1,Math.min(1,(hour*2-from-to)/(to-from))));
    this.hour=hour;
  }

  private measure=()=>{
    const box=this.box.getBoundingClientRect(),{width,height}=box;
    if (!width || !height) return;
    const ratio=Math.min(window.devicePixelRatio || 1,width<700 ? 2 : 1.5)*this.lean;
    this.size={width,height,ratio,top:this.text.getBoundingClientRect().bottom-box.top};
    this.canvas.width=Math.round(width*ratio);
    this.canvas.height=Math.round(height*ratio);
    this.paint();
  };

  private paint() {
    const {width,height,ratio}=this.size,hour=this.hour%24,night=isNight(hour);
    const quarter=Math.round(hour*4)/4,state=quarter+" "+night;
    if (state!==this.told) {
      this.told=state;
      this.change(quarter,night);
    }
    if (!width) return;
    this.context.setTransform(ratio,0,0,ratio,0,0);
    this.context.clearRect(0,0,width,height);
    this.draw(this.context,{...this.size,hour,time:this.time,pan:this.pan});
  }

  private wake=()=>{
    if (this.request || !this.seen || !this.moving || document.hidden) return;
    this.last=0;
    this.request=requestAnimationFrame(this.tick);
  };

  private tick=(now:number)=>{
    this.request=0;
    if (!this.seen || !this.moving || document.hidden) return;
    this.request=requestAnimationFrame(this.tick);
    const passed=this.last ? now-this.last : 0;
    if (this.last && passed<32) return;
    this.last=now;
    if (!passed) return;
    const seconds=Math.min(.1,passed/1000);
    this.time+=seconds;
    this.pan+=(this.target-this.pan)*Math.min(1,seconds*3);
    if (this.hold>0) this.hold-=seconds;
    else {
      const [from,to]=this.range;
      this.phase+=seconds*(to>24 ? .042 : .03);
      this.hour=(from+to)/2+Math.sin(this.phase)*(to-from)/2;
    }
    const started=performance.now();
    this.paint();
    // Draw fewer pixels on a machine that can't keep up.
    this.slow=performance.now()-started>22 || passed>75 ? this.slow+1 : Math.max(0,this.slow-.5);
    if (this.slow>20 && this.lean>.55) {
      this.slow=0;
      this.lean*=.8;
      this.measure();
    }
  };
}
