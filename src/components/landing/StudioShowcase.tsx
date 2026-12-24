import Link from "next/link";
import { ArrowUpRight, Box, Mountain, MoveHorizontal, RotateCcw, RotateCw, Scan, Sun, Waypoints } from "lucide-react";
import { useId, useRef, useState } from "react";
import { downhill, ELEVATION_SOURCE, profileDrop, type Transect } from "@/lib/elevation";
import { explorerLink, SAMPLE_ADDRESS } from "@/lib/explorer/street";
import { drawModel, surfaces } from "@/lib/landing-model";
import example from "./cambridge.json";
import styles from "./showcase.module.css";

export type SampleSlope = { grade:number; bearing:number; street?:Transect };

const views = [
  { label: "3D model", icon: Box }, { label: "Roof plan", icon: Scan }, { label: "Wireframe", icon: Waypoints },
  { label:"Slope", icon:Mountain },
];
const { faces, ridges, metrics } = example;
export default function StudioShowcase({ href, showPhoto, slope }: { href: string; showPhoto: boolean; slope?:SampleSlope }) {
  const [mode, setMode] = useState(0);
  const [angle, setAngle] = useState(3);
  const [light, setLight] = useState(-54);
  const wire = mode === 2, plan = mode === 1;
  const drag = useRef<{ origin: number; angle: number } | null>(null);
  const key = useId();
  const height = Math.round(63 - 42 * (light / 80) ** 2);
  const scene = drawModel(angle, plan ? 90 : mode===3 ? 14 : 39, { azimuth:-light,height:63 - 42 * (light / 80) ** 2 }, slope);
  const street=slope?.street;
  const drop=street ? profileDrop(street) : 0;
  const { polygon, projected } = scene;
  const direction = light < -12 ? "Morning" : light > 12 ? "Afternoon" : "Midday";
  return <section id="studio" aria-labelledby="studio-heading" data-daylight="night" className={styles.studio}>
    <div className={styles.layout}>
      <div className={styles.description}>
        <h2 id="studio-heading">From roof outline to 3D model</h2>
        <p>Follow the eaves from above, then turn the model to see how each roof face slopes. Move the sun to see which side of the building falls into shade.</p>
        <dl className={styles.measures}>
          <div><dt>Footprint</dt><dd>{metrics.plan} m²</dd></div>
          <div><dt>Roof surface</dt><dd>{metrics.surface} m²</dd></div>
          <div><dt>Peak height</dt><dd>{metrics.peak} m</dd></div>
          <div><dt>Mean pitch</dt><dd>{metrics.pitch}°</dd></div>
        </dl>
        {slope && <Link className={styles.slope} href={explorerLink(SAMPLE_ADDRESS,"elevation")}>
          <Mountain size={23} aria-hidden/>
          <span><b>{slope.grade.toFixed(1)}% slope toward {downhill(slope.bearing)}</b>
            {street && <span>{Math.abs(drop).toFixed(1)} m {drop>0 ? "fall" : "rise"} over {street.length.toFixed(1)} m from the front boundary</span>}
          </span>
          <ArrowUpRight size={18} aria-hidden/>
        </Link>}
        <div className={styles.studioLinks}>
          <Link className={styles.action} href={href+"&studio=1"+(slope ? "&elevation=1" : "")}>Open 3D Studio <ArrowUpRight size={18} aria-hidden /></Link>
          {slope && <Link href={explorerLink(SAMPLE_ADDRESS,"elevation")+"&section=1&runoff=1"}>Street section and runoff <ArrowUpRight size={17} aria-hidden /></Link>}
          {showPhoto && <Link href={`${href}&studio=photo`}>Check aerial outline <ArrowUpRight size={17} aria-hidden /></Link>}
        </div>
        <small>Saved roof at 27 Cambridge Road, Mooroolbark. Dimensions are estimates. Sunlight is illustrative.
          {slope && <> The ground follows a plane fitted to <a href={ELEVATION_SOURCE} target="_blank" rel="noreferrer">Vicmap Elevation</a> from the 1970s–80s.</>}
        </small>
      </div>
      <div className={styles.viewer}>
        <div role="group" aria-label="Model view" className={styles.mode}>
          {views.slice(0,slope ? 4 : 3).map(({ label, icon: Icon }, i) => <button key={label} aria-pressed={mode === i}
            onClick={() => { setMode(i); if (slope && i===3) setAngle(slope.bearing-90); }}><Icon size={17} aria-hidden/>{label}</button>)}
        </div>
        <svg viewBox="0 0 760 426" role="img" className={styles.scene}
          aria-label={`${views[mode].label} of the eleven roof faces at 27 Cambridge Road, with ${direction.toLowerCase()} light`}
          onPointerDown={e => {
            if (!e.isPrimary || e.button !== 0) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            drag.current = { origin: e.clientX, angle };
          }} onPointerMove={e => {
            if (!drag.current || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
            const delta = (e.clientX - drag.current.origin) * 260 / e.currentTarget.getBoundingClientRect().width;
            setAngle(Math.round(drag.current.angle + delta) % 360);
          }} onLostPointerCapture={() => { drag.current = null; }}>
          <defs>
            <radialGradient id={key + "-grid"}><stop offset=".35" stopColor="white"/><stop offset="1" stopColor="white" stopOpacity={0}/></radialGradient>
            <mask id={key + "-fade"}><rect width="760" height="426" fill={`url(#${key}-grid)`}/></mask>
            <pattern id={key + "-perforation"} width="5" height="5" patternUnits="userSpaceOnUse">
              <circle cx="1" cy="1" r=".8" fill="#ffffff" opacity=".8"/>
            </pattern>
          </defs>
          <g mask={`url(#${key}-fade)`}>
            <path d={scene.gridPath} stroke="#575196" opacity=".64"/>
            <path d={scene.line([-45,0,0],[45,0,0]) + scene.line([0,-45,0],[0,45,0])} stroke="#8f8bc9" strokeDasharray="7 3"/>
          </g>
          <g fill="#07061a" opacity={wire ? .36 : .83}>
            {surfaces.map((f,i) => <polygon key={i} points={polygon(f, scene.shadow)}/>)}
          </g>
          <g strokeLinecap="round" strokeLinejoin="round" stroke={wire ? "#8fd0ff" : "#c3b8f5"}>
            {!plan && scene.backToFront.map(f => <polygon key={f[0]} points={polygon(f)}
              fill={wire ? "none" : projected[f[0]][0] < projected[f[1]][0] ? "#6b64ad" : "#4b4590"} />)}
            <g strokeWidth={wire ? 1.6 : 2} stroke={wire ? "#8fd0ff" : "#ffb8a3"}>
              {faces.map((f,i) => <polygon key={i} points={polygon(f)}
                fill={wire ? "#2b286866" : `hsl(11 68% ${(16 + scene.lit(f) * 52).toFixed(1)}%)`}/>)}
            </g>
            {!wire && <g fill={`url(#${key}-perforation)`} opacity=".42" stroke="none">
              {faces.map((f,i) => <polygon key={i} points={polygon(f)} />)}
            </g>}
            <g stroke={wire ? "#ffd21f" : "#fff4d6"} strokeWidth="3.5">
              {ridges.map((ridge,i) => <polyline key={i} points={polygon(ridge)}/>)}
            </g>
            {Array.from(new Set(faces.flat())).map(i => <circle key={i} cx={projected[i][0]} cy={projected[i][1]}
              r={wire ? 4.5 : 3.3} fill="#1e1b48" strokeWidth="1.6" stroke="#ffffff"/>)}
          </g>
          <g fill="#b9b6e2" transform="translate(694 62)" fontFamily="var(--font-funnel-display)" fontSize="15">
            <circle r="27" fill="none" stroke="#8f8bc9" opacity=".55"/>
            <g transform={`rotate(${-angle})`}>
              <path d="M0 -17 8 12 0 7 -8 12Z"/><path d="M0 -17 V7 L-8 12Z" fill="#575196"/>
              <text y="-33" textAnchor="middle" transform={`rotate(${angle} 0 -38)`}>N</text>
            </g>
          </g>
        </svg>
        <div className={styles.orbit}>
          <button aria-label="Rotate sample left" onClick={() => setAngle(a => a-25)}><RotateCcw size={17}/></button>
          <span><MoveHorizontal aria-hidden size={17}/>Drag to rotate</span>
          <button aria-label="Rotate sample right" onClick={() => setAngle(a => a+25)}><RotateCw size={17}/></button>
        </div>
        <label className={styles.daylight}>
          <Sun size={19} aria-hidden /><span>Sun position</span>
          <input type="range" aria-label="Sun position" min={-80} max={80} value={light}
            aria-valuetext={`${direction}, ${height} degrees above the horizon`}
            onChange={e => setLight(e.target.valueAsNumber)} />
          <span>{direction} · {height}°</span>
        </label>
      </div>
    </div>
  </section>;
}
