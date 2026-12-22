import type { Mark } from "@/lib/survey-marks";
import type { ScenePoint } from "@/lib/scene-types";

// Coordinates here are screen pixels. Keep the endpoints at their actual
// positions, with names outside the segment and the geodesic length halfway.
export default function SurveyLocator({mark,pin,point,compact}:{
  mark:Mark; pin:ScenePoint; point:ScenePoint; compact:boolean;
}) {
  const [x,y]=pin,[u,v]=point;
  if (compact) return <g pointerEvents="none">
    <circle cx={x} cy={y} r={4.5} stroke="white" strokeWidth={1.5} fill="#a83722"/>
    <rect x={u-4} y={v-4} width={8} height={8} transform={`rotate(45 ${u} ${v})`} fill="#393580" stroke="white" strokeWidth={1.5}/>
  </g>;
  const direction=v<y ? -1 : 1;
  const title=mark.name.replace(/^.+ (PM [0-9]+)$/,"$1");
  const distance=mark.distanceM.toFixed(1)+" m";
  const wide=title.length>8 ? 44 : 34;
  return <g pointerEvents="none" textAnchor="middle" fontWeight={650} fontSize={12}>
    <title>{mark.name} · {distance} from the address pin</title>
    <line x1={x} y1={y} x2={u} y2={v} stroke="white" strokeWidth={4} strokeOpacity={0.94}/>
    <line x1={x} y1={y} x2={u} y2={v} stroke="#3d367f" strokeWidth={2} strokeDasharray="6 4"/>
    <g data-plan-pin="" transform={`translate(${x},${y})`}>
      <circle r={8} stroke="white" strokeWidth={2.5} fill="#a83722"/>
      <rect x={-17} y={-direction*26-11} width={34} height={22} rx={5} fill="#993520"/>
      <text y={-direction*26+4} fill="white">Pin</text>
    </g>
    <g data-plan-mark={mark.ufi} transform={`translate(${u},${v})`}>
      <rect x={-8} y={-8} width={16} height={16} rx={3} transform="rotate(45)" fill="#393580" stroke="white" strokeWidth={2}/>
      <circle r={3} fill="white"/>
      <rect x={-wide} y={direction*27-11} width={wide*2} height={22} rx={5} fill="#393580"/>
      <text y={direction*27+4} fill="white">{title}</text>
    </g>
    <g data-plan-distance="" transform={`translate(${(x+u)/2},${(y+v)/2})`}>
      <rect x={-33} y={-12} width={66} height={24} rx={6} fill="white" stroke="#393580"/>
      <text y={4} fill="#262259">{distance}</text>
    </g>
  </g>;
}
