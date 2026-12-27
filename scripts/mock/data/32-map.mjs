// What the 3D map draws: overlay tiles for the mock district, its lots, and the roof saved for each address. The roofs come from
// addr's own tool, which reads the tiles, the addresses and the CRM's corrected roofs. The one part of a roof that the
// tool works out from aerial photos, its separate faces, is drawn here from the shape of the house.
import { copyFileSync,readFileSync,rmSync,writeFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";

export const about="map tiles, lots and address roofs";
const shape={gable:"gabled",hip:"hipped","hip-and-valley":"hipped","dutch-gable":"hipped",flat:"flat",skillion:"flat"};

/** The faces of a plain roof over a rectangle, in metres from its middle. Corners meet exactly, as the reviews expect. */
function faces({ring_meters:ring,eave_height:eave,ridge_height:ridge,roof_type:type}) {
  const [w,d]=[0,1].map(i=>Math.max(...ring.map(p=>p[i]))-Math.min(...ring.map(p=>p[i])));
  const tall=d>=w,a=(tall ? w : d)/2,b=(tall ? d : w)/2,rise=ridge-eave,inset=type==="hipped" ? Math.min(a,b*.8) : 0;
  const p=(across,along,z)=>({xy:(tall ? [across,along] : [along,-across]).map(v=>+v.toFixed(5)),z:+z.toFixed(5)});
  const low=[p(-a,-b,eave),p(a,-b,eave),p(a,b,eave),p(-a,b,eave)],r1=p(0,-b+inset,ridge),r2=p(0,b-inset,ridge),side=Math.atan2(rise,a)*180/Math.PI,end=Math.atan2(rise,inset || 1)*180/Math.PI;
  const face=(points,area,slope,azimuth)=>({ring:points.map(q=>q.xy),z:points.map(q=>q.z),area_m2:+area.toFixed(1),slope_deg:+slope.toFixed(1),pitch_deg:+slope.toFixed(1),azimuth_deg:azimuth,kind:"main_pitch"});
  if (type==="flat" || rise<.3) return {parts:[face(low,4*a*b,0,0)],lines:[]};
  const long=a*(2*b-inset),parts=[face([low[1],low[2],r2,r1],long,side,90),face([low[3],low[0],r1,r2],long,side,270)];
  if (inset) parts.push(face([low[0],low[1],r1],a*inset,end,180),face([low[2],low[3],r2],a*inset,end,0));
  const line=(kind,m,n)=>({kind,line_meters:[m.xy,n.xy],line_z:[m.z,n.z]});
  return {parts,lines:[line("ridge",r1,r2),...inset ? [[low[0],r1],[low[1],r1],[low[2],r2],[low[3],r2]].map(([m,n])=>line("hip",m,n)) : []]};
}

export async function build({data,extra,python,world}) {
  const {homes,at,bounds}=world,shapes=[],seen=new Set();
  const add=(layer,type,points,from,props={})=>shapes.push({layer,type,points,from,props});
  const crown=(x,y,r)=>{const ring=Array.from({length:12},(_,i)=>at(x+r*(1+.12*Math.sin(i*2.4))*Math.cos(i*Math.PI/6),y+r*(1+.12*Math.cos(i*3.1))*Math.sin(i*Math.PI/6)));return [...ring,ring[0]];};
  for (const h of homes) {
    const key=h.lotKey ?? h.uuid;
    if (seen.has(key)) continue; // Twelve units share one building.
    seen.add(key);
    if (h.house) {
      const {w,h:deep,height,pitch,roof,ring,area}=h.house,run=Math.min(w,deep)/2,flat=shape[roof]==="flat",eave=+Math.max(2.4,flat ? height-.3 : height-run*Math.tan(pitch*Math.PI/180)).toFixed(1),ridge=+Math.max(height,eave).toFixed(1);
      const known=shape[roof] ? {roof_type:shape[roof],eave_height:eave,ridge_height:ridge,ridge_angle:deep>=w ? 90 : 0} : {};
      add("building","polygon",ring,12,{source:"mock",height:ridge,render_height:ridge,area_m2:area,kind:h.kind==="units" ? "apartments" : "house",...known});
    }
    if (h.shed) add("building","polygon",h.shed.ring,14,{source:"mock",height:2.6,render_height:2.6,area_m2:+(h.shed.w*h.shed.h).toFixed(1),kind:"shed",roof_type:"flat",eave_height:2.5,ridge_height:2.6,ridge_angle:0});
    for (const t of h.trees) add("tree","polygon",crown(t.x,t.y,t.radius),13,{source:"mock",kind:"tree",height:t.height,render_height:t.height,min_height:1.8,render_min_height:1.8,area_m2:+(Math.PI*t.radius**2).toFixed(1)});
  }
  for (let row=0;row<9;row++) add("transportation","line",[at(-136,(row-4)*92-5),at(136,(row-4)*92-5)],12,{class:"minor"});
  add("transportation","line",[at(-124,-419),at(-124,369)],8,{class:"primary"});
  add("park","polygon",[at(112,-60),at(139,-60),at(139,110),at(112,110),at(112,-60)],10,{class:"park",name:"Made Up Reserve"});
  add("water","polygon",crown(125,20,9),12,{class:"pond"});
  data("cohorts","x"); // The roof reviews list this folder, and stop without it.
  const source=data("map-shapes.json"),tiles=data("australia_tiles.mbtiles"),out=extra("public/address-roofs.json");
  for (const end of ["","-wal","-shm"]) rmSync(tiles+end,{force:true});
  writeFileSync(source,JSON.stringify({bounds,shapes}));
  await python("scripts.mock.data.map_tiles",[source,tiles]);
  // The tool takes the first copy of a building it meets, so it is given the closest zoom alone.
  const close=data("map-close.mbtiles");
  copyFileSync(tiles,close);
  const db=new DatabaseSync(close);db.exec("PRAGMA journal_mode=DELETE; DELETE FROM tiles WHERE zoom_level<16");db.close();
  await python("scripts.ml.addresses",["--tiles",close,"--db",data("australia_geo.db"),"--bbox="+bounds.join(","),"--out",out,"--format","json","--max-distance-m","6"]);
  for (const file of [source,close,close+"-wal",close+"-shm"]) rmSync(file,{force:true});
  // The answer the lot service would give. It's one file, so every part of the map gets every lot.
  const lots=[...new Map(homes.filter(h=>h.lot).map(h=>[h.lotKey,h])).values()];
  writeFileSync(extra("public/mock/parcels/query"),JSON.stringify({type:"FeatureCollection",features:lots.map((h,i)=>({type:"Feature",id:i+1,geometry:{type:"Polygon",coordinates:[h.lot]},properties:{
    OBJECTID:i+1,parcel_pfi:800001+i,parcel_spi:i%9 ? (i+1)+"\\MOCK1" : "",parcel_lot_number:i%9 ? String(i+1) : "",parcel_plan_number:i%9 ? "MOCK1" : "",parcel_status:"A",parv_status:"A",parv_z_level:"G",parv_horiz_pos_uncertainty:i%5 ? .5 : null,parv_ufi_created:Date.parse(world.daysAgo(900+i))}}))}));
  const roofs=JSON.parse(readFileSync(out,"utf8"));
  // One in seven has no faces, as when a photo was too poor to read.
  for (const r of roofs) if (r.address_id%7 || r.boundary_source==="crm" || r.address_id===29790) r.rooflines={pipeline_version:1,geometry_source:"mock",height_source:"mock",...faces(r)};
  writeFileSync(out,JSON.stringify(roofs));
}
