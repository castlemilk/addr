"use client";

import { useEffect, useMemo, useRef } from "react";
import type { FeatureCollection } from "geojson";
import type { LayerSpecification, Map as PropertyMap, MapMouseEvent } from "maplibre-gl";
import { usePropertyMapLayer } from "../property/usePropertyMapLayer";
import { formatReading } from "../../lib/records/types";
import { vertices } from "../../lib/annotations/model";
import type { MapChecks } from "./useMapChecks";

const source = "property-observations";
const layers:LayerSpecification[] = [
  {id:"observed-fill",type:"fill",source,filter:["==","$type","Polygon"],paint:{
    "fill-color":["case",["get","observed"],"#f59a52","#00baa5"],"fill-opacity":.2}},
  {id:"observed-line",type:"line",source,filter:["!=","$type","Point"],paint:{
    "line-color":["case",["get","observed"],"#ff8c39","#00baa5"],
    "line-width":["case",["get","selected"],3.5,2]}},
  {id:"observed-points",type:"circle",source,filter:["==","$type","Point"],paint:{
    "circle-color":["case",["get","observed"],"#ff8231","#00ab96"],"circle-stroke-color":"#ffffff",
    "circle-stroke-width":2,"circle-radius":["case",["get","selected"],7,5]}},
];

export function pickCheck(map:PropertyMap,event:MapMouseEvent,control?:MapChecks) {
  if (!control?.data?.readings.length) return false;
  const ids = layers.filter(l => map.getLayer(l.id)).map(l=>l.id);
  if (!ids.length) return false;
  const hits = map.queryRenderedFeatures(event.point,{layers:ids});
  const field = hits.find(f=>f.properties?.key !== control.selected?.key) || hits[0];
  if (!field || !control.data.readings.some(r=>r.key===field.properties.key)) return false;
  control.set(true,String(field.properties.key));
  return true;
}

export default function CheckLayer({map,control}:{map:PropertyMap|null;control?:MapChecks}) {
  const {data,selected} = control ?? {};
  const features = useMemo<FeatureCollection|undefined>(() => {
    if (!data?.readings.length) return;
    return {type:"FeatureCollection",features:data.readings.flatMap(row => {
      const geometry = row.reviewed?.geometry || row.geometry;
      return geometry ? [{type:"Feature" as const,geometry,properties:{
        key:row.key,observed:!!row.reviewed?.geometry,selected:selected?.key === row.key}}] : [];
    })};
  },[data,selected]);
  usePropertyMapLayer(map,features,source,layers,"Fieldwork · human-reviewed observations","over");
  const tag = useRef<HTMLDivElement>(null);
  const geometry = selected?.reviewed?.geometry || selected?.geometry;
  useEffect(() => {
    const node = tag.current;
    if (!node || !geometry || !map) return;
    const points = vertices(geometry);
    if (!points.length) return;
    const centre = points.reduce(([sx,sy],[x,y])=>[sx+x/points.length,sy+y/points.length],[0,0]);
    const render = () => {
      const p = map.project([centre[0],centre[1]]);
      const {clientWidth:w,clientHeight:h} = map.getContainer();
      node.hidden = p.x<0 || p.x>w || p.y<0 || p.y>h;
      node.style.transform = `translate(${p.x}px,${p.y}px) translate(-50%,calc(-100% - 13px))`;
    };
    render();map.on("render",render);
    return () => {map.off("render",render);};
  },[geometry,map]);
  if (!map || !geometry || !selected?.reviewed) return null;
  return <div ref={tag} className="property-check-tag" data-observed={!!selected.reviewed.geometry}>
    <span>{selected.reviewed.geometry ? "Observed" : "Source shape"} · {selected.label}</span>
    <b>{formatReading(selected,selected.reviewed.value)}</b>
  </div>;
}
