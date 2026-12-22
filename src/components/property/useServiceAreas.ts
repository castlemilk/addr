import { useCallback, useMemo, useState } from "react";
import type { LayerSpecification, Map as MapLibreMap } from "maplibre-gl";
import { usePropertyMapLayer } from "./usePropertyMapLayer";
import { changeQuery } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import type { AreaSummary } from "@/lib/service-areas";
import { areaRole, areaShapes, type AreaMap, type AreaRole } from "@/lib/service-area-view";
import { useEvidence } from "@/lib/sites/client";

export function useServiceAreas(uuid?:string,data?:AreaSummary) {
  const [mode,setMode]=useState<AreaRole>();
  const restoreAreas=useCallback((params:URLSearchParams)=>setMode(areaRole(params.get("serviceArea"))),[]);
  const choose=useCallback((role?:AreaRole)=>{
    setMode(role);
    changeQuery({serviceArea:role??null},true);
  },[]);
  const request=useEvidence<AreaMap>(mode && uuid && data ? propertyPath("layer",uuid,"providers")+"?limit=100" : undefined);
  const mapped=request.data;
  const stale=mapped && (mapped.uuid!==uuid || mapped.serviceAreas?.version!==data?.version ||
    mapped.features.length!==data?.areas.length || mapped.features.some((f,i)=>{
      const row=f.properties.serviceArea;
      const expected=data?.areas[i];
      return f.properties.addressUuid!==uuid || !expected || row?.id!==expected.id ||
        row.layer!==expected.layer || row.relation!==expected.relation || row.role!==expected.role;
    }));
  const current=stale ? undefined : mapped;
  const shapes=useMemo(()=>current && mode && areaShapes(current,mode),[current,mode]);
  return {mode,data,choose,restoreAreas,shapes,current,stale,pending:request.pending,error:request.error,retry:request.retry};
}

export type AreaControl=ReturnType<typeof useServiceAreas>;

const source="service-areas";
const layers:LayerSpecification[]=[
  {id:"service-area-fill",type:"fill",source,filter:["==",["geometry-type"],"Polygon"],
    paint:{"fill-antialias":false,"fill-color":["get","colour"],"fill-opacity":.26}},
  {id:"service-area-casing",type:"line",source,filter:["==",["geometry-type"],"LineString"],
    paint:{"line-color":"#ffffff","line-width":5}},
  {id:"service-area-boundary",type:"line",source,filter:["==",["geometry-type"],"LineString"],
    paint:{"line-color":["get","colour"],"line-width":2.5,"line-dasharray":[4,2]}},
];

export function useServiceAreaLayer(map:MapLibreMap|null,data:AreaControl["shapes"]) {
  usePropertyMapLayer(map,data,source,layers,"Service areas © State of Victoria","under");
}
