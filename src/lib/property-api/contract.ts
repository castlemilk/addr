import { byAddress, LAYERS, METRICS, overlapBands, type Metric } from "../explorer/types";
import { defaults, examples, scenarioLink, type Settings } from "../scenarios/types";

export const root="/api/v1";
export const layers={lot:"Lot boundary",street:LAYERS.street,elevation:LAYERS.elevation,roofs:LAYERS.roofs,
  trees:LAYERS.trees,ground:LAYERS.ground,objects:LAYERS.objects,survey:LAYERS.survey,planning:"Flood planning controls"};
export type ApiLayer=keyof typeof layers;
export const metricInfo=(metric:Metric)=>{
  const [label,unit,meaning]=METRICS[metric];
  return {metric,label,unit,meaning,siteGrouping:!byAddress(metric)};
};
export const catalog={
  version:"1",openapi:root+"/openapi.json",search:root+"/search?q=27%20Cambridge%20Road",compare:root+"/compare?metric=grade",
  layers,metrics:(Object.keys(METRICS) as Metric[]).map(metricInfo),
  examples:examples.map(e=>({...e,place:"Mooroolbark, Victoria",settings:defaults[e.scenario],
    property:root+"/properties/"+e.uuid,api:root+"/properties/"+e.uuid+"/scenarios/"+e.scenario,
    explore:scenarioLink(e,e.scenario)})),
  mcp:{server:"addr-properties",transport:"stdio",guide:"https://github.com/castlemilk/addr/blob/main/docs/design/property-api.md"},
  conventions:{
    coordinates:"WGS84 longitude, latitude. Local grids use metres east and north of origin.",
    height:"Ground in metres above Australian Height Datum (AHD). Object heights in metres above their base.",
    grid:"North-up, row-major from the north-west corner. Cell centres are offset by half a step. Null is masked.",
    missing:"Missing data is unknown. Empty feature lists alone cannot establish absence.",
    scenarios:"Exploratory geometry only. No flood, temperature or wind forecasts.",
  },
};

export class RequestFault extends Error {
  constructor(readonly status:number, readonly code:string, message:string) { super(message); }
}
export function invalid(message:string):never { throw new RequestFault(400,"invalid_request",message); }
export function unavailable(message:string):never { throw new RequestFault(422,"unavailable",message); }

const prop="/properties/{key}";
const key={type:"string",pattern:"^(?:[1-9][0-9]{0,14}|vicmap-addr-[1-9][0-9]{0,14}|[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})$",
  description:"Use the UUID from search, a vicmap-addr-PFI or a positive local row ID."};
const page={
  limit:{type:"integer",minimum:1,maximum:100,default:25},
  offset:{type:"integer",minimum:0,maximum:1000000,default:0},
};
const series={type:"boolean",default:false,description:"Include a short series over water levels, hours or wind bearings."};
const trees={type:"boolean",default:true,description:"Include estimated crowns as opaque screens."};
const parameters={
  search:{
    q:{type:"string",minLength:1,maxLength:128,description:"Street, locality or unit. Choose a result by UUID."},
    limit:{type:"integer",minimum:1,maximum:12,default:8},
    lat:{type:"number",minimum:-90,maximum:90,description:"Optional origin for ranking. Supply with lon."},
    lon:{type:"number",minimum:-180,maximum:180,description:"Optional origin for ranking. Supply with lat."},
  },
  compare:{
    metric:{type:"string",enum:Object.keys(METRICS)},
    suburb:{type:"string",minLength:1,maxLength:80,default:"MOOROOLBARK",description:"Exact locality, ALL for the local index, or MOOROOLBARK-VICMAP for the separate district register."},
    min:{type:"number"},max:{type:"number"},
    group:{type:"string",enum:["address","site"],default:"address",description:"Use site to collapse addresses with the same measured site. Only available for site measurements."},
    overlap:{type:"string",enum:["any",...Object.keys(overlapBands)],description:"For planningOverlap only. Any means strictly positive overlap, including tiny boundary clips."},
    order:{type:"string",enum:["asc","desc"],default:"desc"},...page,
  },
  layer:page,
  flood:{series,rise:{type:"number",minimum:0,maximum:5,default:defaults.flood.rise,description:"Metres above the lot's estimated low ground."}},
  heat:{series,season:{type:"string",enum:["summer","winter"],default:defaults.heat.season},
    hour:{type:"number",minimum:8,maximum:17,default:defaults.heat.hour,description:"Decimal hours in Melbourne local time on 15 January or 15 July."},trees},
  wind:{series,bearing:{type:"number",minimum:0,maximum:359.99,default:defaults.wind.bearing,description:"Wind from this bearing, degrees clockwise from true north."},trees},
};
type Rule={type:string;minimum?:number;maximum?:number;minLength?:number;maxLength?:number;enum?:string[];default?:string|number|boolean};
const required=["q","metric"];
export type Operation=keyof typeof parameters|"catalog"|"openapi"|"property"|"model"|"terrain";
type Endpoint={name:Operation;path:string;summary:string;response:string};
export const endpoints:Endpoint[]=[
  {name:"catalog",path:"/",summary:"Browse layers, metrics, examples and units",response:"Catalog"},
  {name:"openapi",path:"/openapi.json",summary:"Read this API contract",response:"Document"},
  {name:"search",path:"/search",summary:"Search installed address registers",response:"Search"},
  {name:"compare",path:"/compare",summary:"Rank addresses with a measured value",response:"Comparison"},
  {name:"property",path:prop,summary:"Read a property, its evidence, profiles and links",response:"Property"},
  {name:"layer",path:prop+"/layers/{layer}",summary:"Get a layer as paged WGS84 GeoJSON",response:"Layer"},
  {name:"model",path:prop+"/model",summary:"Read the selected closed roof, wall and base mesh",response:"Model"},
  {name:"terrain",path:prop+"/terrain",summary:"Get a masked grid of the lot's ground heights",response:"Terrain"},
  {name:"flood",path:prop+"/scenarios/flood",summary:"Compare mapped planning controls with a connected water level",response:"Scenario"},
  {name:"heat",path:prop+"/scenarios/heat",summary:"Explore direct sun and tree shade",response:"Scenario"},
  {name:"wind",path:prop+"/scenarios/wind",summary:"Measure geometric exposure in an upwind sector",response:"Scenario"},
];

function rules(name:Operation):Record<string,Rule> {
  return Object.hasOwn(parameters,name) ? parameters[name as keyof typeof parameters] : {};
}

/** Runtime validation and OpenAPI use the same bounds, defaults and route table. */
export function request(path:string[],params:URLSearchParams) {
  const endpoint=endpoints.find(e=>{
    const parts=e.path.split("/").filter(Boolean);
    return parts.length===path.length && parts.every((p,i)=>p.startsWith("{") || path[i]===p);
  });
  if (!endpoint) throw new RequestFault(404,"unknown_route","See "+root+" for supported operations.");
  const {name}=endpoint;
  const id=path[1];
  if (id && !new RegExp(key.pattern).test(id)) invalid("Use an exact UUID or local address ID from search.");
  const layer=path[3] as ApiLayer;
  if (name==="layer" && !Object.hasOwn(layers,layer)) invalid("Choose a layer listed by "+root+".");
  return {name,id,layer,values:parseOptions(name,params)};
}

export function parseOptions(name:Operation,params:URLSearchParams) {
  const options=rules(name);
  const values:Record<string,string|number|boolean|undefined>={};
  for (const k of params.keys()) {
    if (!Object.hasOwn(options,k)) invalid("Unexpected parameter for "+name+".");
    if (params.getAll(k).length!==1) invalid("Supply "+k+" only once.");
  }
  for (const [k,rule] of Object.entries(options)) {
    const raw=params.get(k)?.trim();
    if (raw===undefined) {
      if (required.includes(k)) invalid("Supply "+k+".");
      if (rule.default!==undefined) values[k]=rule.default;
    } else if (rule.type==="string") {
      if (!raw || raw.length>(rule.maxLength ?? 128) || (rule.enum && !rule.enum.includes(raw))) invalid("Invalid "+k+".");
      values[k]=raw;
    } else if (rule.type==="boolean") {
      if (raw!=="true" && raw!=="false") invalid("Use true or false for "+k+".");
      values[k]=raw==="true";
    } else {
      const value=Number(raw);
      if (!/^-?(?:\d+(?:\.\d+)?|\.\d+)$/.test(raw) || !Number.isFinite(value) ||
          (rule.type==="integer" && !Number.isSafeInteger(value)) ||
          value<(rule.minimum ?? -Infinity) || value>(rule.maximum ?? Infinity)) invalid("Invalid "+k+".");
      values[k]=value;
    }
  }
  if (name==="search" && (values.lat==null)!==(values.lon==null)) invalid("Supply both lat and lon.");
  if (name==="compare" && values.group==="site" && byAddress(values.metric as Metric)) invalid("This metric is address-specific.");
  if (values.overlap!=null && values.metric!=="planningOverlap") invalid("Use overlap with planningOverlap only.");
  if (typeof values.min==="number" && typeof values.max==="number" && values.min>values.max) invalid("min cannot exceed max.");
  return values;
}

export function settings(name:"heat"|"wind"|"flood",values:ReturnType<typeof request>["values"]):Settings {
  if (name==="flood") return {scenario:name,rise:Number(values.rise)} as const;
  const trees=values.trees===true;
  if (name==="wind") return {scenario:name,bearing:Number(values.bearing),trees} as const;
  return {scenario:name,season:values.season==="winter" ? "winter" : "summer",hour:Number(values.hour),trees};
}

const propertyRef=(name:string)=>({$ref:"#/components/schemas/"+name});
const text={type:"string"}, number={type:"number"}, object={type:"object"};
const list=(items:unknown)=>({type:"array",items});
const shape=(required:Record<string,unknown>,optional:Record<string,unknown>={})=>({type:"object",properties:{...required,...optional},required:Object.keys(required)});
const nullable=(value:unknown)=>({anyOf:[value,{type:"null"}]});
const point=shape({lon:number,lat:number});
const pageInfo=shape({offset:number,limit:number,total:number,nextOffset:nullable(number)});
const boolean={type:"boolean"};
const scenarioResult={grid:propertyRef("Grid"),sampleAreaM2:number,assumptions:list(text)};
const planningFields={version:text,areaM2:number,percent:number,credit:text,
  sources:list(shape({layer:text,url:text,retrieved:text,sha256:text}))};
const schemas={
  Catalog:shape({version:text,openapi:text,layers:object,metrics:list(object),examples:list(object),conventions:object}),
  Document:object,
  Search:shape({results:list(shape({id:number,uuid:text,name:text,lat:number,lon:number,property:text}))}),
  Comparison:shape({metric:text,unit:text,suburb:text,page:pageInfo,group:text,measured:number,missing:number,
    results:list(shape({id:number,uuid:text,name:text,value:number,property:text}))}),
  Property:shape({address:shape({id:number,uuid:text,name:text,lat:number,lon:number}),pinCount:number,titles:list(text),
    metrics:shape(Object.fromEntries(Object.keys(METRICS).map(k=>[k,nullable(number)]))),
    elevation:nullable(shape({lowAhd:number,highAhd:number,meanAhd:number,gradePercent:number,downhillBearing:nullable(number),
      version:text,source:text,profiles:list(shape({ends:list(list(number)),samples:list(number),length:number,street:nullable(text)}))})),
    planning:nullable(shape({...planningFields,codes:list(text),note:text})),
    roof:nullable(shape({source:text,areaM2:number,heightM:nullable(number),facts:list(object)})),
    canopy:nullable(shape({centres:number,crowns:number,coverage:number,fullScans:number})),
    frontages:list(shape({name:text,roadId:number,lengthM:number,reading:text,
      strip:nullable(shape({areaM2:number,widthM:number,remainingM2:number,pathM2:number,crossingM2:number,
        visibleGreenM2:number,darkM2:number,support:number}))})),
    layers:shape(Object.fromEntries(Object.keys(layers).map(k=>[k,shape({count:nullable(number),href:text})]))),
    links:object,sources:list(object),warnings:list(text)}),
  Layer:shape({type:{const:"FeatureCollection"},features:list(shape({type:{const:"Feature"},geometry:object,properties:object})),
    page:pageInfo,layer:text,uuid:text,attribution:text},{planning:shape({...planningFields,codes:list(text)}),street:shape({roadSource:text,reserveSource:text,surfaceNote:text,
      surfaces:list(shape({key:text,name:text,roadId:number,reserveIds:list(text),front:list(list(number)),roadEdge:list(list(number)),
        columns:number,rows:number,green:text,dark:text}))}),surveySource:text}),
  Model:shape({uuid:text,origin:point,baseAhd:nullable(number),axes:list(text),points:list(list(number)),
    groups:shape({roof:list(number),walls:list(number),base:list(number)}),profile:text,
    measurements:shape({planM2:number,surfaceM2:number,pitchDegrees:number,volumeM3:number,peakM:number}),source:text}),
  Grid:shape({origin:point,west:number,north:number,cols:number,rows:number,step:number,unit:text,values:list(nullable(number))}),
  Terrain:shape({uuid:text,version:text,grid:propertyRef("Grid"),source:text,notes:text}),
  Scenario:shape({uuid:text,input:{oneOf:[
    shape({scenario:{const:"flood"},rise:number}),shape({scenario:{const:"heat"},season:text,hour:number,trees:boolean}),
    shape({scenario:{const:"wind"},bearing:number,trees:boolean})]},
    evidence:shape({terrain:nullable(text),terrainSource:text,terrainNote:text,radius:number,warnings:list(text),
      roofs:nullable(number),crowns:nullable(number),missingCrowns:nullable(number)}),
    planning:nullable(shape({...planningFields,controls:list(shape({code:text,name:text,areaM2:number,layer:text,geometry:object}))})),
    result:nullable({oneOf:[
      shape({...scenarioResult,scenario:{const:"flood"},levelAhd:number,wetM2:number,wetPercent:number,maxDepth:number}),
      shape({...scenarioResult,scenario:{const:"heat"},sun:shape({azimuth:number,altitude:number}),meanDirectPercent:number,
        shadeM2:number,shadePercent:number,treeShadeM2:number}),
      shape({...scenarioResult,scenario:{const:"wind"},openPercent:number,clearM2:number,treeScreenPoints:number,bearing:number}),
    ]})},{unavailable:text,series:shape({axis:text,measure:text,points:list(shape({at:number,percent:nullable(number)}))})}),
  Error:shape({error:shape({code:text,message:text})}),
};

export function openapi() {
  const response=(description:string,ref:string,mime="application/json")=>({description,content:{[mime]:{schema:propertyRef(ref)}}});
  return {openapi:"3.1.0",info:{title:"addr property intelligence",version:"1.0.0"},servers:[{url:root}],
    paths:Object.fromEntries(endpoints.map(({name,path,summary,response:ref})=>[path,{get:{
      operationId:name,summary,parameters:[
        ...(path.includes("{key}") ? [{name:"key",in:"path",required:true,schema:key}] : []),
        ...(path.includes("{layer}") ? [{name:"layer",in:"path",required:true,schema:{type:"string",enum:Object.keys(layers)}}] : []),
        ...Object.entries(rules(name)).map(([k,schema])=>({name:k,in:"query",required:required.includes(k),schema})),
      ],responses:{
        "200":response(summary,ref,name==="layer" ? "application/geo+json" : "application/json"),
        "400":response("Invalid request","Error"),"404":response("Unknown resource","Error"),
        "422":response("Evidence unavailable","Error"),"503":response("Local data unavailable","Error"),
      },
    }}])),components:{schemas}};
}
