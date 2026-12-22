import { explorerLink, SAMPLE_ADDRESS } from "../explorer/street";

// Keep the address identity (including its register) on every photo link.
export function historyLink(address:{id:number;uuid?:string}, origin?:string|null) {
  return explorerLink(address)+"&view=history"+(origin ? "&"+new URLSearchParams({origin}) : "");
}

export const historyExamples = [
  {id:29785,uuid:"2650033a-42bf-420a-b657-1391d9c04e4c",name:"19 Cambridge Road",description:"Full overlap"},
  {id:29531,uuid:"bd051754-07b4-4681-b372-9247fd7b6f2e",name:"216–218 Hull Road",description:"Roof, paving and canopy"},
  {...SAMPLE_ADDRESS,name:"27 Cambridge Road",description:"Partial overlap"},
  {id:29545,uuid:"c02d64c3-721c-4dfd-a722-e36fe988b978",name:"1 Sparks Close",description:"Paths and paving"},
];
