export const assumptions={
  levels:"Storeys",units:"Proposed dwellings",land:"Land and acquisition costs ($)",build:"Construction ($/m²)",
  other:"Other project costs ($)",contingency:"Build contingency (%)",sale:"Sale per dwelling ($)",
};
export type Input=keyof typeof assumptions;
export type Budget=Partial<Record<Input,number>>;
export const keys=Object.keys(assumptions) as Input[];

export function valid(k:Input,n:unknown):n is number {
  if (typeof n!=="number" || !Number.isFinite(n) || n<0) return false;
  if (k==="levels" || k==="units") return n>=1 && Number.isSafeInteger(n);
  return n<=Number.MAX_SAFE_INTEGER;
}
export function readBudget(raw:unknown):Budget|undefined {
  if (!raw || typeof raw!=="object" || Array.isArray(raw)) return;
  const entries=Object.entries(raw);
  if (!entries.length || entries.some(([k,v])=>!Object.hasOwn(assumptions,k) || !valid(k as Input,v))) return;
  return Object.fromEntries(entries);
}

// A cost scenario with explicit user inputs only. A missing price, land
// figure or cost must never be treated as zero or inferred from suburb prices.
export function economics(areaM2:number|undefined,budget?:Budget) {
  if (areaM2==null || !(areaM2>0) || !budget || keys.some(k=>!valid(k,budget[k]))) return;
  const {levels,units,land,build,other,contingency,sale}=budget as Required<Budget>;
  const floorM2=areaM2*levels;
  const construction=floorM2*build,allowance=construction*contingency/100;
  const cost=land+construction+allowance+other,revenue=units*sale;
  if (![floorM2,cost,revenue].every(n=>Number.isFinite(n) && n<=Number.MAX_SAFE_INTEGER)) return;
  return {floorM2,construction,allowance,cost,revenue,balance:revenue-cost,perUnit:cost/units,
    margin:revenue ? 100*(revenue-cost)/revenue : undefined};
}
