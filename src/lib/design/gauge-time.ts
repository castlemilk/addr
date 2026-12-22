// The date denotes the end of the reporting period. Keep a fixed +10:00
// offset on both sides of DST and across the New Year.
export function gaugeTime(date:string,seconds:number) {
  const start=Date.parse(date+"T09:00:00Z")-86_400_000;
  return new Date(start+seconds*1000).toISOString().slice(0,19)+"+10:00";
}
