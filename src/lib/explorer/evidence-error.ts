export class EvidenceError extends Error {
  constructor(readonly status:number, message:string) { super(message); }
}
