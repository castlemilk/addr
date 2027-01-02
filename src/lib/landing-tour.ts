/** The parts of /everything that someone can try there, in order. They stood on the front page before. */
export const tour=[
  ["sun","Move the sun over a block"],["layers","Look under the picture"],["studio","Roof outline to 3D model"],["read","Read a suburb"],
  ["knows","What addr doesn’t know"],["nearby","What’s on record nearby"],["scenarios","Water, heat and wind"],["neighbourhood","Filter a street"],
  ["fieldwork","Fix a roof corner"],["workflows","Start with a question"],
] as const;

/** Where an old front page link leads now, such as /#layers or /?example=pins#nearby. */
export function movedTo(hash:string,search="") {
  const id=hash.slice(1);
  if (!tour.some(([part])=>part===id)) return;
  const example=id==="nearby" && new URLSearchParams(search).get("example");
  return "/everything"+(example ? "?"+new URLSearchParams({example}) : "")+"#"+id;
}
