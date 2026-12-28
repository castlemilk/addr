// Joins the pieces of a long page's picture.
import sharp from "sharp";

const any={limitInputPixels:false};
/** Writes the pieces one under the other. `repeats` is whether a later piece starts with the top of the page, which is what Chrome draws past its limit. */
export async function join(pieces,file) {
  const sizes=await Promise.all(pieces.map(async piece=>(({width,height})=>({width,height}))(await sharp(piece,any).metadata())));
  const top=(i,rows)=>sharp(pieces[i],any).extract({left:0,top:0,width:sizes[i].width,height:rows}).removeAlpha().raw().toBuffer();
  let repeats=false,from=0;
  for (let i=1;i<pieces.length && !repeats;i++) {
    const rows=Math.min(sizes[0].height,sizes[i].height,400),[first,later]=await Promise.all([top(0,rows),top(i,rows)]);
    let apart=0;
    for (let at=0;at<first.length;at++) apart+=Math.abs(first[at]-later[at]);
    // Something may have moved between two pieces. A plain strip looks like any other, so it takes one with something on it.
    repeats=first.length===later.length && apart/first.length<.3 && first.some((value,at)=>value!==first[at%3]);
  }
  const placed=pieces.map((input,i)=>{const at={input,left:0,top:from,...any};from+=sizes[i].height;return at;});
  await sharp({create:{width:sizes[0].width,height:from,channels:3,background:"#fff"},...any}).composite(placed).png().toFile(file);
  return {height:from,repeats};
}
