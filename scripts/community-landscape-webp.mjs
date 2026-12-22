import sharp from "sharp";
import { readFileSync } from "node:fs";

// Keep the full provider originals in private staging. Only these explicitly
// reviewed 3:1 exceptions need a tighter crop than the native panorama.
const {nativeCrops={}}=JSON.parse(readFileSync(new URL("../src/lib/community/landscape-crops.json",import.meta.url)));

export async function webBanner(bytes,sal) {
  const box=nativeCrops[sal];
  // A VP8 stream is already lossy. Avoid another encode for a finished banner.
  if (!box && bytes.toString("ascii",12,16)==="VP8 ") return bytes;
  const image=sharp(bytes,{failOn:"warning",limitInputPixels:1536*512});
  if (box) {
    const [left,top,width,height]=box;
    if (box.length!==4 || !box.every(Number.isInteger) || left<0 || top<0 || width!==3*height ||
        height<=0 || left+width>1536 || top+height>512) throw Error("Invalid panorama crop for "+sal);
    image.extract({left,top,width,height});
  }
  return image.webp({quality:box ? 94 : 86,smartSubsample:true,effort:5}).toBuffer();
}
