// The one aerial and one street picture that stand in for every live map tile.
import { writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";

export const about="map pictures";
export async function build({extra,root}) {
  const sharp=createRequire(path.join(root,"package.json"))("sharp");
  const draw=(body,back)=>sharp(Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><rect width="256" height="256" fill="${back}"/>${body}
    <text x="128" y="134" font-family="sans-serif" font-size="17" font-weight="700" text-anchor="middle" fill="#fff" fill-opacity=".75">MOCK</text></svg>`)).png().toBuffer();
  const bush=Array.from({length:26},(_,i)=>`<circle cx="${(i*73)%256}" cy="${(i*131)%256}" r="${7+i%9}" fill="#4f6b45" fill-opacity=".8"/>`).join("");
  await writeFile(extra("public/mock/aerial.png"),await draw(`${bush}<rect y="106" width="256" height="18" fill="#77777a"/><rect x="30" y="36" width="52" height="38" fill="#9c5b48"/><rect x="150" y="150" width="60" height="42" fill="#8d8f96"/>`,"#7c8f66"));
  await writeFile(extra("public/mock/street.png"),await draw(`<path d="M0 60H256M0 190H256M70 0V256M200 0V256" stroke="#fff" stroke-width="12"/>`,"#d8d5cc"));
}
