// The mock environment's own copy of addr. Every reader in addr finds its files from the folder it runs in, so a copy
// with a data folder of its own can't read or change the real one. The copy is made from the files git knows about.
// Git ignores data/ and every .env file, so neither can come along, and copy() refuses them by name as well.
import { execFileSync } from "node:child_process";
import { copyFileSync,existsSync,lstatSync,mkdirSync,readFileSync,readdirSync,realpathSync,rmSync,symlinkSync,utimesSync,writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const repo=fileURLToPath(new URL("../..",import.meta.url)).replace(/\/$/,"");
export const home=path.resolve(repo,process.env.ADDR_MOCK_HOME || ".mock");
export const root=path.join(home,"addr");
const mark=path.join(home,"MOCK-DATA.txt");

/** A file that must never be in the copy, whatever git says about it. */
export const kept=file=>/(?:^|\/)\.env(?:\.|$)/.test(file) || (/^data\//.test(file) && !/^data\/imagery\/[^/]+\/provenance\.json$/.test(file)) ||
  /^(?:pnpm-lock\.yaml|pnpm-workspace\.yaml)$/.test(file); // Next takes the topmost lock file's folder as its root.

/** Stops before anything is written where real data could be. */
export function claim() {
  const inside=path.relative(path.join(repo,"data"),home);
  if (home===repo || !inside || !inside.startsWith("..")) throw Error("The mock environment needs a folder of its own, outside data/. Check ADDR_MOCK_HOME.");
  if (existsSync(home)) {
    if (lstatSync(home).isSymbolicLink()) throw Error(home+" is a link. Remove it or choose another folder with ADDR_MOCK_HOME.");
    if (!existsSync(mark) && readdirSync(home).length) throw Error(home+" holds files this environment didn't make. Choose another folder with ADDR_MOCK_HOME.");
  }
  mkdirSync(root,{recursive:true});
  writeFileSync(mark,"Everything in this folder is made up by scripts/mock, for checking addr's screens. It is safe to delete.\n");
}

const same=(a,b)=>a.size===b.size && Math.floor(a.mtimeMs/1000)===Math.floor(b.mtimeMs/1000);

/** Brings the copy up to date. Returns the files that changed. */
export function sync() {
  const files=[...new Set(execFileSync("git",["ls-files","-z","--cached","--others","--exclude-standard"],{cwd:repo,maxBuffer:64*1024*1024})
    .toString().split("\0"))].filter(file=>file && !kept(file) && !path.join(repo,file).startsWith(home+path.sep));
  const list=path.join(home,"files.json"),before=existsSync(list) ? JSON.parse(readFileSync(list,"utf8")) : [];
  const changed=[],now=[];
  for (const file of files) {
    const from=path.join(repo,file),info=lstatSync(from,{throwIfNoEntry:false});
    if (!info?.isFile()) continue; // A link could lead to real data.
    now.push(file);
    const to=path.join(root,file),there=lstatSync(to,{throwIfNoEntry:false});
    if (there && same(info,there)) continue;
    mkdirSync(path.dirname(to),{recursive:true});
    copyFileSync(from,to);utimesSync(to,info.atime,info.mtime);
    changed.push(file);
  }
  const keep=new Set(now);
  for (const file of before) if (!keep.has(file)) {rmSync(path.join(root,file),{force:true});changed.push(file);}
  writeFileSync(list,JSON.stringify(now));
  // Installed packages and the Python tools hold no data of addr's, so the copy shares them.
  for (const shared of ["node_modules","scripts/ml/.venv"]) {
    const from=path.join(repo,shared),to=path.join(root,shared);
    if (existsSync(from) && !lstatSync(to,{throwIfNoEntry:false})) {mkdirSync(path.dirname(to),{recursive:true});symlinkSync(path.relative(path.dirname(to),realpathSync(from)),to);}
  }
  return changed;
}

/** Removes the mock data, or the whole environment. Never follows a link out of it. */
export function clear(all=false) {
  if (!existsSync(home)) return;
  claim();
  if (all) return rmSync(home,{recursive:true,force:true});
  const generated=existsSync(path.join(home,"seeded.json")) ? JSON.parse(readFileSync(path.join(home,"seeded.json"),"utf8")).extra : [];
  for (const file of ["data",...generated]) rmSync(path.join(root,file),{recursive:true,force:true});
  rmSync(path.join(home,"seeded.json"),{force:true});
  sync();
}
