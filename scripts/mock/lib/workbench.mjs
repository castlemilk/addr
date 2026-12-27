// Hands the made-up homes to the Python that draws the workbench's scenes, and runs it inside the copy.
import { writeFileSync } from "node:fs";

export async function workbench({data,run,root,world},script,...args) {
  const keep=({id,number,street,address,kind,point,lot,lotKey,lotArea,house,shed,trees,solar,pool})=>({id,number,street,address,kind,point,lot,lotKey,lotArea,house,shed,trees,solar,pool});
  const homes=world.homes.map(h=>{
    const [x,y]=world.metres(h.point),n=Math.round((x+108-9)/18),side=Math.round((y+368-18)/46)%2,row=Math.floor(Math.round((y+368-18)/46)/2);
    return {...keep(h),row,side,n};
  });
  writeFileSync(data("mock","workbench.json"),JSON.stringify({today:Date.parse(world.daysAgo(0)),streets:world.streets,homes}));
  return run(root+"/scripts/ml/.venv/bin/python",[root+"/scripts/mock/data/"+script,...args],{timeout:600000});
}
