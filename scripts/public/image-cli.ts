import { gather } from "./image";

const [suburbs="data/public/suburbs",updates="data/public/updates",to="dist/public/image-data"]=process.argv.slice(2);
gather(suburbs,updates,to).then(({active,news})=>{
  console.log("Suburb release "+active.slice(0,12)+(news ? " and a copy of the news." : ". There is no news yet, so the site starts without any. `task public:news` makes it."));
},(error:Error)=>{
  console.error(error.message);
  process.exitCode=1;
});
