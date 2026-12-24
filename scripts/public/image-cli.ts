import { gather } from "./image";

const [suburbs="data/public/suburbs",updates="data/public/updates",to="dist/public/image-data"]=process.argv.slice(2);
gather(suburbs,updates,to).then(({active,places,news})=>{
  console.log("Going in: suburb release "+active.slice(0,12)+" with "+places+" suburbs, and "+(news ?
    news.notices+" notices. "+news.failed+" of "+news.sources+" news sources couldn’t be read last time." :
    "no news, so the site starts without any. `task public:news` makes some."));
},(error:Error)=>{
  console.error(error.message);
  process.exitCode=1;
});
