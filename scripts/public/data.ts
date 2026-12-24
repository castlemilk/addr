import { publish } from "./release";

// task public:data -- [folder with the full release] [folder for the public one]
const [from="data/suburbs",to="data/public/suburbs"]=process.argv.slice(2).filter(value=>value!=="--");
publish(from,to).then(({version,previous,suburbs,sources})=>{
  console.log((previous===version ? "Unchanged" : "Published")+": "+suburbs+" suburbs from "+sources.join(", "));
  console.log(to+"/releases/"+version+".sqlite");
},(error:Error)=>{
  console.error(error.message);
  process.exitCode=1;
});
