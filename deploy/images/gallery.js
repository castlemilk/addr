const search = document.querySelector("#search");
const query = search.elements.q;
const region = search.elements.state;
const list = document.querySelector("#prints");
const more = document.querySelector("#more");
const statusLine = document.querySelector("#status");
const tabs = [...document.querySelectorAll("nav button")];
const regions = {
  AU:"Australia", ACT:"Australian Capital Territory", NSW:"New South Wales", NT:"Northern Territory",
  QLD:"Queensland", SA:"South Australia", TAS:"Tasmania", VIC:"Victoria", WA:"Western Australia",
};
const artwork = {
  property:"House and garden", aerial:"Roof and canopy", portraits:"Community portraits",
  flood:"Flood scenario", heat:"Shade scenario", wind:"Wind scenario",
};
const picks = ["10463","20766","51699","30379","21755","70005","40002","60276","80038","51230","22086","51698"];
const normal = s => s.normalize("NFD").replace(/[\p{M}'’]/gu,"").toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
const setTitle = id => id[0].toUpperCase()+id.slice(1);
const initial = new URLSearchParams(location.search);
query.value = (initial.get("q") || "").slice(0,query.maxLength);
region.value = initial.get("state") || "";
if (!region.value) region.selectedIndex = 0;
let collection = query.value || region.value ? "places" :
  tabs.find(tab => tab.dataset.set===initial.get("show"))?.dataset.set || "picks";
let records = [];
let matches = [];
let shown = 0;

function addRows() {
  const fragment = document.createDocumentFragment();
  for (const {path,label,bytes,id,group,sal} of matches.slice(shown,shown+24)) {
    const figure = document.createElement("figure");
    const link = document.createElement("a");
    link.href = path;
    const image = document.createElement("img");
    image.alt = label;
    image.loading = "lazy";
    if (group==="product" && Object.hasOwn(artwork,id)) image.className = "product";
    image.src = path;
    link.append(image);
    const caption = document.createElement("figcaption");
    const detail = document.createElement("div");
    const title = document.createElement("a");
    title.href = path;
    title.textContent = label;
    const info = document.createElement("small");
    info.textContent = (sal ? "SAL "+sal+" · " : "")+Math.ceil(bytes/1024)+" KB";
    detail.append(title,info);
    const download = document.createElement("a");
    download.download = path.split("/").pop();
    download.href = path;
    download.textContent = (path.endsWith(".svg") ? "SVG" : "WebP")+" ↓";
    download.setAttribute("aria-label","Download "+label);
    caption.append(detail,download);
    figure.append(link,caption);
    fragment.append(figure);
    shown++;
  }
  list.append(fragment);
  more.hidden = shown>=matches.length;
  const count = matches.length.toLocaleString("en-AU")+(matches.length===1 ? " image" : " images");
  if (!matches.length) statusLine.textContent = "No images found. Check the spelling or choose another region.";
  else if (shown<matches.length) statusLine.textContent = "Showing "+shown.toLocaleString("en-AU")+" of "+count;
  else if (collection==="picks") statusLine.textContent = "Highlights from "+records.length.toLocaleString("en-AU")+" images";
  else statusLine.textContent = count;
}

function update() {
  for (const tab of tabs) tab.setAttribute("aria-pressed",String(collection===tab.dataset.set));
  const params = new URLSearchParams();
  if (query.value) params.set("q",query.value);
  if (region.value) params.set("state",region.value);
  if (!params.size && collection!=="picks") params.set("show",collection);
  const url = params.size ? "/?"+params : "/";
  if (location.pathname+location.search!==url) history.replaceState(null,"",url);
  if (!records.length) return;
  const terms = normal(query.value).split(" ");
  matches = records.filter(row => {
    if (collection==="picks") return picks.includes(row.sal);
    return row.group===collection && (!region.value || row.state===region.value)
      && terms.every(term=>row.key.includes(term));
  });
  if (collection==="picks") matches.sort((a,b)=>picks.indexOf(a.sal)-picks.indexOf(b.sal));
  list.replaceChildren();
  shown = 0;
  addRows();
}

for (const tab of tabs) tab.addEventListener("click",()=>{
  collection = tab.dataset.set;
  query.value = region.value = "";
  update();
});
function findPlace() {
  collection = "places";
  update();
}
search.addEventListener("submit",event=>{event.preventDefault();findPlace();});
query.addEventListener("input",findPlace);
region.addEventListener("change",findPlace);
more.addEventListener("click",addRows);

async function load() {
  const response = await fetch("/manifest.json");
  if (!response.ok) throw Error("Missing catalogue");
  records = Object.entries(await response.json()).map(([path,{sal,name,state,bytes}])=>{
    const id = path.split("/").pop().split(".")[0];
    const group = sal ? "places" : Object.hasOwn(regions,id) ? "regions" : "product";
    const label = sal ? name+", "+state
      : regions[id] || artwork[id] || setTitle(id);
    return {path,id,sal,state,bytes,group,label,key:normal([label,sal,regions[state]].join(" "))};
  });
  const collator = new Intl.Collator("en-AU");
  records.sort((a,b)=>collator.compare(a.label,b.label));
  update();
}
load().catch(()=>{
  for (const control of [query,region,...tabs]) control.disabled = true;
  const retry = document.createElement("a");
  retry.href = location.href;
  retry.textContent = "Reload the catalogue";
  statusLine.replaceChildren("The catalogue couldn’t load. ",retry," or open a sample below.");
});
