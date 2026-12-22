"""Review every altered area and archived photo outliers in the local report."""

from .reserve_eave_bearings import OUT


def main():
    shell = (OUT / "index.html").read_text().split("</body>")[0]
    sheet = """<style>body{background:white;margin:0}#sheet{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:5px;width:1220px}article{font-size:13px;font-weight:600}#sheet svg{aspect-ratio:1.1}.case{width:1120px;margin-bottom:12px;padding:6px}</style>
 <script>
 document.head.appendChild(document.body.querySelector('style')); const sheet=document.createElement("div");document.body.replaceChildren(sheet);sheet.id='sheet';
 const simulated=keys.filter(k=>['curve_canopy','uneven_gap'].includes(items[k].group))
 for (const id of simulated){
  const v=items[id];mode="final";close=true;
  let node=document.createElement("article");
  node.innerHTML=id+" · "+m(v.ratings.final[1])+render(v,'final','',latest);
  const graphic=node.querySelector('svg')
  graphic.insertAdjacentHTML('beforeend',outline(v.shape.before,original,true))
  node.replaceChildren(node.firstChild,graphic)
  sheet.appendChild(node)
 }
 for (const id of ['234','167','114']){
  const v=items[id];mode="alignment";close=false;
  const z={...v,truth:v.alt,ratings:v.photo,group:"photo"};
  const node=document.createElement("div");node.className='case grid';
  node.innerHTML=render(z,'before',id+' · Map',original)+render(z,'alignment','Photo alignment',latest)+render(z,null,'AI photo trace',yellow);
  document.body.appendChild(node)
 }
 </script></body></html>"""
    (OUT / "audit.html").write_text(shell + sheet)


if __name__ == "__main__":
    main()
