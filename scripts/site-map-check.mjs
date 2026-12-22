import assert from "node:assert/strict";

// Project the raw registered position from the API onto the fitted selection.
// Read the canvas at the result so a correct text label alone cannot pass.
export function mapMarker(tab,frame,street) {
  const {metresLon,metresLat}=street.release;
  const raw=street.outlines.flatMap(row=>row.rings.flatMap(r=>r.path));
  const xs=raw.filter((_,i)=>i%2===0).map(x=>x/1e7*metresLon);
  const ys=raw.filter((_,i)=>i%2===1).map(y=>-y/1e7*metresLat);
  const bounds=[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
  return async(address,colour)=>{
    await frame();
    const [x,y,pixel]=await tab.$eval("main canvas",(el,[X,Y,[w,n,e,s]])=>{
      const rect=el.getBoundingClientRect();
      const scale=Math.min((el.clientWidth-84)/(e-w),(el.clientHeight-84)/(s-n));
      const x=el.clientWidth/2+(X-(w+e)/2)*scale;
      const y=el.clientHeight/2+(Y-(n+s)/2)*scale;
      const [r,g,b]=el.getContext("2d").getImageData(Math.floor(x*el.width/el.clientWidth),Math.floor(y*el.height/el.clientHeight),1,1).data;
      return [rect.left+x,rect.top+y,(r<<16)+(g<<8)+b];
    },[address.lon*metresLon,-address.lat*metresLat,bounds]);
    assert.equal(pixel,colour,"Marker at "+address.name+" is "+pixel.toString(16));
    return [x,y];
  };
}
