import Link from "next/link";
import { format } from "@/lib/explorer/display";
import { names, type Kind } from "@/lib/history/types";
import { reviewLink } from "@/lib/sites/client";
import { maxScale, reviewGroups, zoomToReviews, type District, type Size, type View } from "@/lib/sites/map";
import type { SiteQuery, SiteResults } from "@/lib/sites/types";
import styles from "./sites.module.css";

type Props={
  reviews:SiteResults["photoReviews"];query:SiteQuery;map:District;view:View;size:Size;
  zoom:(v:View)=>void;visible:boolean;toggle:()=>void;
};

export default function PhotoPoints({reviews,query,map,view,size,zoom,visible,toggle}:Props) {
  const {groups,total}=reviewGroups(reviews,query.photoReview??"flagged",map,view,size);
  if (!total) return null;
  const link=({id,index}:{id:number;index:number},listed=false)=>{
    const review=reviews[id],spot=review.spots[index];
    const href=reviewLink(id,review,query,index);
    if (!href) return null;
    const label=`${map.byId.get(id)?.label} · ${names[spot.kind as Kind]} · ${format(spot.areaM2,"m²",2)}`;
    return <Link key={id+"-"+index} href={href} prefetch={false} data-photo-point={index+1}
      aria-label={`Compare photos at ${label} · Point ${index+1}`} title={label}>
      {listed ? label : <i/>}
    </Link>;
  };
  return <>
    {visible && <div role="group" aria-label="Photo review points" className={styles.reviewPoints}>
      {groups.map(({at,bounds,points})=>{
        const [first]=points;
        const count=points.length;
        const label=`${count} photo review points`;
        return <div key={first.id+"-"+first.index} style={{left:at[0],top:at[1]}}>
          {count===1 ? link(first) : view.scale<maxScale ?
            <button type="button" title={"Zoom to "+label} aria-label={"Zoom to "+label}
              data-group-count={count} onClick={()=>zoom(zoomToReviews(bounds,view,size))}><b>{count}</b></button> :
            <details>
              <summary aria-label={"Choose from "+label}><b>{count}</b></summary>
              <div style={{left:Math.min(-8,Math.max(-214,size.width-at[0]-235)),
                ...(at[1]<size.height/2 ? {top:40} : {bottom:40})}}>
                {points.map(p=>link(p,true))}
              </div>
            </details>}
        </div>;
      })}
    </div>}
    <div className={styles.mode}>
      <button type="button" aria-pressed={visible} onClick={toggle} className={styles.reviewToggle}>
        <i/>Review points ({format(total)})
      </button>
    </div>
  </>;
}
