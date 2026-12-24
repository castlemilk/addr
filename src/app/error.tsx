"use client";

import "./suburbs/suburbs.css";
import { Shell } from "@/components/suburbs/Common";
import PageNote from "@/components/shell/PageNote";

export default function PageError({reset}:{error:Error&{digest?:string};reset:()=>void}) {
  return <Shell active=""><main className="su-width">
    <PageNote art="magpie" title="This page didn’t load" action={<button type="button" onClick={reset}>Try again</button>} links={[["Find an address","/#search"]]}>
      <p>Something went wrong while addr was putting it together. Anything you saved in this browser is still here.</p>
    </PageNote>
  </main></Shell>;
}
