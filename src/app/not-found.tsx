import type { Metadata } from "next";
import { Shell } from "@/components/suburbs/Common";
import PageNote from "@/components/shell/PageNote";
import "./suburbs/suburbs.css";

export const metadata:Metadata={title:"Page not found | addr"};

export default function NotFound() {
  return <Shell active=""><main className="su-width">
    <PageNote art="letterbox" title="Nothing at this address" links={[["Find an address","/#search"],["Browse suburbs","/suburbs"],["Everything addr does","/everything"]]}>
      <p>The link may be old, or the address in it has a typo. Search for the property, street or suburb instead.</p>
    </PageNote>
  </main></Shell>;
}
