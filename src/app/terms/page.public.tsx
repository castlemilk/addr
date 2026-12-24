import "../suburbs/suburbs.css";
import type { Metadata } from "next";
import Link from "next/link";
import Words,{ Contact,Part,Runner } from "@/components/public/Words";
import { said } from "@/lib/public/owner";

export const metadata:Metadata={title:"Terms | addr",description:"The terms for using addr."};

export default function Terms() {
  return <Words dated title="Terms" lead="addr is a free place to read about Australian suburbs. Using it means you accept these terms.">
    <Part title="Who runs it"><p>addr is run by <Runner/>. You can write to <Contact/>.</p></Part>
    <Part title="Information, not advice">
      <p>addr gathers public records and official figures. It gives general information. It isn’t a valuation, and it isn’t financial, legal, planning, building or insurance advice.</p>
      <p>Before you buy, rent, build or insure, check with the council, the publisher and someone qualified to advise you.</p>
    </Part>
    <Part title="What the figures can’t tell you">
      <ul>
        <li>Each figure has a date, and some are years old. The Census figures are from 2021.</li>
        <li>A suburb’s figure describes the whole suburb, not one home in it.</li>
        <li>A map that doesn’t mark a place doesn’t show that it’s safe from flood or fire.</li>
        <li>A gap means addr has no record. It doesn’t mean there’s nothing there.</li>
        <li>News is copied from the publisher’s own page or feed and can lag behind it. The original is what counts.</li>
      </ul>
      <p>The suburb pictures were made with AI. They show the kind of place it is, not real streets.</p>
    </Part>
    <Part title="Using what’s here">
      <p>The data belongs to the people named on the <Link href="/credits">credits page</Link>, and each source has its own licence. If you reuse it, follow that licence and name the source.</p>
      <p>Please don’t try to break the site, get around its limits, or send it so many requests that it stops working for others.</p>
    </Part>
    <Part title="If something goes wrong">
      <p>Australian Consumer Law gives you rights that these terms can’t take away. Beyond those rights, addr is offered as it is. <Runner/> doesn’t promise that it’s complete, current or always available, and isn’t liable for a loss that comes from relying on it.</p>
      <p>If you see a mistake, or something that shouldn’t be here, write to <Contact/>.</p>
    </Part>
    <Part title="Changes and law">
      <p>These terms can change. The new version will be here with its date. The law of {said("law")}, Australia, applies.</p>
      <p>The <Link href="/privacy">privacy page</Link> says what happens to information about you.</p>
    </Part>
  </Words>;
}
