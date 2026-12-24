import "../suburbs/suburbs.css";
import type { Metadata } from "next";
import Link from "next/link";
import Words,{ Contact,Part,Runner } from "@/components/public/Words";
import { said } from "@/lib/public/owner";

export const metadata:Metadata={title:"Privacy | addr",description:"What addr does with information about you. There are no accounts, no ads and no tracking."};

export default function Privacy() {
  return <Words dated title="Privacy" lead="addr has no accounts, no ads and no tracking. You can read all of it without telling it who you are.">
    <Part title="What stays in your browser">
      <p>These are kept in your browser’s own storage. addr doesn’t set cookies.</p>
      <ul>
        <li>The places you save, and when you last marked each brief as reviewed.</li>
        <li>Your weekly digest settings, if you turn it on.</li>
        <li>Your progress in the 30-day pilot, if you join it on the digest page.</li>
      </ul>
      <p>To remove a place, open its brief and press Saved. To remove everything, clear this site’s data in your browser’s settings.</p>
    </Part>
    <Part title="What reaches the server">
      <p>Your browser asks the server for each page. That request carries your internet address, your browser’s name, and what you asked for, such as a suburb or the words in a search.</p>
      <p>When you open a brief or your digest, your browser asks for the news about your saved places. The server sees which suburbs those are and answers. It doesn’t keep them or connect them to you.</p>
      <p>addr’s own records of a request hold the kind of read, whether it worked and how long it took. They don’t hold your internet address, your search or the suburb.</p>
    </Part>
    <Part title="Other companies">
      <ul>
        <li>The server is hosted by {said("host")}. The network in front of it may record your internet address and what you asked for. Those records are kept for {said("records")}.</li>
        <li>Suburb pictures come from addr’s picture store, which runs on Cloudflare. Some load straight from there, so Cloudflare sees your internet address and which picture it was. Cloudflare has servers in many countries.</li>
        <li>News, sources and council links open other websites. Their own privacy rules apply there.</li>
      </ul>
      <p>addr doesn’t sell information about you or give it to anyone else.</p>
    </Part>
    <Part title="People in the news">
      <p>News items are titles, short summaries and links from governments and councils. They can name people in public roles. addr leaves out building permits and other notices that point to a home.</p>
      <p>addr tries to leave out news about a person or business accused, fined or taken to court. From Consumer Affairs Victoria it takes only law changes. From sites that cover all government news, it takes only headlines about subjects such as planning, new homes, tax, grants and public works. It then checks the words of every headline. This is automatic, so one can still get through. If you see one, write to the address below.</p>
    </Part>
    <Part title="Questions and corrections">
      <p>addr is run by <Runner/>. Write to <Contact/> to ask what addr holds, to correct something or to complain. Your email address and what you write reach <Runner/> when you do. If the answer doesn’t settle it, you can go to the <a href="https://www.oaic.gov.au/privacy/privacy-complaints" target="_blank" rel="noreferrer">Office of the Australian Information Commissioner</a>.</p>
      <p>If this page changes, the new version will be here with its date. The <Link href="/terms">terms</Link> cover the use of the site.</p>
    </Part>
  </Words>;
}
