import PageNote from "../shell/PageNote";
import Frame from "./Frame";

/** For a copy of addr without the national suburb register. */
export default function Missing() {
  return <Frame><main className="su-width"><PageNote art="map-and-compass" title="Councils aren’t here yet" links={[["Suburbs","/suburbs"],["Find an address","/#search"]]}>
    <p>This copy of addr doesn’t have the national suburb register installed, so it can’t show a council. The rest of addr works without it.</p></PageNote></main></Frame>;
}
