// Keep suburb groupings identical to the property record and Fieldwork reads.
// Only the stable identities and reason cross into the public release builder.
import { load } from "../property-layer-fixtures.mjs";

const { readLinks } = load("src/lib/records/links.ts");
const entries = readLinks(process.argv.slice(2));
const links = {};
for (const [uuid, { identity }] of entries) {
  if (uuid.startsWith("vicmap-addr-")) continue;
  links[uuid] = { peer: identity.peer?.uuid, state: identity.state, reason: identity.reason };
}
process.stdout.write(JSON.stringify(links));
