// Checkpoint reports of the detection pipeline: ordinary ones, a very long one with wide tables, and one whose report
// was never written. Their ids are the ones addr's own report test reads.
import { mkdirSync, rmSync, writeFileSync } from "node:fs";

export const about="checkpoint reports";

const SCENE="mooroolbark-50011498-17-118442-80417",ROOF="44c724fd3480c167";
const LINK=`/scenes?scene=${SCENE}&object=${ROOF}&kind=building`;

function plain(title,date,number) {
  return `# ${title}

Mock report, written ${date}. Nothing in it was measured.

## What was checked

We looked again at **${number} made-up roofs** on the mock streets. Start with [this roof](${LINK}) and compare it with the outline in \`data/scenes/${SCENE}/latest.json\`.

| Check | Before | After | Result |
| --- | ---: | ---: | --- |
| Roofs with an outline | ${number-4} | ${number-1} | Better |
| Sheds mistaken for houses | 5 | 2 | Better |
| Trees traced as roof | 3 | 3 | No change |
| Roofs with no clear ridge | 7 | 8 | Worse |

## What we saw

- Outlines on the northern side follow the gutters.
- Shade from the tall tree still hides one corner.
- Two carports are joined to the house next door.

1. Open the queue.
2. Compare the two photographs.
3. Save an answer.

> A quote from nobody in particular: the shed was there all along.

## Next

Look at the roofs under trees first. See https://example.com/mock-report for a page that doesn't exist.
`;
}

function endless(world) {
  const roll=world.dice("long checkpoint"),rows=(n,make)=>Array.from({length:n},(_,i)=>make(i)).join("\n"),names=world.people.map(p=>p.name);
  const words="The outline follows the gutter for most of its length and leaves it where the canopy of the neighbouring tree reaches over the fence, so the last two corners are a guess and should be read as one.";
  let text=`# Every roof on every mock street, looked at twice by two people who did not agree about the garages

Mock report. It is long on purpose, to see how the page copes.

## Summary

${(words+" ").repeat(6)}

`;
  for (let part=1;part<=14;part++) text+=`## Part ${part}: ${world.streets[part%world.streets.length].name} and what stands behind it

${(words+" ").repeat(3)}

### Roof by roof

| Number | Address | First reader | Second reader | Outline overlap | Ridge height, a guess | Shed | Notes that nobody shortened before putting them in a table |
| ---: | --- | --- | --- | ---: | ---: | --- | --- |
${rows(18,i=>{const home=roll.pick(world.homes);return `| ${part}.${i+1} | ${home.address} | ${roll.pick(names)} | ${roll.pick(names)} | ${(.6+roll.next()*.38).toFixed(2)} | ${(4+roll.next()*4).toFixed(1)} m | ${roll.next()<.4?"yes":"no"} | ${i%5?"Fine.":words} |`;})}

- [Open the roof this part begins with](${LINK})
- \`mock_field_name_without_any_spaces_that_is_much_longer_than_the_column_it_was_put_into_by_whoever_wrote_this_report\`

\`\`\`
part=${part} readers=2 agreed=${10+roll.whole(0,8)} disagreed=${roll.whole(0,6)} seed=mock-${part}-${"0123456789abcdef".repeat(8)}
\`\`\`

`;
  return text;
}

export function build({data,world}) {
  const folder=data("references","eyes-checkpoints");
  rmSync(folder,{recursive:true,force:true});
  const first=world.homes[0],second=world.homes[70];
  const file=(id,days,report,text)=>{
    mkdirSync(`${folder}/${id}`,{recursive:true});
    writeFileSync(`${folder}/${id}/report.json`,JSON.stringify({checkpoint:report,computed_at:world.daysAgo(days)},null,2));
    if (text) writeFileSync(`${folder}/${id}/REVIEW.md`,text);
  };
  const at=home=>({address_text:home.address,address_id:home.id,latitude:home.point[1],longitude:home.point[0]});
  const day=n=>world.daysAgo(n).slice(0,10);
  file("CP1",60,{title:"First look at the mock streets",summary:"Outlines were checked on forty made-up roofs. Sheds are still mistaken for houses now and then.",...at(first),report_url:LINK},plain("First look at the mock streets",day(60),40));
  file("CP2",31,{title:"Second look, after the new photographs",summary:"Better on sheds, worse on ridges.",...at(second),report_url:LINK},plain("Second look, after the new photographs",day(31),52));
  file("CP2-CALIB",29,{title:"How often the high band is right",summary:"A sample of each band was judged by hand."},plain("How often the high band is right",day(29),36));
  file("CP3-LONG",12,{title:"Every roof on every mock street, looked at twice by two people who did not agree about the garages, with a table for each part",summary:"A very long summary. ".repeat(20).trim(),...at(first),report_url:LINK},endless(world));
  file("CP4-UNWRITTEN",2,{title:"Latest run, report still to come",summary:"The numbers are in. Nobody has written them up yet.",...at(second)});
}
