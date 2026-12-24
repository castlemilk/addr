// Counts of Mooroolbark's register and roof inventory, written down in the repo's own records:
// docs/mooroolbark-confidence.md, docs/annotation/mooroolbark-parity.md and docs/annotation/mooroolbark-inventory.json.
// The page prefers the installed register's live totals. test-scan-page checks these against the records.
export type Zone={name:string;total:number;evidence:number;agreement:number};
export type Coverage={numbered:number;scanned:number;evidence:number;agreement:number;zones:Zone[]};
export const recorded:Coverage={
  numbered:10352,scanned:10341,evidence:9151,agreement:5540,
  zones:[{name:"Homes",total:9941,evidence:8903,agreement:5521},{name:"Shops and business",total:200,evidence:87,agreement:3},{name:"Schools",total:6,evidence:6,agreement:0},
    {name:"Other",total:127,evidence:107,agreement:5},{name:"More than one zone",total:78,evidence:48,agreement:11}],
};
export const faces={drawn:5528,uncertain:5305};
export const bands={strong:31,mixed:8416,weak:1892};
export const decisions:[string,number][]=[["Waiting",11583],["Agreed",296],["Turned down",120],["Needs a fix",90],["Replaced",35]];
export const openedPhotos=143;

const names:Record<string,string>={residential:"Homes",commercial:"Shops and business",education:"Schools",industrial:"Industry",mixed_use:"Mixed use",split_or_partial:"More than one zone",uncovered:"No zone",other:"Other"};
export const zoneName=(context:string)=>names[context] ?? context;
