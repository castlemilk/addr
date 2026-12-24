import type { Update } from "../../src/lib/updates/model";

/**
 * Government news that covers every subject, so it can name someone a regulator has acted against. None of these four labels
 * those items, so a headline has to match a kind below to be shown. A new general source belongs here too.
 */
const general=new Set(["nsw-government","nsw","qld-government","sro"]);
const homes="(?:homes|houses|dwellings|apartments|units|lots)";
const kinds=[
  // Planning and approvals.
  "rezon\\w+","precincts?","state significant","pattern book","basix","national construction code","(?:draft|regional|local|structure|place|strategic|housing|growth|planning) (?:area )?(?:plans?|strateg(?:y|ies))","master ?plans?",
  "planning (?:rules?|reforms?|system|schemes?|controls?|laws?|proposals?|changes)","development (?:areas?|applications?|approvals?|assessments?)","housing (?:delivery|supply|targets?|reforms?|laws?|projects?|developments?)",
  // Homes on the way.
  `(?:new|more|extra|additional|social|affordable|public|hundreds of|thousands of|\\d[\\d,]*)(?: [\\w-]+){0,2} ${homes}`,`${homes} (?:unlocked|approved|declared|underway|fast[ -]tracked|on the way)`,"build[ -]to[ -]rent","residential activation fund",
  // Tax, rates and help with costs.
  "land tax","(?:stamp|transfer|landholder) duty","duty (?:relief|concessions?|exemptions?|rates|rulings?)","(?:absentee owner|foreign (?:owner|purchaser|buyer)s?) surcharge","(?:short stay|housing|infrastructure) (?:levy|contributions?)",
  "state tax(?:es|ation)","vacant residential","first home (?:owner|buyer)s?","home owner grants?","tax relief","suburban rail loop",
  "(?:grants?|funding|rebates?|investment) (?:for|to|package|boost|program|round)","\\$[\\d.,]+ (?:million|billion) (?:commitment|package|fund\\w*|investment|boost|grants?)",
  // Rules for renting, buying and building.
  "(?:rent\\w*|rent bidding|tenan\\w+|strata|building|property) (?:laws?|reforms?|rules?|rights|standards?)",
  // Public works.
  "(?:bridge|road|street|highway|motorway|rail|metro|station|park|playground|library|pool|school) (?:upgrades?|reconstruction|construction|works|extension|opens|complete)",
];
const kind=new RegExp("(?<!\\w)(?:"+kinds.join("|")+")(?!\\w)","i");

/**
 * Words a government uses when it has acted against someone. Such a headline could stay here after a case is dropped or
 * overturned, so the public site leaves it out, and would rather lose a harmless one than guess. It's a second check, and
 * no list of words finds every case. For a regulator that mostly publishes them, read a feed of another kind, as
 * `vic-consumer-law` does.
 */
const action=new RegExp("\\b(?:"+[
  "accus\\w+","alleg\\w+","arrest\\w*","ban(?:s|ned|ning)?","blitz\\w*","breach\\w*","charged","charges laid","(?:fac(?:es?|ing)|criminal|fresh|multiple) (?:\\w+ ){0,3}charges",
  "convict\\w*","cop(?:s|ped)?","crack(?:s|ed|ing)?[ -]?down","crackdowns?","crimes?","criminals?","disciplin(?:ed|ary)","dishonest\\w*","disqualif\\w+","dodgy",
  "enforceable undertakings?","enforcement","fined?","fines","fraud\\w*","guilty","illegal\\w*","injunctions?","jail\\w*","lawsuits?","legal action","liquidat\\w+",
  "misappropriat\\w+","misconduct","mishandl\\w+","misus\\w+","non-?complian\\w+","offen(?:ce|der)s?","penalis\\w+","penalt\\w+","poor conduct","prison","prohibition orders?","prosecut\\w+",
  "public warnings?","raid(?:s|ed)?","rip(?:ped|ping)?[ -]offs?","ripping off","rogues?","scam(?:s|mers?)?","seiz\\w+","sentenc\\w+","shonky","stop work","struck off","sued","sues",
  "suspended","suspends","suspensions?(?! bridge)","taskforces?","tribunal","underquoting","under investigation","unlawful\\w*","unlicen[cs]ed","unregistered","(?:[vnqa]|sa)cat",
  "licen[cs]es? (?:\\w+ ){0,2}(?:cancelled|revoked|lost)","(?:cancel|los|revok)\\w* (?:\\w+ ){0,2}licen[cs]es?",
  "(?:(?:supreme|county|district|magistrates['’]?|local|federal|high|land and environment) |(?:fac(?:es?|ing)|in|to|before) )court","court (?:actions?|cases?|orders?|rul\\w+|finds?|of appeal)",
  ].join("|")+")\\b|\\b(?:to pay|pays?|costs(?: \\w+){1,5})(?: (?:over|more than|up to|almost|nearly))? \\$\\d","i");

type Notice=Pick<Update,"title"|"summary"|"category">;

/** Whether a notice says someone was accused, penalised or taken to court. An Act or a figure is about nobody. */
export function accuses({title,summary="",category}:Notice) {
  return category!=="legislation" && category!=="data" && action.test(title+"\n"+summary);
}

/** Whether the public site leaves this notice out: a general source's that is no kind addr needs, or anyone's that accuses. */
export function held(source:string,update:Notice) {
  return (general.has(source) && !kind.test(update.title)) || accuses(update);
}
