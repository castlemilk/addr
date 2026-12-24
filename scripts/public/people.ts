import type { Update } from "../../src/lib/updates/model";

/**
 * Words a government uses when it has acted against someone. Such a headline could stay here after a case is dropped or
 * overturned, so the public site leaves it out, and would rather lose a harmless one than guess.
 * No list of words finds every case. Don't rely on this for a regulator that mostly publishes them: read a feed of
 * another kind, as `vic-consumer-law` does.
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

/** Whether a notice says someone was accused, penalised or taken to court. An Act or a figure is about nobody. */
export function accuses({title,summary="",category}:Pick<Update,"title"|"summary"|"category">) {
  return category!=="legislation" && category!=="data" && action.test(title+"\n"+summary);
}
