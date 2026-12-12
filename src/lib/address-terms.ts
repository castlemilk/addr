export const STREET_ABBREVS: Record<string, string[]> = Object.assign(Object.create(null), {
  rd: ["road", "rd"],
  road: ["road", "rd"],
  st: ["street", "st"],
  street: ["street", "st"],
  ave: ["avenue", "ave", "av"],
  av: ["avenue", "ave", "av"],
  avenue: ["avenue", "ave", "av"],
  dr: ["drive", "dr"],
  drive: ["drive", "dr"],
  cl: ["close", "cl"],
  close: ["close", "cl"],
  cres: ["crescent", "cres", "cr"],
  cr: ["crescent", "cres", "cr"],
  crescent: ["crescent", "cres", "cr"],
  ct: ["court", "ct"],
  court: ["court", "ct"],
  hwy: ["highway", "hwy"],
  highway: ["highway", "hwy"],
  pde: ["parade", "pde"],
  parade: ["parade", "pde"],
  pl: ["place", "pl"],
  place: ["place", "pl"],
  tce: ["terrace", "tce"],
  terrace: ["terrace", "tce"],
  ln: ["lane", "ln"],
  lane: ["lane", "ln"],
  bvd: ["boulevard", "bvd", "blvd"],
  blvd: ["boulevard", "bvd", "blvd"],
  boulevard: ["boulevard", "bvd", "blvd"],
  esp: ["esplanade", "esp"],
  esplanade: ["esplanade", "esp"],
  cct: ["circuit", "cct"],
  circuit: ["circuit", "cct"],
  way: ["way"],
  sq: ["square", "sq"],
  square: ["square", "sq"],
});

export function damerauLevenshtein(s1: string, s2: string): number {
  const len1 = s1.length;
  const len2 = s2.length;
  if (len1 === 0) return len2;
  if (len2 === 0) return len1;
  if (s1 === s2) return 0;

  const d: number[][] = Array.from({ length: len1 + 1 }, () =>
    Array(len2 + 1).fill(0)
  );
  for (let i = 0; i <= len1; i++) d[i][0] = i;
  for (let j = 0; j <= len2; j++) d[0][j] = j;

  for (let i = 1; i <= len1; i++) {
    for (let j = 1; j <= len2; j++) {
      const cost = s1[i - 1] === s2[j - 1] ? 0 : 1;
      d[i][j] = Math.min(
        d[i - 1][j] + 1,
        d[i][j - 1] + 1,
        d[i - 1][j - 1] + cost
      );
      if (i > 1 && j > 1 && s1[i - 1] === s2[j - 2] && s1[i - 2] === s2[j - 1]) {
        d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
      }
    }
  }
  return d[len1][len2];
}

/** Accept a prefix, an abbreviation or a short edit. Numeric parts identify
 * different dwellings and must match as written, even for a suggestion. */
export function similarTerm(token: string, word: string) {
  if (/^\d/.test(token)) return token === word;
  if (word.startsWith(token) || STREET_ABBREVS[token]?.includes(word)) return true;
  const edits = token.length >= 8 ? 2 : 1;
  return token.length >= 4 && word.length >= 4 && Math.abs(token.length - word.length) <= edits &&
    damerauLevenshtein(token,word) <= edits;
}
