/** Every link in the public site's menu and footer. scripts/test-public-pages.mjs checks that each one opens. */
export const menu:[name:string,href:string][]=[["Suburbs","/suburbs"],["News","/news"],["Local brief","/brief"],["Weekly digest","/brief/weekly"]];
export const footer:[name:string,links:[name:string,href:string][]][]=[
  ["Suburbs",[["Find a suburb","/#search"],["Browse Australia","/suburbs"]]],
  ["Keep up",[["News","/news"],["Local brief","/brief"],["Weekly digest","/brief/weekly"]]],
  ["About",[["Data credits","/credits"],["Privacy","/privacy"],["Terms","/terms"]]],
];
