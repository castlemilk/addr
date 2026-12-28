Each file here lists screens of addr and the states mock data puts them in. The checks, the pictures and the table in
docs/local-mock.md all read these lists.

```js
export default [{
  name:"Suburb with everything known",      // unique, plain words
  path:"/suburbs/vic/mooroolbark",          // with its query; a state of its own has an address of its own
  status:200,                               // optional: 404 for a page that says there is nothing there
  state:"full",                             // full, empty, partial, error, long or large
  needs:"data/suburbs",                     // what the screen reads
  text:["Mooroolbark"],                     // words in the page as served, before any script runs
  reads:[{path:"/api/v1/suburbs/21755",status:200,has:["Mooroolbark"]}], // what the page then asks for, and words in the answer
  store:{"addr.scenes.recent":[]},            // optional: what this browser has saved before the page opens
  seen:["Median house price"],              // words on the screen in a browser, once it has loaded
  act:[{press:"Compare",seen:"Side by side"}], // optional: a button or link to press by its words, or a CSS selector, and what shows then
  phone:{seen:["Suburbs"],act:[]},          // optional: what differs on a phone, where some of it is behind a panel or a menu
}];
export const signedIn=[{as:"Pat_Example",...}]; // optional: screens that only a made-up community member sees
```
