// This stylesheet travels with the offline document. Scope all its selectors
// so the preview cannot change the surrounding site editor.
export const reportStyle = `
.addr-report {
  background:white; color:#163437; font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
  font-variant-numeric:tabular-nums; letter-spacing:normal; overflow-wrap:anywhere;
  max-width:920px; margin:auto; padding:32px 44px; box-sizing:border-box;
}
.addr-report * { box-sizing:border-box; }
.addr-report section + section { margin-top:42px; }
.addr-report .mast {
  display:flex; align-items:baseline; justify-content:space-between; gap:14px;
  border-bottom:2px solid #176e60; padding-bottom:9px; color:#176e60; font-size:13px; text-align:right;
}
.addr-report .mast b { font-size:25px; line-height:1; letter-spacing:-1.6px; }
.addr-report h2, .addr-report h3, .addr-report h4 {
  margin:21px 0 5px; font-weight:660; letter-spacing:-.025em; line-height:1.15;
}
.addr-report h2 { font-size:2.2em; }
.addr-report h3 { font-size:1.55em; color:#075f51; }
.addr-report h4 { font-size:1.13em; }
.addr-report p { margin:6px 0; }
.addr-report .caption, .addr-report footer { color:#456264; font-size:.9em; }
.addr-report .gap { border-left:3px solid #b86c24; color:#7a420d; padding-left:12px; margin:14px 0; }
.addr-report .plans { display:grid; grid-template-columns:1fr 1fr; gap:22px; margin:17px 0 10px; align-items:center; }
.addr-report .plans > :only-child { grid-column:1/-1; }
.addr-report .plans h4 { margin:0 0 9px; }
.addr-report figure { margin:0; }
.addr-report figcaption { font-size:.94em; color:#204745; font-weight:630; margin-bottom:6px; }
.addr-report img { width:100%; height:auto; display:block; border:1px solid #d9e5e0; border-radius:9px; background:#f2f7f4; }
.addr-report table { width:100%; margin:18px 0 13px; border-collapse:collapse; text-align:right; }
.addr-report th, .addr-report td { text-align:right; border-bottom:1px solid #dce6e0; font-weight:440; padding:8px 9px; }
.addr-report thead th { font-size:.94em; color:#385957; border-bottom-color:#779996; }
.addr-report th:first-child { text-align:left; }
.addr-report .total > * { font-weight:700; color:#075f51; background:#e7f5ed; }
.addr-report footer { border-top:1px solid #a6bdb9; padding-top:7px; margin-top:19px; font-size:.8em; }
.addr-report details { margin-top:20px; border-top:1px solid #d6e5e1; padding-top:16px; }
.addr-report summary { cursor:pointer; font-weight:580; color:#096656; }
.addr-report pre { white-space:pre-wrap; overflow-wrap:anywhere; font:12px/1.5 monospace; }
@media screen and (max-width:695px) {
  .addr-report { font-size:14px; padding:21px 16px; }
  .addr-report .plans { grid-template-columns:1fr; gap:14px; }
  .addr-report .mast, .addr-report table { font-size:12px; }
  .addr-report th, .addr-report td { padding:7px 3px; }
  .addr-report h2 { font-size:1.75em; }
}
@media print {
  .addr-report { padding:0; font-size:10.5pt; line-height:1.4; print-color-adjust:exact; }
  .addr-report section + section { break-before:page; margin:0; }
  .addr-report .plans, .addr-report footer, .addr-report table { break-inside:avoid; }
  .addr-report details { display:none; }
  .addr-report th, .addr-report td { padding:5px; }
}`;
