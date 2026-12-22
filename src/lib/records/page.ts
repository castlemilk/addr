import type { Reading, RecordQuery } from "./types";

// A complete local address normally fits in one call. Repeated outlines on
// large sites can be expensive. Leave headroom for attribution, the service
// envelope and the worker's 16 MiB line limit, and page by the actual count.
export function readingPage(rows:Reading[],request:RecordQuery) {
  const {offset=0,limit=50} = request;
  const filtered = rows.filter(row => (!request.dimension || row.dimension === request.dimension)
    && (!request.reviewedOnly || row.reviewed));
  const total = filtered.length;
  const readings:Reading[] = [];
  let bytes = 0;
  for (let i=offset; i<total && readings.length<limit; i++) {
    const row = filtered[i];
    const value = request.includeGeometry ? row :
      {...row,geometry:undefined,reviewed:row.reviewed && {...row.reviewed,geometry:undefined}};
    bytes += Buffer.byteLength(JSON.stringify(value))+1;
    if (readings.length && bytes > 3*1024*1024) break;
    readings.push(value);
  }
  const end = offset+readings.length;
  return {page:{offset,limit,total,nextOffset:end<total ? end : null},readings};
}
