export const dynamic="force-dynamic";

/** What a property read answers when it's asked for from another device. next.config.ts sends it here. */
const refuse=()=>Response.json({code:"permission_denied",
  message:"Property data only opens on the computer that runs addr. Open addr at localhost there."},
{status:403,headers:{"Cache-Control":"no-store"}});

export { refuse as GET,refuse as POST };
