import { homePhoto } from "@/lib/homes/read";

export const dynamic="force-dynamic";

export async function GET(_request:Request,{params}:{params:Promise<{file:string}>}) {
  const photo=homePhoto((await params).file);
  if (!photo) return new Response(null,{status:404});
  return new Response(new Uint8Array(photo.bytes),{headers:{"Content-Type":photo.type,"Cache-Control":"private, max-age=300","X-Content-Type-Options":"nosniff"}});
}
