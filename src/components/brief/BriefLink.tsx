import Link from "next/link";
import { Newspaper } from "lucide-react";
import { briefUrl } from "@/lib/brief/model";

export default function BriefLink({place,className="su-button"}:{place:string;className?:string}) {
  return <Link className={className} prefetch={false} href={briefUrl(place)}>
    <Newspaper size={16} aria-hidden/>Local brief
  </Link>;
}
