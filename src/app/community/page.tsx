import Community from "@/components/community/Community";
import "../suburbs/suburbs.css";
import "./community.css";
import "./updates.css";
import "./topics.css";
import "./voices.css";

export const dynamic="force-dynamic";
export const metadata={title:"Community | addr",robots:{index:false,follow:false}};

export default function CommunityPage() {
  return <Community/>;
}
