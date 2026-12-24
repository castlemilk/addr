import "../../suburbs/suburbs.css";
import WeeklyDigest from "@/components/brief/WeeklyDigest";

export const metadata={title:"Weekly digest | addr",robots:{index:false,follow:false}};

export default function WeeklyPage() {
  return <WeeklyDigest/>;
}
