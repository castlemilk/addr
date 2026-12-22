import WeeklyDigest from "@/components/brief/WeeklyDigest";
import "../../suburbs/suburbs.css";

export const metadata={title:"Weekly digest | addr",robots:{index:false,follow:false}};

export default function WeeklyPage() {
  return <WeeklyDigest/>;
}
