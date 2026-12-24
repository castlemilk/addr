import "./suburbs.css";
import Link from "next/link";
import { Shell } from "@/components/suburbs/Common";

export default function UnknownPlace() {
  return <Shell><main className="su-width"><h1>Locality unavailable</h1>
    <p>Check the state and suburb name against the current ABS geography.</p>
    <Link className="su-text" href="/suburbs">Find a suburb</Link>
  </main></Shell>;
}
