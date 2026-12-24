import { redirect } from "next/navigation";

// The public front page has its own draft. Until then the suburbs are the front page.
export default function Home() {
  redirect("/suburbs");
}
