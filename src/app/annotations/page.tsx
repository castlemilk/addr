import { daylightFonts } from "../../lib/daylight-fonts";
import AnnotationWorkspace from "../../components/annotations/AnnotationWorkspace";
import Reports from "../../components/annotations/admin/Reports";

export const metadata = {
  title: "Fieldwork | Run addr and check its data",
  description: "Check property data, review changes and annotate places, scenes and imagery.",
};

export default function AnnotationsPage() {
  // Passed in from here, so Fieldwork built on its own never contains the reported posts page.
  return <div className={daylightFonts}><AnnotationWorkspace mapHref="/map" localPort={process.env.NEXT_PUBLIC_FIELDWORK_PORT} reports={<Reports />} /></div>;
}
