import AnnotationWorkspace from "../../components/annotations/AnnotationWorkspace";

export const metadata = {
  title: "Fieldwork | Property data and annotations",
  description: "Check property data, review changes and annotate places, scenes and imagery.",
};

export default function AnnotationsPage() {
  return <AnnotationWorkspace mapHref="/map" localPort={process.env.NEXT_PUBLIC_FIELDWORK_PORT} />;
}
