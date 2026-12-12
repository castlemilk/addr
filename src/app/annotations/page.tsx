import AnnotationWorkspace from "../../components/annotations/AnnotationWorkspace";

export const metadata = {
  title: "Fieldwork | Annotation workspace",
  description: "Draw, label, and review images and places in one annotation workspace.",
};

export default function AnnotationsPage() {
  return <AnnotationWorkspace mapHref="/map" />;
}
