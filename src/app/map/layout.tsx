import type { Metadata } from "next";
import "./map.css";

export const metadata: Metadata = {
  title: "Property map | addr",
  description: "Find an Australian address and inspect the available site analysis, aerial imagery and 3D models.",
};

export default function MapLayout({ children }: { children: React.ReactNode }) {
  return children;
}
