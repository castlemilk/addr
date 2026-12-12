import { BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial } from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import type { Deep3DBuildingData } from "@/lib/deep-3d-model";
import { roofSolid } from "@/lib/roof-solid";

export interface ModelSelection {
  building: Deep3DBuildingData;
  address: string;
  source: string;
  outlineOnly: boolean;
  preview: boolean;
  defaultEaves: boolean;
  joined: boolean;
}

/** Only export local geometry. Never include the source photograph, nearby
 * properties, lighting, parcel linework or underground rendering skirt. */
export async function exportModel(selection: ModelSelection) {
  const { building, address, source, outlineOnly, preview, defaultEaves, joined } = selection;
  const shell = roofSolid(building);
  if (!shell) return null;
  const { points, groups, measurements } = shell;
  const root = new Group();
  root.name = address.split(",")[0];
  root.userData = {
    address, source, preview, outlineOnly, units: "metres",
    axes: "Positive X east, positive Y up, negative Z north", origin: building.centroid,
    footprintM2: measurements.plan, eaveM: building.eaveHeight, defaultEaves,
    peakM: outlineOnly ? null : measurements.peak,
    slopedAreaM2: outlineOnly ? null : measurements.surface,
    meanPitchDeg: outlineOnly ? null : measurements.pitch * 180 / Math.PI,
    estimatedVolumeM3: outlineOnly ? null : measurements.volume,
    estimatedShape: !outlineOnly && !shell.registered, joinedSeam: joined && shell.registered,
    note: outlineOnly ? "The level cap marks the assumed eave height. Roof shape is unknown."
      : "Heights and slopes are estimates. Walls follow the eaves.",
  };
  function add(name: string, indices: number[], color: number) {
    const xyz = indices.flatMap(index => {
      const [east, north, up] = points[index];
      return [east, up, -north];
    });
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(xyz, 3));
    geometry.computeVertexNormals();
    const material = new MeshStandardMaterial({ name, color, roughness: .86 });
    const mesh = new Mesh(geometry, material);
    mesh.name = name;
    root.add(mesh);
    return mesh;
  }
  const meshes = [
    add(outlineOnly ? "Outline cap" : "Roof", groups.roof, 0x4c918b),
    add("Walls", groups.walls, 0xede6d9),
    add("Base", groups.base, 0x274650),
  ];
  try {
    const data = await new GLTFExporter().parseAsync(root, { binary: true });
    if (!(data instanceof ArrayBuffer)) throw new Error("Expected a binary glTF model");
    const name = [root.name, source, preview ? "preview" : ""].join(" ").trim()
      .toLowerCase().replace(/[^a-z0-9]+/g, "-");
    return { name: `addr-${name}.glb`, blob: new Blob([data], { type: "model/gltf-binary" }) };
  } finally {
    for (const mesh of meshes) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
  }
}
