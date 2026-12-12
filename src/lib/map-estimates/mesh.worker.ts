import { buildMapMeshes, type MeshInput } from "./mesh";

self.onmessage = (event: MessageEvent<{ version: number; input: MeshInput }>) => {
  const { version, input } = event.data;
  const result = buildMapMeshes(input);
  const transfer = result.batches.flatMap(b =>
    [b.positions.buffer, b.normals.buffer, b.colors.buffer, b.uv.buffer,
      ...(b.edges ? [b.edges.buffer] : []), ...(b.indices ? [b.indices.buffer] : [])]);
  self.postMessage({ version, result }, { transfer });
};
