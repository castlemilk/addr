import path from "node:path";

// The local address register, street frontages and Explorer index are rebuilt
// together. A staged copy never replaces the district, survey or study files.
export function localRegisterDirectory() {
  return path.resolve(process.env.ADDR_LOCAL_REGISTER_DIR || "data/property-register");
}

export function localRegisterFile() {
  return path.join(localRegisterDirectory(),"current.sqlite");
}
