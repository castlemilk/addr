// The scan of the whole district: its map squares, their photographs and roofs, the evidence for each roof, whose land
// it stands on, and a run that is still going with squares done, failed and waiting.
import { workbench } from "../lib/workbench.mjs";

export const about="district scan";
export const build=tools=>workbench(tools,"processing.py");
