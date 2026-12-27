// The index of hints and second looks that the review queues read: hidden roofs, machine labels, the calibration
// sample, lot tags, the small-roof count and notes an assistant left on a roof.
import { workbench } from "../lib/workbench.mjs";

export const about="review queues";
export const build=tools=>workbench(tools,"eyes.py");
