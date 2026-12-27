// What has been learned from the reviews: the export of checked labels, roof classifiers and detector filters in every
// state the training pages show. addr's own trainers make them. Only the detector is replaced, by one that draws lots.
import { workbench } from "../lib/workbench.mjs";

export const about="training results";
export const build=tools=>workbench(tools,"training.py");
