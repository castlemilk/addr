// Only these fields can be read into the local inspector. Keep raw codes
// alongside their labels so consumers can compare a value with its source.
type Fields = Readonly<Record<string, string>>;
const status = { SYS_STATE:"State code", DATA_QUALITY_RATING:"Quality code" };
const waterPipe = {
  TYPE:"Type", MATERIAL:"Material", NOMINALSIZE:"Nominal size code", CONST_DATE:"Construction date",
  STATE:"State code", DATA_QUALITY_RATING:"Quality code",
};
const easement = { pfi:"Feature ID", ufi:"Version ID", ufi_created:"Version created" };

export const utilityFields = {
  mw_drains_survey_2021: {},
  vic_watercourses: { name:"Name", water_class:"Class", pfi:"Feature ID" },
  vic_easements_approved: easement,
  vic_easements_proposed: easement,
  yvw_sewer_pipes: {
    PIPE_FUNCTION:"Function", PIPE_MATERIAL:"Material", NOMINAL_PIPE_SIZE:"Nominal size code",
    PIPE_SHAPE:"Shape", CONST_DATE:"Construction date", ...status,
  },
  yvw_sewer_branches: {
    BRANCH_TYPE:"Type", BRANCH_MATERIAL:"Material", BRANCH_SIZE:"Size code",
    BRANCH_BTCD:"Branch description", CONST_DATE:"Construction date", ...status,
  },
  yvw_sewer_access: { APOINT_FUNCTION:"Function", AP_STRUCT_MATERIAL:"Material", ...status },
  yvw_water_pipes: waterPipe,
  yvw_water_service_lines: status,
  yvw_water_hydrants: { TYPE:"Type", ...status },
  yvw_recycled_pipes: waterPipe,
  yvw_recycled_service_lines: status,
  ga_power_lines: { feature_name:"Name", feature_subtype:"Type", capacity_kv:"Voltage (kV)" },
} satisfies Record<string, Fields>;

export const communityFields = {
  power:"Power tag", waterway:"Waterway", manhole:"Cover type", material:"Material", name:"Name",
};

export function utilityAttributes(fields: Fields, row: Record<string,unknown>) {
  return Object.entries(fields).flatMap(([field,label])=>{
    const value = String(row[field] ?? "").trim();
    if (!value || /^(?:0|-100|UNKNOWN|N\/A|NONE|UNSPECIFIED)$/i.test(value)) return [];
    return [{field,label,value}];
  });
}
