package annotation

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
)

const suburbAdapterID = "addr-suburb"

func isFact(adapter string) bool {
	return adapter == "addr-fact" || adapter == suburbAdapterID
}

// Suburb reviews use the same revision, attachment and reviewer safeguards as
// property checks. They cannot be shared with the public property reader.
type suburbFactAdapter struct{}

func (suburbFactAdapter) Info() AdapterInfo {
	return AdapterInfo{
		ID: suburbAdapterID, Name: "Suburb check", CoordinateSystem: "WGS84 longitude/latitude",
		GeometryTypes: []string{"Point", "LineString", "Polygon"},
		WriteHints: []string{
			"Private observations against a particular locality, field and release. Human decisions stay in this workspace.",
			"Agents must use save_agent_review to append a separate assessment.",
		},
	}
}

var (
	salKey      = regexp.MustCompile("^sal-[1-8][0-9]{4}$")
	releaseHash = regexp.MustCompile("^[0-9a-f]{64}$")
)

func suburbVersion(release, uuid, key string) string {
	hash := sha256.Sum256([]byte(release + "|" + uuid + "|" + key))
	return hex.EncodeToString(hash[:16])
}

func (suburbFactAdapter) Validate(item *Item) error {
	if item.ProjectID != "suburb-data" || item.Metadata["share"] != false {
		return invalid("suburb observations stay private in the suburb-data project")
	}
	for k := range item.Metadata {
		switch k {
		case "action", "value", "method", "evidence", "observedOn", "share", "reference":
		default:
			return invalid("unsupported suburb check field %q", k)
		}
	}
	if item.Metadata["action"] == "plan" {
		return invalid("choose a suburb observation to review")
	}
	uuid, _ := item.Source["uuid"].(string)
	release, _ := item.Source["release"].(string)
	key, _ := item.Source["key"].(string)
	if !salKey.MatchString(uuid) || !releaseHash.MatchString(release) ||
		item.Source["version"] != suburbVersion(release, uuid, key) {
		return invalid("suburb observation does not match this SAL, release and field")
	}
	return validateReading(item, "suburb-")
}
