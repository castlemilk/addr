package annotation

import (
	"context"
	"encoding/json"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// One address, field and source revision per document. The property reader
// recomputes the binding against live evidence before using a shared value.
type propertyFactAdapter struct{}
type factMCPWrite struct{}

func (propertyFactAdapter) Info() AdapterInfo {
	return AdapterInfo{
		ID: "addr-fact", Name: "Property check", CoordinateSystem: "WGS84 longitude/latitude",
		GeometryTypes: []string{"Point", "LineString", "Polygon"},
		WriteHints: []string{
			"One immutable property reading per item. Tags address:<uuid> and dimension:<dimension> identify the record.",
			"Human reviewers save an observation, then review the saved revision. Use save_agent_review for a separate assessment. Ordinary MCP edits are refused.",
			"Only approved, explicitly shared values that still match the property source are eligible for addr. Notes and evidence stay in Fieldwork.",
		},
	}
}

var (
	factVersion = regexp.MustCompile("^[0-9a-f]{32}$")
	factName    = regexp.MustCompile("^[a-z][a-z0-9-]{0,39}$")
	factNumber  = regexp.MustCompile(`^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$`)
)

func checkFactValue(source Object, value string) error {
	if err := checkText("reading", value, 1, 512); err != nil {
		return err
	}
	switch source["kind"] {
	case "text":
		return nil
	case "boolean":
		if value != "true" && value != "false" {
			return invalid("choose true or false")
		}
	case "number", "integer":
		n, err := strconv.ParseFloat(value, 64)
		if err != nil || !finite(n) || !factNumber.MatchString(value) {
			return invalid("enter a finite reading in the original unit")
		}
		if source["kind"] == "integer" && (n != math.Trunc(n) || math.Abs(n) > float64(MaxSafeInteger)) {
			return invalid("enter a whole number")
		}
		if low, ok := source["minimum"].(float64); ok && n < low {
			return invalid("reading is below %v", low)
		}
		if high, ok := source["maximum"].(float64); ok && n > high {
			return invalid("reading is above %v", high)
		}
	default:
		return invalid("unsupported property field type")
	}
	return nil
}

func (propertyFactAdapter) Validate(item *Item) error {
	if item.ProjectID != "property-data" {
		return invalid("property checks belong in the property-data project")
	}
	return validateReading(item, "fact-")
}

func validateReading(item *Item, prefix string) error {
	src, meta := item.Source, item.Metadata
	for k := range src {
		if item.Adapter == suburbAdapterID && k == "release" {
			continue
		}
		switch k {
		case "uuid", "address", "key", "dimension", "label", "subject", "source", "version", "kind", "unit", "center", "minimum", "maximum", "original", "geometry":
		default:
			return invalid("unsupported property source field %q", k)
		}
	}
	switch src["kind"] {
	case "number", "integer", "text", "boolean":
	default:
		return invalid("unsupported property field type")
	}
	for name, maxLen := range map[string]int{"uuid": 80, "address": 300, "key": 200, "dimension": 40, "label": 180, "subject": 300, "source": 1024, "version": 32, "kind": 16} {
		value, _ := src[name].(string)
		if err := checkText("property "+name, value, 1, maxLen); err != nil {
			return err
		}
	}
	version := src["version"].(string)
	uuid, dimension := src["uuid"].(string), src["dimension"].(string)
	if !validID.MatchString(uuid) || !factName.MatchString(dimension) || !factVersion.MatchString(version) || item.ID != prefix+version {
		return invalid("property source, address or field ID is invalid")
	}
	if unit, ok := src["unit"].(string); !ok || len(unit) > 60 {
		return invalid("supply the source unit or an empty unit")
	}
	if src["center"] == nil {
		return invalid("the property location is required")
	}
	for _, k := range []string{"minimum", "maximum"} {
		if v, exists := src[k]; exists {
			if n, ok := v.(float64); !ok || !finite(n) {
				return invalid("invalid property field bound")
			}
		}
	}
	if low, ok := src["minimum"].(float64); ok {
		if high, ok := src["maximum"].(float64); ok && high < low {
			return invalid("maximum is lower than minimum")
		}
	}
	if v, exists := src["original"]; exists {
		original, _ := v.(string)
		if err := checkFactValue(src, original); err != nil {
			return err
		}
	}
	if v, exists := src["geometry"]; exists {
		var g Geometry
		raw, err := json.Marshal(v)
		if err != nil || json.Unmarshal(raw, &g) != nil || validateGeometry(g, false) != nil {
			return invalid("invalid source geometry")
		}
	}
	if err := (mapAdapter{}).Validate(item); err != nil {
		return err
	}
	if len(item.Annotations) > 1 {
		return invalid("a property check can have one observation geometry")
	}
	if independent, exists := meta["independent"]; exists {
		if independent != true || (meta["method"] != "survey" && meta["method"] != "site") ||
			meta["action"] != "correct" || meta["share"] != false || meta["application"] != nil ||
			(src["kind"] != "number" && src["kind"] != "integer") || src["original"] == nil {
			return invalid("holdouts require a private, independent numeric site or survey measurement")
		}
	}
	if err := factTags(item, uuid, dimension); err != nil {
		return err
	}
	if meta["action"] == "plan" {
		if item.Status != "unreviewed" || meta["share"] != false || len(item.Annotations) != 0 {
			return invalid("a planned check is private and has no observation or review decision")
		}
		for k, v := range meta {
			switch k {
			case "action", "share":
			case "method", "value", "observedOn", "evidence":
				if v != "" {
					return invalid("start the check before entering a measurement")
				}
			case "brief":
				if text, ok := v.(string); !ok || len([]rune(text)) > 1500 {
					return invalid("keep assignment instructions under 1501 characters")
				}
			case "closed":
				if _, ok := v.(bool); !ok {
					return invalid("invalid assignment state")
				}
			default:
				return invalid("an assignment cannot contain %q", k)
			}
		}
		return nil
	}
	if item.Status == "unreviewed" {
		return invalid("put a recorded observation in review")
	}
	when, _ := meta["observedOn"].(string)
	date, err := time.Parse(time.DateOnly, when)
	if err != nil || date.After(time.Now().UTC().Add(14*time.Hour)) {
		return invalid("enter the actual observation date as YYYY-MM-DD")
	}
	switch meta["method"] {
	case "site", "survey", "photo", "record", "other":
	default:
		return invalid("choose how the property was checked")
	}
	evidence, _ := meta["evidence"].(string)
	if err := checkText("supporting evidence", evidence, 1, 3000); err != nil {
		return err
	}
	share, ok := meta["share"].(bool)
	if !ok {
		return invalid("choose whether this check can be shown in addr")
	}
	value, ok := meta["value"].(string)
	if !ok {
		return invalid("the reading must be a string in the original unit")
	}
	switch meta["action"] {
	case "flag":
		if share || value != "" {
			return invalid("a flagged reading has no replacement and stays in Fieldwork")
		}
	case "confirm", "correct":
		if err := checkFactValue(src, value); err != nil {
			return err
		}
		if meta["action"] == "confirm" && src["original"] != value {
			return invalid("confirmation must keep the source value")
		}
	default:
		return invalid("choose confirmation, correction or flag")
	}
	return nil
}

// Address, dimension and action are derived. Allow a single assignee and
// follow-up per reading so queue filters and the editor always agree.
func factTags(item *Item, uuid, dimension string) error {
	action, _ := item.Metadata["action"].(string)
	closed := action == "plan" && item.Metadata["closed"] == true
	tags := []string{"address:" + uuid, "dimension:" + dimension, action}
	if item.Adapter == suburbAdapterID {
		tags[0] = "suburb:" + strings.TrimPrefix(uuid, "sal-")
	}
	if closed {
		tags = append(tags, "closed")
	}
	if item.Metadata["independent"] == true {
		tags = append(tags, "holdout")
	}
	var owner, due bool
	for _, tag := range item.Tags {
		tag = strings.TrimSpace(tag)
		key, value, _ := strings.Cut(tag, ":")
		value = strings.TrimSpace(value)
		if item.Adapter == suburbAdapterID && strings.EqualFold(key, "suburb") {
			continue
		}
		switch strings.ToLower(key) {
		case "address", "dimension", "flag", "correct", "confirm", "plan", "closed", "applied", "holdout":
			continue
		case "owner":
			if owner || checkText("owner", value, 1, 60) != nil {
				return invalid("choose a single owner")
			}
			owner = true
			tag = "owner:" + value
		case "due":
			if _, err := time.Parse(time.DateOnly, value); due || err != nil {
				return invalid("enter a single follow-up date as YYYY-MM-DD")
			}
			due = true
			tag = "due:" + value
		}
		tags = append(tags, tag)
	}
	if action == "plan" && !owner && !due && !closed {
		return invalid("choose an owner or due date to plan a check")
	}
	app, err := application(item)
	if err != nil {
		return err
	}
	if app.approvedRevision > 0 {
		tags = append(tags, "applied:"+uuid)
		if app.peerUUID != "" {
			tags = append(tags, "applied:"+app.peerUUID)
		}
	}
	if len(tags) > 100 {
		return invalid("too many property tags")
	}
	item.Tags = tags
	return nil
}

func validateFactTransition(ctx context.Context, old, item *Item) error {
	if ctx.Value(factMCPWrite{}) == true {
		return invalid("use save_agent_review for a separate property assessment")
	}
	if item.Metadata["independent"] == true && old.Revision > 0 && old.Metadata["action"] != "plan" &&
		(!sameJSON(item.Metadata, old.Metadata) || !sameJSON(item.Annotations, old.Annotations)) {
		return invalid("a held-out measurement must be recorded before review. Record a new observation to remove the holdout")
	}
	if err := validateApplicationChange(ctx, old, item); err != nil {
		return err
	}
	if old.Revision == 0 {
		if item.Metadata["action"] == "plan" && item.Metadata["closed"] == true {
			return invalid("only an existing assignment can be closed")
		}
		if item.Status == "approved" || item.Status == "rejected" {
			return invalid("save the observation first, then review the saved revision")
		}
		return nil
	}
	if !sameJSON(old.Source, item.Source) || old.ProjectID != item.ProjectID {
		return invalid("the address, field and source are immutable. Start a new check against the updated source")
	}
	if item.Metadata["action"] == "plan" && old.Metadata["action"] != "plan" {
		return invalid("a plan cannot replace an observation. Update the follow-up instead")
	}
	if old.Metadata["action"] == "plan" && item.Metadata["action"] != "plan" && item.Status != "in_review" {
		return invalid("record the observation before reviewing it")
	}
	changed := !sameJSON(withoutApplication(item.Metadata), withoutApplication(old.Metadata)) || !sameJSON(item.Annotations, old.Annotations)
	if changed && item.Metadata["application"] != nil {
		return invalid("reopen the check before editing an applied correction")
	}
	if changed && (item.Status == "approved" || item.Status == "rejected") {
		item.Status = "in_review"
	}
	if item.Status == "approved" && old.Status != "approved" && old.Status != "in_review" {
		return invalid("put this observation in review before approving it")
	}
	if item.Status == "rejected" && strings.TrimSpace(item.Notes) == "" {
		return invalid("record the reason for rejection in the review notes")
	}
	return nil
}

// A reading can cite a particular revision in the same workspace. The link
// is evidence, never an edit or an instruction to update the cited item.
func (s *SQLStore) checkEvidenceLink(ctx context.Context, tx queryer, old, item *Item) error {
	ref, exists := item.Metadata["reference"]
	if !exists || ctx.Value(agentReviewWriteKey{}) == true {
		return nil
	}
	applying := old.Metadata["application"] == nil && item.Metadata["application"] != nil
	if !applying && sameJSON(ref, old.Metadata["reference"]) && (item.Status != "approved" || old.Status == "approved") {
		return nil
	}
	link, ok := ref.(Object)
	id, _ := link["id"].(string)
	if !ok || checkID(id) != nil || id == item.ID {
		return invalid("select an existing Fieldwork item")
	}
	data, err := s.getDocument(ctx, tx, "item", id)
	if err != nil {
		return invalid("linked evidence is no longer available. Choose another item or remove the link")
	}
	var cited Item
	if err := json.Unmarshal(data, &cited); err != nil {
		return err
	}
	if isFact(cited.Adapter) || !sameJSON(link, Object{
		"id": cited.ID, "title": cited.Title, "projectId": cited.ProjectID, "revision": cited.Revision,
	}) {
		return invalid("linked evidence changed. Reopen the original and link its current revision before approving")
	}
	return nil
}
