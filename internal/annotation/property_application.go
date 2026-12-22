package annotation

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"strconv"
	"strings"
)

// The application belongs to a single approved revision. A second register
// can opt in only for a versioned roof height. The property reader verifies
// both current address bindings and the original field before every use.
type factApplication struct {
	approvedRevision      int64
	peerUUID, peerVersion string
}

func application(item *Item) (factApplication, error) {
	var result factApplication
	raw, exists := item.Metadata["application"]
	if !exists {
		return result, nil
	}
	obj, ok := raw.(Object)
	revision, number := obj["approvedRevision"].(float64)
	if !ok || !number || revision < 2 || revision >= float64(item.Revision) || float64(int64(revision)) != revision ||
		item.Status != "approved" || item.Metadata["share"] != true || item.Metadata["action"] != "correct" {
		return result, invalid("apply a saved, shared and approved correction")
	}
	result.approvedRevision = int64(revision)
	if item.Source["key"] == "roof.height" {
		value, _ := item.Metadata["value"].(string)
		meters, err := strconv.ParseFloat(value, 64)
		if err != nil || !finite(meters) || meters <= 0 || meters > 150 || item.Source["unit"] != "m" || item.Source["original"] == nil {
			return result, invalid("a roof application needs a measured source and a positive height up to 150 m")
		}
	}
	if len(obj) == 1 {
		return result, nil
	}
	result.peerUUID, _ = obj["peerUuid"].(string)
	result.peerVersion, _ = obj["peerVersion"].(string)
	group, _ := obj["groupId"].(string)
	if len(obj) != 4 || item.Source["key"] != "roof.height" || !validID.MatchString(result.peerUUID) ||
		result.peerUUID == item.Source["uuid"] || !factVersion.MatchString(result.peerVersion) ||
		result.peerVersion == item.Source["version"] || !factVersion.MatchString(group) {
		return result, invalid("supply an exact linked roof height and its source revision")
	}
	return result, nil
}

func withoutApplication(meta Object) Object {
	copy := maps.Clone(meta)
	delete(copy, "application")
	return copy
}

func validateApplicationChange(ctx context.Context, old, item *Item) error {
	before, after := old.Metadata["application"], item.Metadata["application"]
	if sameJSON(before, after) {
		return nil
	}
	if ctx.Value(agentReviewWriteKey{}) == true || ctx.Value(factMCPWrite{}) == true {
		return invalid("only a human reviewer can change an application")
	}
	if after == nil && item.Status == "in_review" {
		return nil
	}
	// A rollback retains the approved observation. It cannot silently edit the
	// observation, change its assignment or attach a different linked source.
	if old.Status != "approved" || item.Status != "approved" ||
		!sameJSON(withoutApplication(old.Metadata), withoutApplication(item.Metadata)) ||
		!sameJSON(old.Annotations, item.Annotations) || old.Title != item.Title || old.Notes != item.Notes ||
		!sameJSON(userTags(old.Tags), userTags(item.Tags)) {
		return invalid("apply or roll back an unchanged, approved correction in a separate revision")
	}
	if after != nil {
		next, err := application(item)
		if err != nil {
			return err
		}
		if before != nil || next.approvedRevision != old.Revision {
			return invalid("check the current approval or roll back the previous application first")
		}
	}
	return nil
}

func userTags(tags []string) []string {
	var result []string
	for _, tag := range tags {
		if !strings.HasPrefix(tag, "applied:") {
			result = append(result, tag)
		}
	}
	return result
}

// beginWrite serialises the check and the save, including opposite-direction
// applications. An address cannot acquire two effective values for one field.
func (s *SQLStore) checkApplication(ctx context.Context, tx queryer, old, item *Item) error {
	if item.Status != "approved" || item.Metadata["share"] != true || ctx.Value(agentReviewWriteKey{}) == true {
		return nil
	}
	next, err := application(item)
	if err != nil {
		return err
	}
	if next.peerVersion != "" && old.Metadata["application"] == nil {
		raw, err := s.getDocument(ctx, tx, "item", "fact-"+next.peerVersion)
		if err == nil {
			var peer Item
			if err = json.Unmarshal(raw, &peer); err != nil {
				return err
			}
			if peer.Status == "approved" && peer.Metadata["share"] == true {
				return invalid("the other register has its own shared observation. Review it first")
			}
		} else if !errors.Is(err, ErrNotFound) {
			return err
		}
	}
	check := func(uuid, version string) error {
		opts := ListOptions{ProjectID: "property-data", Adapter: "addr-fact", Status: "approved", Tag: "applied:" + uuid, Limit: 250}
		for {
			rows, cursor, err := s.list(ctx, tx, "item", opts)
			if err != nil {
				return err
			}
			for _, raw := range rows {
				var other Item
				if err = json.Unmarshal(raw, &other); err != nil {
					return err
				}
				if other.ID == item.ID {
					continue
				}
				app, err := application(&other)
				if err != nil {
					return err
				}
				if other.Source["version"] == version || app.peerVersion == version {
					return invalid("a correction already applies to this reading. Roll it back first")
				}
			}
			if cursor == "" {
				return nil
			}
			opts.Cursor = cursor
		}
	}
	if err = check(item.Source["uuid"].(string), item.Source["version"].(string)); err != nil {
		return err
	}
	if next.peerVersion != "" {
		return check(next.peerUUID, next.peerVersion)
	}
	return nil
}
