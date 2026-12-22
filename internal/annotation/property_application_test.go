package annotation

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func TestPropertyApplication(t *testing.T) {
	s := openTestStore(t)
	ctx := t.Context()
	doc := propertyCheckFixture()
	createProject(t, s, doc.ProjectID)
	save := func(item Item) Item {
		t.Helper()
		raw := saveTest(t, s, "item", item.ID, item.Revision, item)
		var got Item
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatal(err)
		}
		return got
	}
	refuse := func(item Item, expected error) {
		t.Helper()
		if _, err := s.Save(ctx, "item", item.ID, item.Revision, "test", raw(t, item)); !errors.Is(err, expected) {
			t.Fatalf("got %v, want %v", err, expected)
		}
	}
	doc.Tags = []string{"applied:unrelated", "owner:Pat"}
	doc = save(doc)
	if strings.Contains(strings.Join(doc.Tags, ","), "applied:") {
		t.Fatal("client supplied an application tag")
	}
	doc.Status = "approved"
	doc.Metadata["application"] = Object{"approvedRevision": float64(1)}
	refuse(doc, ErrInvalid)
	delete(doc.Metadata, "application")
	doc = save(doc)
	peer := propertyCheckFixture()
	peerVersion := strings.Repeat("a", 32)
	peer.ID = "fact-" + peerVersion
	peer.Source["version"] = peerVersion
	peer.Source["uuid"] = "vicmap-addr-1"
	peer = save(peer)
	app := Object{"approvedRevision": float64(2), "peerUuid": peer.Source["uuid"], "peerVersion": peerVersion, "groupId": strings.Repeat("b", 32)}
	doc.Metadata["application"] = app
	doc.Metadata["value"] = "5"
	refuse(doc, ErrInvalid)
	doc.Metadata["value"] = "3.5"
	app["groupId"] = "bad"
	refuse(doc, ErrInvalid)
	app["groupId"] = strings.Repeat("b", 32)
	app["approvedRevision"] = float64(3)
	refuse(doc, ErrInvalid)
	app["approvedRevision"] = float64(2)
	if _, err := s.Save(context.WithValue(ctx, factMCPWrite{}, true), "item", doc.ID, doc.Revision, "agent", raw(t, doc)); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	active := save(doc)
	if active.Status != "approved" || !strings.HasSuffix(strings.Join(active.Tags, ","), "applied:example-pin,applied:vicmap-addr-1") {
		t.Fatal(active.Tags, active.Status)
	}
	refuse(doc, ErrConflict)
	peer.Status = "approved"
	refuse(peer, ErrInvalid)
	active.Metadata["value"] = "4"
	refuse(active, ErrInvalid)
	active.Metadata["value"] = "3.5"
	active.Tags = append(active.Tags, "due:2027-02-01")
	active = save(active)
	delete(active.Metadata, "application")
	rolled := save(active)
	if rolled.Status != "approved" || rolled.Metadata["value"] != "3.5" || strings.Contains(strings.Join(rolled.Tags, ","), "applied:") {
		t.Fatal(rolled)
	}
	peer = save(peer)
	rolled.Metadata["application"] = app
	refuse(rolled, ErrInvalid)
	app["approvedRevision"] = float64(rolled.Revision)
	refuse(rolled, ErrInvalid)
	rolled.Metadata["application"] = Object{"approvedRevision": float64(rolled.Revision)}
	active = save(rolled)
	active.Status = "in_review"
	refuse(active, ErrInvalid)
	delete(active.Metadata, "application")
	if save(active).Status != "in_review" {
		t.Fatal("reopen failed")
	}
	h, err := s.ItemHistory(ctx, doc.ProjectID, doc.ID, "", 20)
	if err != nil || len(h.Changes) != 7 || peer.Revision != 2 {
		t.Fatalf("history: %v, %d", err, len(h.Changes))
	}
}
