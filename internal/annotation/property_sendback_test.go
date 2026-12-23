package annotation

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func testPropertySendBack(t *testing.T, s *SQLStore) {
	t.Helper()
	ctx := context.Background()
	doc := propertyCheckFixture()
	createProject(t, s, doc.ProjectID)
	save := func() {
		t.Helper()
		data := saveTest(t, s, "item", doc.ID, doc.Revision, doc)
		doc = Item{}
		if err := json.Unmarshal(data, &doc); err != nil {
			t.Fatal(err)
		}
	}
	refused := func(edit func(*Item)) {
		t.Helper()
		var next Item
		_ = json.Unmarshal(raw(t, doc), &next)
		edit(&next)
		if _, err := s.Save(ctx, "item", next.ID, next.Revision, "test", raw(t, next)); !errors.Is(err, ErrInvalid) {
			t.Fatalf("save error %v, want invalid", err)
		}
	}
	mark := func(v *Item) { v.Tags = append(v.Tags, sentBackTag); v.Notes = "Measure to the gutter" }

	refused(mark) // Nothing is saved yet, so there is nothing to return.
	save()
	refused(func(v *Item) { mark(v); v.Notes = " " })
	refused(func(v *Item) { mark(v); v.Metadata["value"] = "4" })
	mark(&doc)
	save()
	if doc.Status != "in_review" || !sentBack(&doc) {
		t.Fatal("the check was not sent back", doc)
	}
	found, _, err := s.List(ctx, "item", ListOptions{ProjectID: doc.ProjectID, Status: "in_review", Tag: sentBackTag})
	if err != nil || len(found) != 1 {
		t.Fatal("a returned check could not be found", err, len(found))
	}

	// A due date or note is not an answer. A second look by an assistant isn't either.
	doc.Tags = append(doc.Tags, "due:2027-01-09")
	save()
	assessed, err := (&Service{Store: s}).Call(ctx, "SaveAgentReview", Object{"itemId": doc.ID, "expectedRevision": doc.Revision,
		"reviewer": "helper", "decision": "uncertain", "notes": "Synthetic second look"})
	if err != nil {
		t.Fatal(err)
	}
	doc = Item{}
	_ = json.Unmarshal(raw(t, assessed["item"]), &doc)
	if !sentBack(&doc) || len(doc.AgentReviews) != 1 {
		t.Fatal("a second look or a new date answered the reviewer", doc)
	}

	// A changed observation answers it, whatever tags the client sends.
	doc.Metadata["evidence"] = "Synthetic tape check to the gutter"
	save()
	if sentBack(&doc) || slices.ContainsFunc(doc.Tags, isSentBackTag) || doc.Notes != "Measure to the gutter" {
		t.Fatal("the answered check still reads as sent back", doc)
	}

	// Taking it back and deciding both clear it.
	mark(&doc)
	save()
	doc.Tags = slices.DeleteFunc(doc.Tags, isSentBackTag)
	save()
	if sentBack(&doc) {
		t.Fatal("the check was not taken back")
	}
	mark(&doc)
	save()
	doc.Status = "approved"
	save()
	if doc.Status != "approved" || slices.ContainsFunc(doc.Tags, isSentBackTag) {
		t.Fatal("a decided check still reads as sent back", doc)
	}

	// An applied reading stays applied. It has to be reopened, on purpose, first.
	doc.Metadata["application"] = Object{"approvedRevision": doc.Revision}
	save()
	applied := doc.Revision
	refused(func(v *Item) { mark(v); v.Status = "in_review"; delete(v.Metadata, "application") })
	stored, err := s.Get(ctx, "item", doc.ID)
	var now Item
	if err != nil || json.Unmarshal(stored, &now) != nil || now.Revision != applied || now.Metadata["application"] == nil {
		t.Fatal("a refused send back touched the applied reading", err, now)
	}
	delete(doc.Metadata, "application")
	doc.Status = "in_review"
	save()
	mark(&doc)
	save()

	// The history keeps the reason and who gave it.
	history, err := s.ItemHistory(ctx, doc.ProjectID, doc.ID, "", 100)
	if err != nil || int64(len(history.Changes)) != doc.Revision {
		t.Fatal(err, len(history.Changes))
	}
	returned := 0
	for _, change := range history.Changes {
		var then Item
		if json.Unmarshal(change.Document, &then) == nil && sentBack(&then) && then.Notes == "Measure to the gutter" && change.Actor != "" {
			returned++
		}
	}
	if returned != 6 {
		t.Fatalf("history shows %d returned revisions", returned)
	}
}

func TestPropertySendBack(t *testing.T) { testPropertySendBack(t, openTestStore(t)) }

func TestSendBackLeavesHoldoutsAlone(t *testing.T) {
	s := openTestStore(t)
	doc := propertyCheckFixture()
	createProject(t, s, doc.ProjectID)
	doc.Metadata["share"], doc.Metadata["independent"] = false, true
	_ = json.Unmarshal(saveTest(t, s, "item", doc.ID, 0, doc), &doc)
	doc.Tags, doc.Notes = append(doc.Tags, sentBackTag), "Try again"
	if _, err := s.Save(t.Context(), "item", doc.ID, doc.Revision, "test", raw(t, doc)); !errors.Is(err, ErrInvalid) {
		t.Fatalf("a held-out measurement was sent back: %v", err)
	}
}

// Records written before this existed are read and saved exactly as they were.
func TestSendBackKeepsOlderRecords(t *testing.T) {
	s := openTestStore(t)
	createProject(t, s, "property-data")
	const older = `{"id":"fact-cccccccccccccccccccccccccccccccc","revision":3,"createdAt":"2025-02-01T00:00:00Z","updatedAt":"2025-02-03T00:00:00Z",` +
		`"projectId":"property-data","title":"Example property · roof height","adapter":"addr-fact","source":{"address":"Example property","center":[145.32,-37.8],` +
		`"dimension":"roofs","key":"roof.height","kind":"number","label":"Roof height","minimum":0,"original":"3","source":"Synthetic ground","subject":"House","unit":"m",` +
		`"uuid":"example-pin","version":"cccccccccccccccccccccccccccccccc"},"metadata":{"action":"correct","evidence":"Synthetic tape check","method":"site","observedOn":"2025-01-01",` +
		`"share":true,"value":"3.5"},"tags":["address:example-pin","dimension:roofs","correct","owner:Rae","north side"],"status":"STATUS","notes":"An older note","annotations":[]}`
	for _, status := range []string{"in_review", "approved", "rejected"} {
		body := string(raw(t, json.RawMessage(strings.Replace(older, "STATUS", status, 1))))
		if _, err := s.db.Exec("INSERT OR REPLACE INTO annotation_documents (kind,id,project_id,revision,body) VALUES ('item','fact-cccccccccccccccccccccccccccccccc','property-data',3,$1)", body); err != nil {
			t.Fatal(err)
		}
		// Starting the server again runs no change over them.
		if err := s.Migrate(t.Context()); err != nil {
			t.Fatal(err)
		}
		got, err := s.Get(t.Context(), "item", "fact-cccccccccccccccccccccccccccccccc")
		if err != nil || string(got) != body {
			t.Fatalf("an older %s record changed: %v\n%s", status, err, got)
		}
		var doc Item
		_ = json.Unmarshal(got, &doc)
		if sentBack(&doc) {
			t.Fatal("an older record reads as sent back")
		}
		tags := slices.Clone(doc.Tags)
		slices.Sort(tags)
		doc.Notes = "A new note"
		var saved Item
		_ = json.Unmarshal(saveTest(t, s, "item", doc.ID, 3, doc), &saved)
		slices.Sort(saved.Tags)
		if saved.Status != status || !slices.Equal(saved.Tags, tags) {
			t.Fatalf("saving an older %s record changed it: %v", status, saved)
		}
	}
}

func TestTeamSendBack(t *testing.T) { testTeamSendBack(t, openTestStore(t)) }

// Every step goes through the signed HTTP boundary as one member of the team.
func testTeamSendBack(t *testing.T, root *SQLStore) {
	t.Helper()
	w, err := NewWorkspaces(t.Context(), root, "")
	if err != nil {
		t.Fatal(err)
	}
	h, err := NewHTTPHandler(root, HTTPConfig{Token: legacyTestKey, Workspaces: w, IdentityBridgeKey: bridgeTestKey})
	if err != nil {
		t.Fatal(err)
	}
	rpc := func(id BridgeIdentity, method string, data Object, status int) Object {
		t.Helper()
		req := signedWorkspaceRequest(t, id, "POST", "/api/v1/rpc/"+method, raw(t, data))
		if id.Team != "" {
			req.Header.Set(TeamHeader, id.Team)
		}
		out := httptest.NewRecorder()
		h.ServeHTTP(out, req)
		if out.Code != status {
			t.Fatalf("%s %s: expected %d, got %d %s", id.UID, method, status, out.Code, out.Body.String())
		}
		var result Object
		if json.Unmarshal(out.Body.Bytes(), &result) != nil {
			t.Fatal("invalid response body")
		}
		return result
	}
	owner := BridgeIdentity{UID: "back-owner"}
	owner.Team = rpc(owner, "CreateTeam", Object{"name": "Return checks", "memberName": "Pat"}, 200)["id"].(string)
	member := func(uid, name, role string, revision int) BridgeIdentity {
		t.Helper()
		id := BridgeIdentity{UID: uid}
		rpc(id, "GetInfo", Object{}, 200)
		id.Team = owner.Team
		rpc(owner, "SetTeamMember", Object{"teamId": owner.Team, "uid": uid, "name": name, "role": role, "expectedRevision": revision}, 200)
		return id
	}
	editor := member("back-editor", "Rae", "editor", 1)
	reviewer := member("back-reviewer", "Sam", "reviewer", 2)
	viewer := member("back-viewer", "Lee", "viewer", 3)
	member("back-former", "Kit", "editor", 4)
	rpc(editor, "SaveProject", Object{"project": Object{"id": "property-data", "name": "Checks"}, "expectedRevision": 0}, 200)

	item := propertyCheckFixture()
	save := func(id BridgeIdentity, status int, edit func(*Item)) {
		t.Helper()
		var next Item
		_ = json.Unmarshal(raw(t, item), &next)
		if edit != nil {
			edit(&next)
		}
		out := rpc(id, "SaveItem", Object{"item": next, "expectedRevision": next.Revision}, status)
		if status == 200 {
			item = Item{}
			_ = json.Unmarshal(raw(t, out["item"]), &item)
		}
	}
	back := func(name string) func(*Item) {
		return func(v *Item) {
			v.Tags = slices.DeleteFunc(v.Tags, func(tag string) bool { return strings.HasPrefix(tag, "owner:") })
			if name != "" {
				v.Tags = append(v.Tags, "owner:"+name)
			}
			v.Tags, v.Notes = append(v.Tags, sentBackTag), "Measure to the gutter"
		}
	}
	unmark := func(v *Item) { v.Tags = slices.DeleteFunc(v.Tags, isSentBackTag) }
	answer := func(v *Item) { v.Metadata["value"] = "3.7" }

	save(editor, 200, func(v *Item) { v.Tags = []string{"owner:Kit"} })
	save(editor, 403, back("Rae"))
	save(viewer, 403, back("Rae"))
	save(reviewer, 400, back(""))
	save(reviewer, 400, back("Lee"))
	// Kit leaves. Their name stays on the check, but nothing can be handed back to them.
	rpc(owner, "SetTeamMember", Object{"teamId": owner.Team, "uid": "back-former", "name": "Kit", "role": "removed", "expectedRevision": 5}, 200)
	save(reviewer, 400, back("Kit"))
	save(reviewer, 200, back("Rae"))
	if !sentBack(&item) {
		t.Fatal("the reviewer's return was not kept", item)
	}
	save(editor, 400, unmark)
	save(viewer, 403, answer)
	save(editor, 200, answer)
	if sentBack(&item) || item.Status != "in_review" {
		t.Fatal("the editor's answer did not go back to review", item)
	}
	save(owner, 200, back("Rae"))
	save(owner, 200, unmark)
	save(reviewer, 200, func(v *Item) { v.Status = "approved" })
	approved := item.Revision
	save(reviewer, 200, func(v *Item) { v.Metadata["application"] = Object{"approvedRevision": approved} })
	for _, id := range []BridgeIdentity{owner, reviewer} {
		save(id, 400, func(v *Item) { back("Rae")(v); v.Status = "in_review"; delete(v.Metadata, "application") })
	}
	save(editor, 403, func(v *Item) { back("Rae")(v); v.Status = "in_review"; delete(v.Metadata, "application") })
	if item.Metadata["application"] == nil {
		t.Fatal("the applied reading was rolled back")
	}
}
