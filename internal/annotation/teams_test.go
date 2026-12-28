package annotation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestTeamWorkspaces(t *testing.T) {
	testTeamWorkspaces(t, openTestStore(t))
}

func testTeamWorkspaces(t *testing.T, root *SQLStore) {
	t.Helper()
	w, err := NewWorkspaces(t.Context(), root, "")
	if err != nil {
		t.Fatal(err)
	}
	h, err := NewHTTPHandler(root, HTTPConfig{Token: legacyTestKey, Workspaces: w, IdentityBridgeKey: bridgeTestKey})
	if err != nil {
		t.Fatal(err)
	}
	call := func(id BridgeIdentity, path string, body Object, status int) Object {
		t.Helper()
		method := "POST"
		var payload []byte
		if body != nil {
			payload = raw(t, body)
		} else {
			method = "GET"
		}
		req := signedWorkspaceRequest(t, id, method, path, payload)
		if id.Team != "" {
			req.Header.Set(TeamHeader, id.Team)
		}
		out := httptest.NewRecorder()
		h.ServeHTTP(out, req)
		if out.Code != status {
			t.Fatalf("%s %s: expected %d, got %d %s", id.UID, path, status, out.Code, out.Body.String())
		}
		var result Object
		if json.Unmarshal(out.Body.Bytes(), &result) != nil {
			t.Fatal("invalid response body")
		}
		return result
	}
	rpc := func(id BridgeIdentity, method string, data Object, status int) Object {
		t.Helper()
		return call(id, "/api/v1/rpc/"+method, data, status)
	}
	person := BridgeIdentity{UID: "field-owner"}
	editor := BridgeIdentity{UID: "field-editor"}
	reviewer := BridgeIdentity{UID: "field-reviewer"}
	reader := BridgeIdentity{UID: "field-viewer"}
	stranger := BridgeIdentity{UID: "field-other"}
	for _, id := range []BridgeIdentity{person, editor, reviewer, reader, stranger} {
		info := call(id, "/api/v1/info", nil, 200)
		if info["workspace"].(map[string]any)["teams"] != true || info["accountUid"] != id.UID {
			t.Fatal(info)
		}
	}
	project := Object{"project": Object{"id": "private", "name": "Private evidence"}, "expectedRevision": 0}
	rpc(person, "SaveProject", project, 200)
	create := Object{"name": "District checks", "memberName": "Pat"}
	team := rpc(person, "CreateTeam", create, 200)["id"].(string)
	if !teamPattern.MatchString(team) {
		t.Fatal(team)
	}
	rpc(person, "CreateTeam", create, 400)
	owner := person
	owner.Team = team
	for _, id := range []*BridgeIdentity{&editor, &reviewer, &reader, &stranger} {
		id.Team = team
	}
	call(stranger, "/api/v1/info", nil, 403)
	if len(call(owner, "/api/v1/projects", nil, 200)["projects"].([]any)) != 0 {
		t.Fatal("private records leaked")
	}
	for _, id := range []BridgeIdentity{person, {UID: person.UID, Team: team}} {
		req := signedWorkspaceRequest(t, id, "GET", "/api/v1/info", nil)
		if id.Team == "" {
			req.Header.Set(TeamHeader, team)
		}
		out := httptest.NewRecorder()
		h.ServeHTTP(out, req)
		if out.Code != 403 {
			t.Fatal("unsigned team selector accepted")
		}
	}
	req := httptest.NewRequest("GET", "/api/v1/info", nil)
	req.Header.Set("Authorization", "Bearer "+legacyTestKey)
	req.Header.Set(TeamHeader, team)
	out := httptest.NewRecorder()
	h.ServeHTTP(out, req)
	if out.Code != 403 {
		t.Fatal("legacy token saw a team")
	}
	req = httptest.NewRequest("POST", "/api/v1/rpc/CreateTeam", strings.NewReader("{}"))
	req.Header.Set("Authorization", "Bearer "+legacyTestKey)
	out = httptest.NewRecorder()
	h.ServeHTTP(out, req)
	if out.Code != 403 {
		t.Fatal("unsigned management accepted")
	}
	change := func(id BridgeIdentity, name, role string, revision int) Object {
		return Object{"teamId": team, "uid": id.UID, "name": name, "role": role, "expectedRevision": revision}
	}
	rpc(person, "SetTeamMember", change(editor, "Rae", "editor", 1), 403)
	rpc(owner, "SetTeamMember", change(owner, "Pat", "removed", 1), 400)
	rpc(owner, "SetTeamMember", change(editor, "Rae", "owner", 1), 400)
	rpc(owner, "SetTeamMember", change(BridgeIdentity{UID: "new-account"}, "Rae", "editor", 1), 400)
	rpc(owner, "SetTeamMember", change(editor, "Rae", "editor", 1), 200)
	rpc(owner, "SetTeamMember", change(reviewer, "rae", "reviewer", 2), 400)
	rpc(owner, "SetTeamMember", change(reviewer, "Sam", "reviewer", 2), 200)
	rpc(owner, "SetTeamMember", change(reader, "Lee", "viewer", 3), 200)
	rpc(editor, "SetTeamMember", change(stranger, "Other", "viewer", 4), 403)
	rpc(reviewer, "SetTeamMember", change(stranger, "Other", "viewer", 4), 403)
	rpc(owner, "SetTeamMember", change(reader, "Lee", "editor", 3), 409)
	visible := rpc(reader, "ListTeams", Object{}, 200)
	if len(visible["members"].([]any)) != 4 || len(visible["events"].([]any)) != 0 {
		t.Fatal(visible)
	}
	if _, ok := visible["members"].([]any)[0].(map[string]any)["uid"]; ok {
		t.Fatal("member ID in public roster")
	}
	rpc(reader, "SaveProject", project, 403)
	const connect = "/annotation.v1.AnnotationService/"
	call(reader, connect+"SaveProject", Object{"data": project}, 403)
	call(editor, connect+"SaveProject", Object{"data": Object{"project": Object{"id": "property-data", "name": "Checks"}, "expectedRevision": 0}}, 200)
	rpc(editor, "SaveProject", Object{"project": Object{"id": "protected-review", "name": "Human decisions"}, "expectedRevision": 0}, 403)
	if len(call(person, "/api/v1/projects", nil, 200)["projects"].([]any)) != 1 {
		t.Fatal("shared records leaked into personal workspace")
	}
	var item Item
	save := func(id BridgeIdentity, status int) {
		t.Helper()
		v := rpc(id, "SaveItem", Object{"item": item, "expectedRevision": item.Revision}, status)
		if status == 200 {
			item = Item{}
			if err := json.Unmarshal(raw(t, v["item"]), &item); err != nil {
				t.Fatal(err)
			}
		}
	}
	// The same approval and isolation boundary applies to suburb observations.
	rpc(editor, "SaveProject", Object{"project": Object{"id": "suburb-data", "name": "Suburb checks"}, "expectedRevision": 0}, 200)
	item = suburbFixture()
	save(reader, 403)
	save(editor, 200)
	item.Status = "approved"
	save(editor, 403)
	save(reviewer, 200)
	call(person, "/api/v1/items/"+item.ID, nil, 404)
	call(stranger, "/api/v1/items/"+item.ID, nil, 403)
	item.Status = "in_review"
	save(editor, 403)
	save(reviewer, 200)
	item = propertyCheckFixture()
	item.Tags = []string{"owner:Unknown"}
	save(editor, 400)
	item.Tags = []string{"owner:Lee"}
	save(editor, 400)
	item.Tags = []string{"owner:Rae"}
	save(reader, 403)
	save(editor, 200)
	item.Status = "approved"
	save(editor, 403)
	save(reviewer, 200)
	item.Metadata["application"] = Object{"approvedRevision": 2}
	save(editor, 403)
	save(reviewer, 200)
	delete(item.Metadata, "application")
	item.Status = "in_review"
	save(editor, 403)
	save(reviewer, 200)
	rep := call(reader, "/api/v1/items/"+item.ID, nil, 200)
	if rep["item"].(map[string]any)["revision"] != float64(4) {
		t.Fatal("team read failed")
	}
	call(stranger, "/api/v1/items/"+item.ID, nil, 403)
	call(person, "/api/v1/items/"+item.ID, nil, 404)
	call(reader, "/mcp", Object{}, 403)
	rpc(editor, "DeleteItem", Object{"id": item.ID, "expectedRevision": item.Revision}, 403)
	rpc(reviewer, "DeleteItem", Object{"id": item.ID, "expectedRevision": item.Revision}, 403)
	// Everyone sees who made each change by name. Account IDs are the owner's to see.
	actors := func(id BridgeIdentity, data Object) string {
		t.Helper()
		out := []string{}
		for _, entry := range rpc(id, "ListChanges", data, 200)["changes"].([]any) {
			c := entry.(map[string]any)
			if c["kind"] == "item" {
				out = append(out, fmt.Sprint(c["actorName"], "=", c["actor"]))
			}
		}
		return strings.Join(out, " ")
	}
	oneItem := Object{"projectId": "property-data", "itemId": item.ID, "limit": 10}
	everything := Object{"projectId": "property-data", "limit": 50}
	for _, data := range []Object{oneItem, everything} {
		for _, id := range []BridgeIdentity{editor, reviewer, reader} {
			if got := actors(id, data); strings.Contains(got, "user:") || !strings.HasSuffix(got, "Sam=Sam") || !strings.Contains(got, "Rae=Rae") {
				t.Fatalf("%s sees %s", id.UID, got)
			}
		}
		if got := actors(owner, data); !strings.HasSuffix(got, "Sam=user:"+reviewer.UID) || !strings.Contains(got, "Rae=user:"+editor.UID) {
			t.Fatal(got)
		}
	}
	// Simulate a request authenticated before a role change reaching storage after it.
	stale, err := w.resolve(t.Context(), editor)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.WithValue(t.Context(), workspaceKey{}, stale)
	rpc(owner, "SetTeamMember", change(editor, "Rae", "viewer", 4), 200)
	if _, err = stale.store.Save(ctx, "item", item.ID, item.Revision, "user:"+editor.UID, raw(t, item)); !errors.Is(err, errTeamPermission) {
		t.Fatalf("stale role write: %v", err)
	}
	save(editor, 403)
	rpc(owner, "SetTeamMember", change(editor, "Rae", "removed", 5), 200)
	call(editor, "/api/v1/info", nil, 403)
	rpc(editor, "ExportProject", Object{"projectId": "property-data"}, 403)
	if got := actors(reader, oneItem); strings.Contains(got, "Rae") || strings.Contains(got, "user:") || !strings.Contains(got, "A former member=A former member") {
		t.Fatal(got)
	}
	if got := actors(owner, oneItem); !strings.Contains(got, "Rae=user:"+editor.UID) {
		t.Fatal(got)
	}
	rpc(owner, "SetTeamMember", change(stranger, "Rae", "editor", 6), 400)
	audit := rpc(owner, "ListTeams", Object{}, 200)["events"].([]any)
	if len(audit) != 6 || audit[0].(map[string]any)["previous"] != "viewer" || audit[0].(map[string]any)["role"] != "removed" || audit[0].(map[string]any)["actor"] != "user:"+owner.UID {
		t.Fatal(audit)
	}
	rpc(owner, "SetTeamMember", change(editor, "Rae", "editor", 6), 200)
	call(editor, "/api/v1/items/"+item.ID, nil, 200)
	history, err := stale.store.ItemHistory(t.Context(), "property-data", item.ID, "", 10)
	if err != nil || len(history.Changes) != 4 || history.Changes[3].Actor != "user:"+reviewer.UID {
		t.Fatalf("team history %v %v", history, err)
	}
}
