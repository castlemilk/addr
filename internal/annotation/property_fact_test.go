package annotation

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func propertyCheckFixture() Item {
	v := strings.Repeat("c", 32)
	return Item{Base: Base{ID: "fact-" + v}, ProjectID: "property-data", Title: "Example property · roof height", Adapter: "addr-fact", Status: "in_review",
		Source: Object{"uuid": "example-pin", "address": "Example property", "label": "Roof height", "version": v, "unit": "m", "key": "roof.height", "dimension": "roofs",
			"kind": "number", "minimum": 0.0, "original": "3", "subject": "House", "source": "Synthetic ground", "center": []any{145.32, -37.8}},
		Metadata: Object{"value": "3.5", "method": "site", "action": "correct", "share": true, "observedOn": "2025-01-01", "evidence": "Synthetic tape check"}}
}

func TestPropertyCheckRevisionAndReview(t *testing.T) {
	ctx := context.Background()
	s := openTestStore(t)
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
	refused := func(want error) {
		t.Helper()
		_, err := s.Save(ctx, "item", doc.ID, doc.Revision, "test", raw(t, doc))
		if !errors.Is(err, want) {
			t.Fatalf("save error %v, want %v", err, want)
		}
	}
	doc.Status = "approved"
	refused(ErrInvalid)
	doc.Status = "in_review"
	save()
	if strings.Join(doc.Tags, ",") != "address:example-pin,dimension:roofs,correct" {
		t.Fatal(doc.Tags)
	}
	doc.Revision = 0
	refused(ErrConflict)
	doc.Revision = 1
	doc.Source["original"] = "4.5"
	refused(ErrInvalid)
	doc.Source["original"] = "3"
	doc.Status = "approved"
	if _, err := s.Save(context.WithValue(ctx, factMCPWrite{}, true), "item", doc.ID, 1, "test", raw(t, doc)); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	save()
	if doc.Status != "approved" {
		t.Fatal(doc)
	}
	doc.Metadata["value"] = "3.9"
	save()
	if doc.Status != "in_review" {
		t.Fatal("a new reading kept the old approval")
	}
	doc.Status = "approved"
	save()
	doc.Annotations = []Annotation{{ID: "position", Geometry: Geometry{Type: "Point", Coordinates: raw(t, []float64{145.32, -37.8})}}}
	save()
	if doc.Status != "in_review" {
		t.Fatal("moved geometry retained approval")
	}
	doc.Status = "rejected"
	refused(ErrInvalid)
	doc.Notes = "Test refusal"
	save()
	if err := s.Delete(ctx, "item", doc.ID, doc.Revision, "test"); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	feed, err := s.Changes(ctx, doc.ProjectID, "0", 100)
	if err != nil || len(feed.Changes) != 7 {
		t.Fatal(err, len(feed.Changes))
	}
	history, err := s.ItemHistory(ctx, doc.ProjectID, doc.ID, "", 2)
	if err != nil || !history.HasMore || len(history.Changes) != 2 || history.Changes[0].Revision != 1 {
		t.Fatal(err, history)
	}
	page, err := s.ItemHistory(ctx, doc.ProjectID, doc.ID, history.NextCursor, 10)
	if err != nil || page.HasMore || len(page.Changes) != 4 || page.Changes[3].Revision != 6 {
		t.Fatal(err, page)
	}
	other, err := s.ItemHistory(ctx, "other", doc.ID, "", 10)
	if err != nil || len(other.Changes) != 0 {
		t.Fatal("mixed project history")
	}
}

func TestInvalidPropertyChecks(t *testing.T) {
	for _, edit := range []func(*Item){
		func(v *Item) { v.Source["url"] = "/ignored" },
		func(v *Item) { v.Source["maximum"] = -1.0 },
		func(v *Item) {
			delete(v.Source, "original")
			v.Source["kind"] = "unknown"
			v.Metadata["action"] = "flag"
			v.Metadata["share"] = false
			v.Metadata["value"] = ""
		},
		func(v *Item) { v.Metadata["value"] = "-1" },
		func(v *Item) { v.Metadata["value"] = "NaN" },
		func(v *Item) { v.Metadata["value"] = "2 m" },
		func(v *Item) { v.Metadata["evidence"] = " " },
		func(v *Item) { v.Metadata["observedOn"] = "2024-02-31" },
		func(v *Item) { v.Metadata["observedOn"] = "2999-01-01" },
		func(v *Item) { v.Metadata["action"] = "confirm" },
		func(v *Item) { v.Metadata["action"] = "flag"; v.Metadata["value"] = "" },
		func(v *Item) { v.Source["kind"] = "integer" },
		func(v *Item) { v.Source["center"] = []any{181., 0.} },
		func(v *Item) { v.ProjectID = "mooroolbark-review" },
		func(v *Item) { v.ID = "other" },
	} {
		v := propertyCheckFixture()
		edit(&v)
		if err := (propertyFactAdapter{}).Validate(&v); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected refusal for %v", v)
		}
	}
	v := propertyCheckFixture()
	v.Metadata["value"] = "0"
	if err := (propertyFactAdapter{}).Validate(&v); err != nil {
		t.Fatalf("zero: %v", err)
	}
}

// The forms allow 3,000 characters. A degree sign takes two bytes, and used to push evidence that fits over the limit.
func TestTextLimitsCountCharacters(t *testing.T) {
	v := propertyCheckFixture()
	v.Metadata["evidence"] = strings.Repeat("20° ", 749) + "20°"
	if err := (propertyFactAdapter{}).Validate(&v); err != nil {
		t.Fatalf("2,999 characters: %v", err)
	}
	v.Metadata["evidence"] = strings.Repeat("°", 3001)
	if err := (propertyFactAdapter{}).Validate(&v); !errors.Is(err, ErrInvalid) {
		t.Fatal("3,001 characters were accepted")
	}
	if checkText("title", strings.Repeat("é", 300), 1, 300) != nil || checkText("title", strings.Repeat("é", 301), 1, 300) == nil {
		t.Fatal("a title isn't counted in characters")
	}
}

func TestPropertyCheckCitesOneEvidenceRevision(t *testing.T) {
	ctx := context.Background()
	s := openTestStore(t)
	doc := propertyCheckFixture()
	createProject(t, s, doc.ProjectID)
	createProject(t, s, "photos")
	original := Item{Base: Base{ID: "site-visit"}, ProjectID: "photos", Adapter: "map", Status: "unreviewed", Title: "Observation map", Source: Object{"center": []any{145.3, -37.8}}}
	saveTest(t, s, "item", original.ID, 0, original)
	ref := Object{"id": original.ID, "projectId": original.ProjectID, "title": original.Title, "revision": 1}
	doc.Metadata["reference"] = ref
	saveTest(t, s, "item", doc.ID, 0, doc)
	original.Title = "Site visit"
	saveTest(t, s, "item", original.ID, 1, original)
	doc.Status = "approved"
	if _, err := s.Save(ctx, "item", doc.ID, 1, "test", raw(t, doc)); !errors.Is(err, ErrInvalid) {
		t.Fatal("stale reference accepted", err)
	}
	ref["revision"] = 2
	ref["title"] = original.Title
	doc.Status = "in_review"
	saveTest(t, s, "item", doc.ID, 1, doc)
	doc.Status = "approved"
	saveTest(t, s, "item", doc.ID, 2, doc)
	rawDoc, err := s.Get(ctx, "item", original.ID)
	if err != nil || json.Unmarshal(rawDoc, &original) != nil || original.Status != "unreviewed" || original.Revision != 2 {
		t.Fatal("affected the linked document")
	}
}

func TestPropertyCheckAgentAssessmentRemainsSeparate(t *testing.T) {
	ctx := context.Background()
	s := openTestStore(t)
	doc := propertyCheckFixture()
	createProject(t, s, doc.ProjectID)
	saveTest(t, s, "item", doc.ID, 0, doc)
	svc := &Service{Store: s}
	_, err := svc.saveAgentReview(ctx, Object{"itemId": doc.ID, "expectedRevision": 1, "reviewer": "local-test", "decision": "approved", "notes": "Synthetic evidence only"})
	if err != nil {
		t.Fatal(err)
	}
	body, err := s.Get(ctx, "item", doc.ID)
	if err != nil || json.Unmarshal(body, &doc) != nil || doc.Status != "in_review" || len(doc.AgentReviews) != 1 {
		t.Fatal("assessment became a human approval", err)
	}
	subject := doc.AgentReviews[0].Subject
	if !sameJSON(subject["reading"], doc.Metadata) {
		t.Fatal("agent evidence binding missing")
	}
	doc.Metadata["value"] = "7"
	saveTest(t, s, "item", doc.ID, doc.Revision, doc)
	body, err = s.Get(ctx, "item", doc.ID)
	if err != nil || json.Unmarshal(body, &doc) != nil || !sameJSON(doc.AgentReviews[0].Subject, subject) || sameJSON(subject["reading"], doc.Metadata) {
		t.Fatal("original assessment did not remain attached to its reading")
	}
}

func TestPropertyAssignmentLifecycle(t *testing.T) {
	ctx := context.Background()
	s := openTestStore(t)
	doc := propertyCheckFixture()
	createProject(t, s, doc.ProjectID)
	doc.Status = "unreviewed"
	doc.Metadata = Object{"action": "plan", "share": false, "brief": "Confirm from site"}
	refuse := func(d Item) {
		t.Helper()
		if _, err := s.Save(ctx, "item", d.ID, d.Revision, "test", raw(t, d)); !errors.Is(err, ErrInvalid) {
			t.Fatalf("unexpected assignment result: %v", err)
		}
	}
	save := func() {
		t.Helper()
		data := saveTest(t, s, "item", doc.ID, doc.Revision, doc)
		doc = Item{}
		if err := json.Unmarshal(data, &doc); err != nil {
			t.Fatal(err)
		}
	}
	for _, tags := range [][]string{nil, {"due:2026-02-30"}, {"owner: "}, {"owner:A", "Owner:B"}, {"due:2026-01-01", "due:2026-01-01"}} {
		doc.Tags = tags
		refuse(doc)
	}
	doc.Tags = []string{"owner: Visits ", "due:2026-06-09", "closed", "address:wrong", "confirm"}
	for k, v := range (Object{"share": true, "closed": true, "value": "2", "evidence": "Invented", "method": "site", "observedOn": "2025-10-09", "reference": Object{}}) {
		bad := doc
		bad.Metadata = Object{"action": "plan", "share": false}
		bad.Metadata[k] = v
		refuse(bad)
	}
	save()
	if strings.Join(doc.Tags, ",") != "address:example-pin,dimension:roofs,plan,owner:Visits,due:2026-06-09" {
		t.Fatal(doc.Tags)
	}
	for _, status := range []string{"in_review", "approved", "rejected"} {
		bad := doc
		bad.Status = status
		refuse(bad)
	}
	doc.Metadata["closed"] = true
	save()
	if doc.Tags[3] != "closed" {
		t.Fatal(doc.Tags)
	}
	doc.Metadata["closed"] = false
	save()
	doc.Metadata = propertyCheckFixture().Metadata
	doc.Status = "approved"
	refuse(doc)
	doc.Status = "in_review"
	save()
	if strings.Contains(strings.Join(doc.Tags, ","), "plan") {
		t.Fatal(doc.Tags)
	}
	doc.Status = "approved"
	save()
	doc.Tags = []string{"due:2027-01-01"}
	save()
	if doc.Status != "approved" || doc.Metadata["value"] != "3.5" {
		t.Fatal(doc)
	}
	doc.Status = "unreviewed"
	doc.Metadata = Object{"action": "plan", "share": false}
	refuse(doc)
}

func TestIndependentMeasurement(t *testing.T) {
	s := openTestStore(t)
	item := propertyCheckFixture()
	createProject(t, s, item.ProjectID)
	save := func() {
		t.Helper()
		b := saveTest(t, s, "item", item.ID, item.Revision, item)
		item = Item{}
		if err := json.Unmarshal(b, &item); err != nil {
			t.Fatal(err)
		}
	}
	refuse := func() {
		t.Helper()
		if _, err := s.Save(t.Context(), "item", item.ID, item.Revision, "observer", raw(t, item)); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected refusal, got %v", err)
		}
	}
	item.Metadata["independent"] = true
	refuse()
	item.Metadata["share"] = false
	item.Metadata["method"] = "photo"
	refuse()
	item.Metadata["method"] = "survey"
	item.Metadata["value"] = "3"
	item.Metadata["action"] = "confirm"
	refuse()
	item.Metadata["action"] = "correct"
	item.Tags = []string{"HOLDOUT", "holdout:fake"}
	save()
	if len(item.Tags) != 4 || item.Tags[3] != "holdout" {
		t.Fatal(item.Tags)
	}
	item.Status = "approved"
	item.Metadata["value"] = "3.25"
	refuse()
	item.Metadata["value"] = "3"
	item.Notes = "Reviewed the independent observation"
	save()
	item.Metadata["share"] = true
	refuse()
	delete(item.Metadata, "independent")
	save()
	if item.Status != "in_review" || strings.Contains(strings.Join(item.Tags, ","), "holdout") {
		t.Fatal(item)
	}
	item.Metadata["independent"] = true
	item.Metadata["share"] = false
	refuse()
}
