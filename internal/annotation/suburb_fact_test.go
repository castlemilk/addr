package annotation

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func suburbFixture() Item {
	d := propertyCheckFixture()
	d.Adapter, d.ProjectID, d.Title = suburbAdapterID, "suburb-data", "Mooroolbark · population"
	v := strings.Repeat("d", 64)
	key := "population"
	ver := suburbVersion(v, "sal-21755", key)
	d.ID = "suburb-" + ver
	d.Source = Object{"uuid": "sal-21755", "release": v, "label": "Population", "address": "Mooroolbark, VIC",
		"version": ver, "unit": "people", "key": key, "dimension": "census", "kind": "integer", "minimum": 0.0,
		"original": "123", "subject": "SAL 21755", "source": "Fixture", "center": []any{145.32, -37.8}}
	d.Metadata["value"], d.Metadata["share"] = "124", false
	return d
}

func TestSuburbFactVersions(t *testing.T) {
	s := openTestStore(t)
	ctx := t.Context()
	d := suburbFixture()
	createProject(t, s, d.ProjectID)
	for _, mutate := range []func(*Item){
		func(i *Item) { i.Metadata["share"] = true },
		func(i *Item) { i.Source["release"] = strings.Repeat("a", 64) },
		func(i *Item) { i.Source["uuid"] = "sal-21754" },
		func(i *Item) { i.Source["key"] = "price" },
		func(i *Item) { i.Status = "approved" },
		func(i *Item) { i.Metadata["application"] = Object{"approvedRevision": 1} },
		func(i *Item) { i.Metadata["value"] = "125.5" },
		func(i *Item) { i.Metadata["reference"] = Object{"id": "foreign"} },
	} {
		invalid := suburbFixture()
		mutate(&invalid)
		if _, err := s.Save(ctx, "item", d.ID, 0, "test", raw(t, invalid)); !errors.Is(err, ErrInvalid) {
			t.Fatalf("invalid suburb observation: %v", err)
		}
	}
	save := func() {
		t.Helper()
		data := saveTest(t, s, "item", d.ID, d.Revision, d)
		d = Item{}
		if err := json.Unmarshal(data, &d); err != nil {
			t.Fatal(err)
		}
	}
	save()
	if strings.Join(d.Tags, ",") != "suburb:21755,dimension:census,correct" {
		t.Fatal(d.Tags)
	}
	d.Source["original"] = "125"
	if _, err := s.Save(ctx, "item", d.ID, 1, "test", raw(t, d)); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	d.Source["original"] = "123"
	d.Status = "approved"
	if _, err := s.Save(context.WithValue(ctx, factMCPWrite{}, true), "item", d.ID, 1, "test", raw(t, d)); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	save()
	if d.Status != "approved" {
		t.Fatal(d.Status)
	}
	d.Metadata["value"] = "130"
	save()
	if d.Status != "in_review" {
		t.Fatal("changed value retained approval")
	}
	d.Status = "approved"
	save()
	history, err := s.ItemHistory(ctx, d.ProjectID, d.ID, "", 10)
	if err != nil || len(history.Changes) != 4 {
		t.Fatal(err)
	}
	var prior Item
	if err = json.Unmarshal(history.Changes[1].Document, &prior); err != nil {
		t.Fatal(err)
	}
	d.Metadata = prior.Metadata
	d.Status = "in_review"
	save()
	if d.Revision != 5 || d.Metadata["value"] != "124" || d.Status != "in_review" {
		t.Fatal("restore must append a fresh observation")
	}
	if err = s.Delete(ctx, "item", d.ID, 5, "test"); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
}
