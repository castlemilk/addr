package property

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func publicStatus(t *testing.T, server *httptest.Server, method, path string, header http.Header) int {
	t.Helper()
	req, err := http.NewRequest(method, server.URL+path, strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	if header != nil {
		req.Header = header
	}
	res, err := server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	_, _ = io.Copy(io.Discard, res.Body)
	return res.StatusCode
}

func TestPublicServesOnlySuburbReads(t *testing.T) {
	var asked []string
	mux := http.NewServeMux()
	if err := MountPublic(mux, readFunc(func(_ context.Context, op string, _ []byte) ([]byte, error) {
		asked = append(asked, op)
		return []byte(`{}`), nil
	})); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)

	catalog, err := Catalog()
	if err != nil {
		t.Fatal(err)
	}
	fill := strings.NewReplacer("{sal}", "21755", "{key}", "29790", "{layer}", "roofs")
	want := []string{"suburbs", "suburbProfile", "suburbBoundary", "compareSuburbs"}
	var open []string
	for _, op := range catalog.Operations {
		path := fill.Replace(op.Path)
		if op.OperationId == "compareSuburbs" {
			path += "?codes=21755,21354"
		}
		status := publicStatus(t, server, http.MethodGet, path, nil)
		if status == http.StatusOK {
			open = append(open, op.OperationId)
		} else if status != http.StatusNotFound {
			t.Errorf("GET %s: got %d, want 200 or 404", path, status)
		}
		for _, method := range []string{http.MethodPost, http.MethodPut, http.MethodDelete, http.MethodPatch} {
			if status := publicStatus(t, server, method, path, nil); status != http.StatusNotFound && status != http.StatusMethodNotAllowed {
				t.Errorf("%s %s: got %d", method, path, status)
			}
		}
		// The RPC paths carry the same reads for MCP and SDK clients.
		for _, method := range []string{http.MethodGet, http.MethodPost} {
			for _, kind := range []string{"application/json", "application/proto", "application/grpc", "application/grpc-web+proto"} {
				if status := publicStatus(t, server, method, op.Procedure, http.Header{"Content-Type": {kind}, "Connect-Protocol-Version": {"1"}}); status != http.StatusNotFound {
					t.Errorf("%s %s as %s: got %d, want 404", method, op.Procedure, kind, status)
				}
			}
		}
	}
	if !slices.Equal(open, want) || !slices.Equal(asked, want) {
		t.Fatalf("open %v, read %v, want %v", open, asked, want)
	}
	// A protocol header on an open path can't turn it into another read.
	publicStatus(t, server, http.MethodGet, "/api/v1/suburbs", http.Header{"Content-Type": {"application/grpc"}, "Connect-Protocol-Version": {"1"}})
	for _, op := range asked {
		if !slices.Contains(want, op) {
			t.Errorf("read %s", op)
		}
	}
}

// The website and this service each hold the list. A read on one alone would
// be a dead link or an open door.
func TestPublicListMatchesWebsite(t *testing.T) {
	source, err := os.ReadFile("../../src/lib/public/routes.ts")
	if err != nil {
		t.Fatal(err)
	}
	_, block, found := strings.Cut(string(source), "publicProperty={")
	if !found {
		t.Fatal("routes.ts has no publicProperty list")
	}
	block, _, _ = strings.Cut(block, "\n};")
	var website []string
	for _, m := range regexp.MustCompile(`(?m)^\s*"([^"]+)":`).FindAllStringSubmatch(block, -1) {
		website = append(website, strings.ReplaceAll(m[1], ":sal", "{sal}"))
	}
	var service []string
	for _, name := range publicMethods {
		service = append(service, operation(descriptor.Methods().ByName(name)).Path)
	}
	if !slices.Equal(website, service) {
		t.Fatalf("website %v, service %v", website, service)
	}
}
