package annotation

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// Browser tests never use the configured Fieldwork server, Firebase credentials
// or a saved workspace. The real bridge verifier, access checks, storage and
// generated Connect handlers run against a fresh database for each invocation.
func TestTeamBrowser(t *testing.T) {
	if os.Getenv("FIELDWORK_TEAM_BROWSER") != "1" {
		t.Skip("run task verify:fieldwork-teams to exercise Chrome")
	}
	root := openTestStore(t)
	w, err := NewWorkspaces(t.Context(), root, "")
	if err != nil {
		t.Fatal(err)
	}
	h, err := NewHTTPHandler(root, HTTPConfig{Token: legacyTestKey, Workspaces: w, IdentityBridgeKey: bridgeTestKey})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(res http.ResponseWriter, r *http.Request) {
		uid := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		switch uid {
		case "fixture-owner", "fixture-editor", "fixture-reviewer", "fixture-viewer":
		default:
			http.Error(res, "Unknown fixture account", http.StatusUnauthorized)
			return
		}
		body, err := io.ReadAll(http.MaxBytesReader(res, r.Body, 4<<20))
		if err != nil {
			http.Error(res, "Invalid fixture body", http.StatusBadRequest)
			return
		}
		team := r.Header.Get(TeamHeader)
		signed := signedWorkspaceRequest(t, BridgeIdentity{UID: uid, Team: team}, r.Method, r.URL.RequestURI(), body)
		signed.Header.Set(TeamHeader, team)
		h.ServeHTTP(res, signed)
	}))
	defer server.Close()
	cmd := exec.CommandContext(t.Context(), "node", "scripts/verify-fieldwork-teams.mjs", server.URL)
	cmd.Dir = "../.."
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		t.Fatal(err)
	}
}
