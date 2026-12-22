package property

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"connectrpc.com/connect"
	statuspb "google.golang.org/genproto/googleapis/rpc/status"
	"google.golang.org/protobuf/encoding/protojson"
)

func TestDiscoveryWithoutReader(t *testing.T) {
	reader := NewExplorer(filepath.Join(t.TempDir(), "absent.cjs"))
	t.Cleanup(reader.Close)
	server := serve(t, reader.Read)
	get(t, server, "/api/v1", 200)
	data := get(t, server, "/api/v1/search?q=Cambridge", 503)
	var status statuspb.Status
	if err := protojson.Unmarshal(data, &status); err != nil || status.Code != int32(connect.CodeUnavailable) || strings.Contains(status.Message, "absent.cjs") {
		t.Fatalf("unexpected service error: %s (%v)", data, err)
	}
	equalJSON(t, get(t, server, "/api/v1/openapi.json", 200), specification)
}

// Exercise the real pipes without bootstrapping the app or installing a register.
func TestExplorerReads(t *testing.T) {
	if _, err := exec.LookPath("node"); err != nil {
		t.Skip("Node is required for the Explorer reader")
	}
	file := filepath.Join(t.TempDir(), "reader.cjs")
	err := os.WriteFile(file, []byte(`
require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  const {operation, request} = JSON.parse(line);
  if (operation === "block") return;
  if (operation === "crash") process.exit(1);
  if (operation === "bad") return console.log("malformed");
  if (operation === "missing") return console.log(JSON.stringify({status:422,error:"No surface"}));
  console.log(JSON.stringify({data:request}));
});
`), 0600)
	if err != nil {
		t.Fatal(err)
	}

	reader := NewExplorer(file)
	t.Cleanup(reader.Close)
	echo := func(n int) {
		input := fmt.Appendf(nil, `{"q":"address %d"}`, n)
		data, err := reader.Read(t.Context(), "echo", input)
		if err != nil || !json.Valid(data) || string(input) != string(data) {
			t.Errorf("request %s got %q, %v", input, data, err)
		}
	}

	var group sync.WaitGroup
	for i := range 12 {
		group.Go(func() { echo(i) })
	}
	group.Wait()

	for operation, want := range map[string]connect.Code{"bad": connect.CodeUnavailable, "crash": connect.CodeUnavailable, "missing": connect.CodeFailedPrecondition} {
		if _, err := reader.Read(t.Context(), operation, []byte("{}")); connect.CodeOf(err) != want {
			t.Fatalf("expected %s for %s, got %v", want, operation, err)
		}
		echo(12)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if _, err := reader.Read(ctx, "block", []byte("{}")); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected a deadline, got %v", err)
	}
	echo(13)
}

func TestSuburbsDuringDistrictScan(t *testing.T) {
	if _, err := exec.LookPath("node"); err != nil {
		t.Skip("Node is required for the Explorer reader")
	}
	file := filepath.Join(t.TempDir(), "reader.cjs")
	err := os.WriteFile(file, []byte(`
require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  const {operation} = JSON.parse(line);
  console.log(JSON.stringify({data: {operation, pid: process.pid}}));
});
`), 0600)
	if err != nil {
		t.Fatal(err)
	}
	reader := NewExplorer(file)
	t.Cleanup(reader.Close)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	pid := func(op string) int {
		t.Helper()
		data, err := reader.Read(ctx, op, []byte("{}"))
		if err != nil {
			t.Fatal(err)
		}
		var result struct {
			Operation string
			PID       int
		}
		if err := json.Unmarshal(data, &result); err != nil || result.Operation != op || result.PID <= 0 {
			t.Fatalf("%s response: %s, %v", op, data, err)
		}
		return result.PID
	}

	district := pid("sites")
	// Hold the district slot for the entire test without relying on sleeps.
	reader.properties.busy <- struct{}{}
	defer func() { <-reader.properties.busy }()
	national := pid("suburbs")
	if district == national {
		t.Fatal("national requests share the occupied district reader")
	}
	for _, op := range []string{"suburbProfile", "suburbBoundary", "suburbProperties", "compareSuburbs", "comparables", "valuation"} {
		if pid(op) != national {
			t.Fatalf("%s did not reuse the suburb reader", op)
		}
	}
}
