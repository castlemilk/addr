package main

import (
	"context"
	"io"
	"strings"
	"testing"
)

func TestPublicRefusesPrivateSettings(t *testing.T) {
	// A regression in the guard must not leave this test serving forever.
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	start := func(env map[string]string, args ...string) error {
		env["ADDR_PUBLIC"] = "1"
		return run(ctx, append([]string{"-port", "0"}, args...), func(key string) string { return env[key] }, io.Discard, io.Discard)
	}
	for _, name := range privateSettings {
		if err := start(map[string]string{name: "1"}); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: got %v", name, err)
		}
	}
	if err := start(map[string]string{}, "-crm-noauth"); err == nil || !strings.Contains(err.Error(), "crm-noauth") {
		t.Errorf("-crm-noauth: got %v", err)
	}
	for _, host := range []string{"0.0.0.0", "::", "192.0.2.10", "addr.example"} {
		if err := start(map[string]string{}, "-bind", host); err == nil || !strings.Contains(err.Error(), "loopback") {
			t.Errorf("bind %s: got %v", host, err)
		}
	}
	// It needs no geo, tile or CRM store, and starts on this computer alone.
	if err := start(map[string]string{"DB_PATH": "/nowhere/missing.db"}); err != nil {
		t.Errorf("public start: %v", err)
	}
}
