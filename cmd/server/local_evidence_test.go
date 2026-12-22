package main

import (
	"context"
	"io"
	"strings"
	"testing"
)

func TestLocalEvidenceRequiresLoopback(t *testing.T) {
	for _, flag := range []string{"ADDR_LOCAL_UTILITIES", "ADDR_LOCAL_FLOOD_STUDY"} {
		t.Run(flag, func(t *testing.T) {
			getenv := func(key string) string {
				if key == flag {
					return "1"
				}
				return ""
			}
			// A regression in the guard must not leave this test serving forever.
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			for _, host := range []string{"0.0.0.0", "::", "192.0.2.10"} {
				err := run(ctx, []string{"-properties-only", "-bind", host, "-port", "0"}, getenv, io.Discard, io.Discard)
				if err == nil || !strings.Contains(err.Error(), "loopback") {
					t.Fatalf("bind %s with %s: got %v, want loopback error", host, flag, err)
				}
			}
		})
	}
}
