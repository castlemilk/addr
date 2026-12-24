package main

import (
	"flag"
	"fmt"
	"net"
	"os"
)

// The switches that open private data or turn off a sign-in. A public server
// refuses to start with any of them, so a leftover setting can't open one.
var privateSettings = []string{
	"ADDR_LOCAL_FLOOD_STUDY", "ADDR_LOCAL_UTILITIES", "ADDR_EXPLORER_STUDY", "CRM_NOAUTH", "TILE_GENERATOR_URL",
}

// The site index built with the private flood study. The website looks further,
// in src/lib/public/launch.ts. This is the one file the property reader could open.
const studyIndex = "data/property-register/analysis-local.sqlite"

// checkPublic runs before the public service opens a port. The service has no
// sign-in, so it only ever listens to the website on the same computer.
func checkPublic(fs *flag.FlagSet, getenv func(string) string) error {
	for _, name := range privateSettings {
		if value := getenv(name); value != "" && value != "0" {
			return fmt.Errorf("ADDR_PUBLIC=1 can't run with %s set", name)
		}
	}
	// A preview runs beside local data, and both halves of it answer only this computer.
	if _, err := os.Lstat(studyIndex); err == nil && getenv("ADDR_PUBLIC_PREVIEW") != "1" {
		return fmt.Errorf("ADDR_PUBLIC=1 can't run beside %s, which holds the private flood study", studyIndex)
	}
	if fs.Lookup("crm-noauth").Value.String() == "true" {
		return fmt.Errorf("ADDR_PUBLIC=1 can't run with -crm-noauth")
	}
	if bind := fs.Lookup("bind").Value.String(); bind != "" && !net.ParseIP(bind).IsLoopback() {
		return fmt.Errorf("ADDR_PUBLIC=1 needs a loopback bind address, because the website is the only caller")
	}
	return nil
}
