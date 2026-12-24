package main

import (
	"flag"
	"fmt"
	"net"
)

// The switches that open private data or turn off a sign-in. A public server
// refuses to start with any of them, so a leftover setting can't open one.
var privateSettings = []string{
	"ADDR_LOCAL_FLOOD_STUDY", "ADDR_LOCAL_UTILITIES", "ADDR_EXPLORER_STUDY", "CRM_NOAUTH", "TILE_GENERATOR_URL",
}

// checkPublic runs before the public service opens a port. The service has no
// sign-in, so it only ever listens to the website on the same computer.
func checkPublic(fs *flag.FlagSet, getenv func(string) string) error {
	for _, name := range privateSettings {
		if value := getenv(name); value != "" && value != "0" {
			return fmt.Errorf("ADDR_PUBLIC=1 can't run with %s set", name)
		}
	}
	if fs.Lookup("crm-noauth").Value.String() == "true" {
		return fmt.Errorf("ADDR_PUBLIC=1 can't run with -crm-noauth")
	}
	if bind := fs.Lookup("bind").Value.String(); bind != "" && !net.ParseIP(bind).IsLoopback() {
		return fmt.Errorf("ADDR_PUBLIC=1 needs a loopback bind address, because the website is the only caller")
	}
	return nil
}
