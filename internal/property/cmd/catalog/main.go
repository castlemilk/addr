// Command catalog writes the browser snapshot of the live GetCatalog RPC.
package main

import (
	"encoding/json"
	"flag"
	"log"
	"os"

	"github.com/benebsworth/addr/internal/property"
	"google.golang.org/protobuf/encoding/protojson"
)

func main() {
	out := flag.String("out", "src/gen/property/v1/catalog.json", "catalogue snapshot path")
	flag.Parse()
	catalog, err := property.Catalog()
	if err != nil {
		log.Fatal(err)
	}
	data, err := (protojson.MarshalOptions{EmitUnpopulated: true}).Marshal(catalog)
	if err != nil {
		log.Fatal(err)
	}
	// Stable keys and whitespace across Go versions and protobuf builds.
	var snapshot any
	if err = json.Unmarshal(data, &snapshot); err != nil {
		log.Fatal(err)
	}
	data, err = json.MarshalIndent(snapshot, "", "  ")
	if err != nil {
		log.Fatal(err)
	}
	if err = os.WriteFile(*out, append(data, '\n'), 0644); err != nil {
		log.Fatal(err)
	}
}
