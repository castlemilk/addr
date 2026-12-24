package property

import (
	"fmt"
	"net/http"

	"connectrpc.com/connect"
	"connectrpc.com/vanguard"
	"github.com/benebsworth/addr/gen/go/property/v1/propertyv1connect"
	"google.golang.org/protobuf/reflect/protoreflect"
)

// publicMethods is the whole public API. Everything else stays unmounted,
// including reads added later. The web app holds the same list in
// src/lib/public/routes.ts.
var publicMethods = []protoreflect.Name{
	"SearchSuburbs", "GetSuburbProfile", "GetSuburbBoundary", "CompareSuburbs",
}

// MountPublic serves the suburb reads over GET and nothing else. There is no
// Connect handler, so the RPC paths that MCP and SDK clients use are absent,
// and so are the catalogue and OpenAPI document that describe held reads.
func MountPublic(mux *http.ServeMux, reader Reader) error {
	s, err := newService(reader)
	if err != nil {
		return err
	}
	path, handler := propertyv1connect.NewPropertyServiceHandler(s, connect.WithReadMaxBytes(64<<10))
	rest, err := vanguard.NewTranscoder([]*vanguard.Service{
		vanguard.NewService(path, handler, vanguard.WithTargetCodecs(vanguard.CodecProto)),
	})
	if err != nil {
		return fmt.Errorf("mount public property bindings: %w", err)
	}
	for _, name := range publicMethods {
		method := descriptor.Methods().ByName(name)
		if method == nil {
			return fmt.Errorf("unknown public property read %s", name)
		}
		op := s.catalog.Operations[method.Index()]
		read := bindQuery(method, op, rest)
		mux.Handle("GET "+op.Path, noStore(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// These reads have no body. A shared client header must not switch
			// the transcoder to the RPC protocol, which would reach any method.
			r.Body, r.ContentLength = http.NoBody, 0
			r.Header.Del("Connect-Protocol-Version")
			r.Header.Del("Content-Type")
			read.ServeHTTP(w, r)
		})))
	}
	return nil
}
