package property

import (
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"connectrpc.com/connect"
	"connectrpc.com/vanguard"
	pv "github.com/benebsworth/addr/gen/go/property/v1"
	"github.com/benebsworth/addr/gen/go/property/v1/propertyv1connect"
	statuspb "google.golang.org/genproto/googleapis/rpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/reflect/protoreflect"
)

// Mount exposes one service. Vanguard uses its google.api.http bindings to
// transcode REST to the same generated Connect-Go handler used by SDK clients.
func Mount(mux *http.ServeMux, reader Reader) error {
	s, err := newService(reader)
	if err != nil {
		return err
	}
	path, handler := propertyv1connect.NewPropertyServiceHandler(s, connect.WithReadMaxBytes(64<<10))
	// Transcode through protobuf so REST consistently emits empty collections,
	// zero readings and explicit nulls for missing observations.
	rest, err := vanguard.NewTranscoder([]*vanguard.Service{
		vanguard.NewService(path, handler, vanguard.WithTargetCodecs(vanguard.CodecProto)),
	})
	if err != nil {
		return fmt.Errorf("mount property HTTP bindings: %w", err)
	}
	mux.Handle(path, noStore(handler))
	get := http.NewServeMux()
	for i, op := range s.catalog.Operations {
		method := descriptor.Methods().Get(i)
		get.Handle("GET "+op.Path, bindQuery(method, op, rest))
	}
	get.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		status(w, http.StatusNotFound, connect.CodeNotFound, "Unknown property operation.")
	})
	root := operation(descriptor.Methods().ByName("GetCatalog")).Path
	api := noStore(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			status(w, http.StatusMethodNotAllowed, connect.CodeUnimplemented, "Only GET is supported.")
			return
		}
		if r.URL.Path == root+"/" {
			r.URL.Path, r.URL.RawPath = root, ""
		}
		// These GET bindings have no body. Shared client headers must not
		// switch Vanguard to the native RPC protocol on this path.
		r.Header.Del("Connect-Protocol-Version")
		r.Header.Del("Content-Type")
		get.ServeHTTP(w, r)
	}))
	mux.Handle(root, api)
	mux.Handle(root+"/", api)
	return nil
}

func noStore(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "private, no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		next.ServeHTTP(w, r)
	})
}

// Scalar query fields must occur once. Vanguard otherwise accepts the last
// value, including a query parameter overriding a key from the path.
func bindQuery(method protoreflect.MethodDescriptor, op *pv.Operation, next http.Handler) http.Handler {
	fields := method.Input().Fields()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		values, err := url.ParseQuery(r.URL.RawQuery)
		if err != nil {
			status(w, http.StatusBadRequest, connect.CodeInvalidArgument, "Invalid query string.")
			return
		}
		for k, v := range values {
			f := fields.ByJSONName(k)
			if f == nil || strings.Contains(op.Path, "{"+k+"}") || len(v) != 1 {
				status(w, http.StatusBadRequest, connect.CodeInvalidArgument, "Unknown or repeated query parameter.")
				return
			}
			if f.Kind() != protoreflect.StringKind && strings.TrimSpace(v[0]) == "null" {
				status(w, http.StatusBadRequest, connect.CodeInvalidArgument, "Supply a value or omit the parameter.")
				return
			}
		}
		next.ServeHTTP(&restWriter{ResponseWriter: w, mediaType: op.ResponseMediaType}, r)
	})
}

// Keep the layer media type and the distinction between a bad request and
// missing evidence (HTTP 422) on the public GET surface.
type restWriter struct {
	http.ResponseWriter
	mediaType string
}

func (w *restWriter) Flush() { _ = http.NewResponseController(w.ResponseWriter).Flush() }

func (w *restWriter) WriteHeader(code int) {
	// A decoding failure can happen before Vanguard has selected a codec.
	if code >= 400 {
		w.Header().Set("Content-Type", "application/json")
	}
	if code == http.StatusOK {
		w.Header().Set("Content-Type", w.mediaType)
	}
	if code == http.StatusBadRequest && w.Header().Get("Addr-Evidence") == "missing" {
		code = http.StatusUnprocessableEntity
	}
	w.Header().Del("Addr-Evidence")
	w.ResponseWriter.WriteHeader(code)
}

func status(w http.ResponseWriter, httpCode int, rpcCode connect.Code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(httpCode)
	data, _ := protojson.Marshal(&statuspb.Status{Code: int32(rpcCode), Message: message})
	_, _ = w.Write(data)
}
