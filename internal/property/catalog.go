package property

import (
	"fmt"
	"net/url"
	"strings"

	pv "github.com/benebsworth/addr/gen/go/property/v1"
	"github.com/benebsworth/addr/gen/go/property/v1/propertyv1connect"
	openapi "github.com/google/gnostic/openapiv3"
	"google.golang.org/genproto/googleapis/api/annotations"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
	"google.golang.org/protobuf/types/dynamicpb"
	"google.golang.org/protobuf/types/known/structpb"
)

var descriptor = pv.File_property_v1_property_proto.Services().ByName("PropertyService")

func operation(method protoreflect.MethodDescriptor) *pv.Operation {
	http := proto.GetExtension(method.Options(), annotations.E_Http).(*annotations.HttpRule)
	docs := proto.GetExtension(method.Options(), openapi.E_Operation).(*openapi.Operation)
	return &pv.Operation{
		OperationId: docs.GetOperationId(),
		Path:        http.GetGet(),
		Procedure:   "/" + propertyv1connect.PropertyServiceName + "/" + string(method.Name()),
		Summary:     docs.GetSummary(),
	}
}

func metadata(field protoreflect.FieldDescriptor) *openapi.Schema {
	return proto.GetExtension(field.Options(), openapi.E_Property).(*openapi.Schema)
}

// Supply the documented defaults only when the field was omitted. In particular,
// false, zero degrees and a zero water rise are all meaningful inputs.
func applyDefaults(message protoreflect.Message) {
	fields := message.Descriptor().Fields()
	for i := 0; i < fields.Len(); i++ {
		f := fields.Get(i)
		if message.Has(f) {
			continue
		}
		// The manual 30 mm example must not mask a gauge selection. Leave
		// explicit inputs intact so the protobuf rule rejects conflicting ones.
		if design, ok := message.Interface().(*pv.GetSiteDesignRequest); ok && design.RainRecord != nil && f.Name() == "rain_mm" {
			continue
		}
		d := metadata(f).GetDefault()
		if d == nil {
			continue
		}
		switch f.Kind() {
		case protoreflect.DoubleKind:
			message.Set(f, protoreflect.ValueOfFloat64(d.GetNumber()))
		case protoreflect.Uint32Kind:
			message.Set(f, protoreflect.ValueOfUint32(uint32(d.GetNumber())))
		case protoreflect.StringKind:
			message.Set(f, protoreflect.ValueOfString(d.GetString_()))
		case protoreflect.BoolKind:
			message.Set(f, protoreflect.ValueOfBool(d.GetBoolean()))
		}
	}
}

// Catalog returns the same discovery response for the browser snapshot as for
// live RPCs. No reader or study data is required.
func Catalog() (*pv.GetCatalogResponse, error) {
	s, err := newService(nil)
	if err != nil {
		return nil, err
	}
	return s.catalog, nil
}

func catalog(document *structpb.Struct) (*pv.GetCatalogResponse, error) {
	doc := proto.GetExtension(descriptor.ParentFile().Options(), openapi.E_Document).(*openapi.Document)
	version, _, _ := strings.Cut(doc.GetInfo().GetVersion(), ".")
	result := &pv.GetCatalogResponse{
		Version:     version,
		Layers:      make(map[string]string),
		Mcp:         proto.GetExtension(descriptor.Options(), pv.E_Mcp).(*pv.Mcp),
		Conventions: proto.GetExtension(descriptor.Options(), pv.E_Conventions).(*pv.Conventions),
	}
	layers := (&pv.LayerLinks{}).ProtoReflect().Descriptor().Fields()
	for i := 0; i < layers.Len(); i++ {
		f := layers.Get(i)
		result.Layers[f.JSONName()] = metadata(f).GetTitle()
	}
	metrics := (&pv.PropertyMetrics{}).ProtoReflect().Descriptor().Fields()
	for i := 0; i < metrics.Len(); i++ {
		f := metrics.Get(i)
		info := metadata(f)
		result.Metrics = append(result.Metrics, &pv.Metric{
			Metric: f.JSONName(), Label: info.GetTitle(), Meaning: info.GetDescription(),
			Unit:         proto.GetExtension(f.Options(), pv.E_Unit).(string),
			SiteGrouping: !proto.GetExtension(f.Options(), pv.E_AddressSpecific).(bool),
		})
	}
	methods := descriptor.Methods()
	for i := 0; i < methods.Len(); i++ {
		op := operation(methods.Get(i))
		get := object(document, "paths", op.Path, "get")
		content := object(get, "responses", "200", "content").GetFields()
		if len(content) != 1 || get.GetFields()["operationId"].GetStringValue() != op.OperationId {
			return nil, fmt.Errorf("outdated OpenAPI for %s, run task generate:properties", op.Procedure)
		}
		for mediaType := range content {
			op.ResponseMediaType = mediaType
		}
		for _, param := range get.GetFields()["parameters"].GetListValue().GetValues() {
			op.Parameters = append(op.Parameters, param.GetStructValue())
		}
		result.Operations = append(result.Operations, op)
	}
	path := func(name protoreflect.Name) string { return operation(methods.ByName(name)).Path }
	result.Openapi = path("GetOpenApi")
	example := func(method, field protoreflect.Name) string {
		f := methods.ByName(method).Input().Fields().ByName(field)
		return path(method) + "?" + f.JSONName() + "=" + url.QueryEscape(metadata(f).GetExample().GetYaml())
	}
	result.Search = example("SearchProperties", "q")
	result.Compare = example("CompareProperties", "metric")
	for i := 0; i < methods.Len(); i++ {
		method := methods.Get(i)
		site := proto.GetExtension(method.Options(), pv.E_ExampleSite).(*pv.ExampleSite)
		if site == nil {
			continue
		}
		op := result.Operations[i]
		result.Examples = append(result.Examples, &pv.Example{
			Id: site.Id, Uuid: site.Uuid, Label: site.Label, Title: site.Title, Detail: site.Detail, Place: site.Place,
			Scenario: op.OperationId, Settings: exampleSettings(method, op.OperationId),
			Property: strings.Replace(path("GetProperty"), "{key}", site.Uuid, 1),
			Api:      strings.Replace(op.Path, "{key}", site.Uuid, 1),
			Explore:  fmt.Sprintf("/explore?address=%d&view=scenarios&scenario=%s&addressUuid=%s", site.Id, op.OperationId, site.Uuid),
		})
	}
	return result, nil
}

func object(doc *structpb.Struct, keys ...string) *structpb.Struct {
	for _, key := range keys {
		doc = doc.GetFields()[key].GetStructValue()
	}
	return doc
}

func exampleSettings(method protoreflect.MethodDescriptor, scenario string) *pv.ScenarioSettings {
	settings := &pv.ScenarioSettings{Scenario: scenario}

	input := dynamicpb.NewMessage(method.Input())
	applyDefaults(input)
	dst := settings.ProtoReflect()
	input.Range(func(f protoreflect.FieldDescriptor, value protoreflect.Value) bool {
		if target := dst.Descriptor().Fields().ByName(f.Name()); target != nil {
			dst.Set(target, value)
		}
		return true
	})
	return settings
}
