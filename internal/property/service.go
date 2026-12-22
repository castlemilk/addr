// Package property serves the read-only property API over Connect and HTTP.
package property

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"buf.build/go/protovalidate"
	"connectrpc.com/connect"
	pv "github.com/benebsworth/addr/gen/go/property/v1"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
	"google.golang.org/protobuf/types/known/structpb"
)

//go:embed openapi.json
var specification []byte

// Reader evaluates a validated query against Explorer's local evidence.
type Reader interface {
	Read(ctx context.Context, operation string, request []byte) ([]byte, error)
}

type service struct {
	reader   Reader
	catalog  *pv.GetCatalogResponse
	contract *pv.GetOpenApiResponse
}

func newService(reader Reader) (*service, error) {
	document := new(structpb.Struct)
	if err := protojson.Unmarshal(specification, document); err != nil {
		return nil, fmt.Errorf("decoding generated property OpenAPI document: %w", err)
	}
	c, err := catalog(document)
	if err != nil {
		return nil, err
	}
	return &service{reader: reader, catalog: c, contract: &pv.GetOpenApiResponse{Document: document}}, nil
}

func (s *service) GetCatalog(context.Context, *connect.Request[pv.GetCatalogRequest]) (*connect.Response[pv.GetCatalogResponse], error) {
	return connect.NewResponse(s.catalog), nil
}

func (s *service) GetOpenApi(context.Context, *connect.Request[pv.GetOpenApiRequest]) (*connect.Response[pv.GetOpenApiResponse], error) {
	return connect.NewResponse(s.contract), nil
}

// Both transports arrive here through the generated handler. Defaulting uses
// presence, so explicit zeroes and false survive the round trip.
func read[T any, P interface {
	*T
	proto.Message
}](ctx context.Context, s *service, req connect.AnyRequest, output P) (_ *connect.Response[T], err error) {
	method := req.Spec().Schema.(protoreflect.MethodDescriptor)
	// One timing for REST and Connect. Keep addresses, filters, notes and
	// request bodies out of operational telemetry.
	started := time.Now()
	defer func() {
		code := "ok"
		switch {
		case errors.Is(err, context.Canceled):
			code = connect.CodeCanceled.String()
		case errors.Is(err, context.DeadlineExceeded):
			code = connect.CodeDeadlineExceeded.String()
		case err != nil:
			code = connect.CodeOf(err).String()
		}
		slog.Info("property read", "method", method.Name(), "code", code, "duration_ms", float64(time.Since(started).Microseconds())/1000)
	}()
	input := req.Any().(proto.Message)
	fields := input.ProtoReflect()
	fields.Range(func(f protoreflect.FieldDescriptor, v protoreflect.Value) bool {
		if f.Kind() == protoreflect.StringKind {
			fields.Set(f, protoreflect.ValueOfString(strings.TrimSpace(v.String())))
		}
		return true
	})
	applyDefaults(fields)
	if err := protovalidate.Validate(input); err != nil {
		return nil, connect.NewError(connect.CodeInvalidArgument, err)
	}
	b, err := protojson.Marshal(input)
	if err != nil {
		return nil, connect.NewError(connect.CodeInvalidArgument, errors.New("invalid property request"))
	}
	data, err := s.reader.Read(ctx, operation(method).OperationId, b)
	if err != nil {
		return nil, err
	}
	// Reject unexpected fields if the reader and server are out of sync.
	if err := protojson.Unmarshal(data, output); err != nil {
		slog.Error("invalid property evidence", "method", method.Name())
		return nil, connect.NewError(connect.CodeInternal, errors.New("property data does not match the installed schema"))
	}
	return connect.NewResponse(output), nil
}

func (s *service) SearchSuburbs(ctx context.Context, req *connect.Request[pv.SearchSuburbsRequest]) (*connect.Response[pv.SearchSuburbsResponse], error) {
	return read(ctx, s, req, &pv.SearchSuburbsResponse{})
}

func (s *service) GetSuburbProfile(ctx context.Context, req *connect.Request[pv.GetSuburbProfileRequest]) (*connect.Response[pv.GetSuburbProfileResponse], error) {
	return read(ctx, s, req, &pv.GetSuburbProfileResponse{})
}

func (s *service) GetSuburbBoundary(ctx context.Context, req *connect.Request[pv.GetSuburbBoundaryRequest]) (*connect.Response[pv.GetSuburbBoundaryResponse], error) {
	return read(ctx, s, req, &pv.GetSuburbBoundaryResponse{})
}

func (s *service) ListSuburbProperties(ctx context.Context, req *connect.Request[pv.ListSuburbPropertiesRequest]) (*connect.Response[pv.ListSuburbPropertiesResponse], error) {
	return read(ctx, s, req, &pv.ListSuburbPropertiesResponse{})
}

func (s *service) CompareSuburbs(ctx context.Context, req *connect.Request[pv.CompareSuburbsRequest]) (*connect.Response[pv.CompareSuburbsResponse], error) {
	return read(ctx, s, req, &pv.CompareSuburbsResponse{})
}

func (s *service) GetPropertyComparables(ctx context.Context, req *connect.Request[pv.GetPropertyComparablesRequest]) (*connect.Response[pv.GetPropertyComparablesResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyComparablesResponse{})
}

func (s *service) GetPropertyValuation(ctx context.Context, req *connect.Request[pv.GetPropertyValuationRequest]) (*connect.Response[pv.GetPropertyValuationResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyValuationResponse{})
}

func (s *service) SearchProperties(ctx context.Context, req *connect.Request[pv.SearchPropertiesRequest]) (*connect.Response[pv.SearchPropertiesResponse], error) {
	return read(ctx, s, req, &pv.SearchPropertiesResponse{})
}

func (s *service) CompareProperties(ctx context.Context, req *connect.Request[pv.ComparePropertiesRequest]) (*connect.Response[pv.ComparePropertiesResponse], error) {
	return read(ctx, s, req, &pv.ComparePropertiesResponse{})
}

func (s *service) QuerySites(ctx context.Context, req *connect.Request[pv.QuerySitesRequest]) (*connect.Response[pv.QuerySitesResponse], error) {
	return read(ctx, s, req, &pv.QuerySitesResponse{})
}

func (s *service) GetSiteAssessment(ctx context.Context, req *connect.Request[pv.GetSiteAssessmentRequest]) (*connect.Response[pv.GetSiteAssessmentResponse], error) {
	return read(ctx, s, req, &pv.GetSiteAssessmentResponse{})
}

func (s *service) GetRainfall(ctx context.Context, req *connect.Request[pv.GetRainfallRequest]) (*connect.Response[pv.GetRainfallResponse], error) {
	return read(ctx, s, req, &pv.GetRainfallResponse{})
}

func (s *service) GetStationWind(ctx context.Context, req *connect.Request[pv.GetStationWindRequest]) (*connect.Response[pv.GetStationWindResponse], error) {
	return read(ctx, s, req, &pv.GetStationWindResponse{})
}

func (s *service) GetSiteDesign(ctx context.Context, req *connect.Request[pv.GetSiteDesignRequest]) (*connect.Response[pv.GetSiteDesignResponse], error) {
	return read(ctx, s, req, &pv.GetSiteDesignResponse{})
}

func (s *service) GetProperty(ctx context.Context, req *connect.Request[pv.GetPropertyRequest]) (*connect.Response[pv.GetPropertyResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyResponse{})
}

func (s *service) GetPropertyLayer(ctx context.Context, req *connect.Request[pv.GetPropertyLayerRequest]) (*connect.Response[pv.GetPropertyLayerResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyLayerResponse{})
}

func (s *service) GetPropertyModel(ctx context.Context, req *connect.Request[pv.GetPropertyModelRequest]) (*connect.Response[pv.GetPropertyModelResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyModelResponse{})
}

func (s *service) QueryPropertyQuality(ctx context.Context, req *connect.Request[pv.QueryPropertyQualityRequest]) (*connect.Response[pv.QueryPropertyQualityResponse], error) {
	return read(ctx, s, req, &pv.QueryPropertyQualityResponse{})
}

func (s *service) ListMeasurementAreas(ctx context.Context, req *connect.Request[pv.ListMeasurementAreasRequest]) (*connect.Response[pv.ListMeasurementAreasResponse], error) {
	return read(ctx, s, req, &pv.ListMeasurementAreasResponse{})
}

func (s *service) QueryMeasurementSites(ctx context.Context, req *connect.Request[pv.QueryMeasurementSitesRequest]) (*connect.Response[pv.QueryMeasurementSitesResponse], error) {
	return read(ctx, s, req, &pv.QueryMeasurementSitesResponse{})
}

func (s *service) GetPropertyRecord(ctx context.Context, req *connect.Request[pv.GetPropertyRecordRequest]) (*connect.Response[pv.GetPropertyRecordResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyRecordResponse{})
}

func (s *service) GetGroundSection(ctx context.Context, req *connect.Request[pv.GetGroundSectionRequest]) (*connect.Response[pv.GetGroundSectionResponse], error) {
	return read(ctx, s, req, &pv.GetGroundSectionResponse{})
}

func (s *service) GetPropertyTerrain(ctx context.Context, req *connect.Request[pv.GetPropertyTerrainRequest]) (*connect.Response[pv.GetPropertyTerrainResponse], error) {
	return read(ctx, s, req, &pv.GetPropertyTerrainResponse{})
}

func (s *service) ExploreFlood(ctx context.Context, req *connect.Request[pv.ExploreFloodRequest]) (*connect.Response[pv.ExploreFloodResponse], error) {
	return read(ctx, s, req, &pv.ExploreFloodResponse{})
}

func (s *service) ExploreHeat(ctx context.Context, req *connect.Request[pv.ExploreHeatRequest]) (*connect.Response[pv.ExploreHeatResponse], error) {
	return read(ctx, s, req, &pv.ExploreHeatResponse{})
}

func (s *service) ExploreWind(ctx context.Context, req *connect.Request[pv.ExploreWindRequest]) (*connect.Response[pv.ExploreWindResponse], error) {
	return read(ctx, s, req, &pv.ExploreWindResponse{})
}
