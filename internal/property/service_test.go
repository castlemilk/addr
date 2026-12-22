package property

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"

	"buf.build/go/protovalidate"
	"connectrpc.com/connect"
	pv "github.com/benebsworth/addr/gen/go/property/v1"
	"github.com/benebsworth/addr/gen/go/property/v1/propertyv1connect"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
)

type readFunc func(context.Context, string, []byte) ([]byte, error)

func (f readFunc) Read(ctx context.Context, op string, data []byte) ([]byte, error) {
	return f(ctx, op, data)
}

func serve(t *testing.T, f readFunc) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	if err := Mount(mux, f); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	return server
}

func get(t *testing.T, server *httptest.Server, path string, want int) []byte {
	t.Helper()
	res, err := server.Client().Get(server.URL + path)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	data, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	if res.StatusCode != want {
		t.Fatalf("%s: got HTTP %d, want %d: %.220s", path, res.StatusCode, want, data)
	}
	mime := "application/json"
	if want == 200 && strings.Contains(path, "/layers/") {
		mime = "application/geo+json"
	}
	if !strings.HasPrefix(res.Header.Get("Content-Type"), mime) || !strings.Contains(res.Header.Get("Cache-Control"), "no-store") || !json.Valid(data) {
		t.Fatalf("%s headers %v, response %.180s", path, res.Header, data)
	}
	return data
}

func equalJSON(t *testing.T, a, b []byte) {
	t.Helper()
	var m, n any
	if json.Unmarshal(a, &m) != nil || json.Unmarshal(b, &n) != nil {
		t.Fatalf("invalid JSON\n%.330s\n%.330s", a, b)
	}
	if diff := cmp.Diff(m, n); diff != "" {
		t.Fatalf("JSON differs (-received +expected)\n%.2700s", diff)
	}
}

func TestDiscovery(t *testing.T) {
	server := serve(t, func(context.Context, string, []byte) ([]byte, error) {
		t.Error("discovery attempted to read property data")
		return nil, errors.New("unexpected read")
	})
	catalog := get(t, server, "/api/v1", 200)
	snapshot, err := os.ReadFile("../../src/gen/property/v1/catalog.json")
	if err != nil {
		t.Fatal(err)
	}
	equalJSON(t, catalog, snapshot)
	equalJSON(t, get(t, server, "/api/v1/", 200), catalog)
	equalJSON(t, get(t, server, "/api/v1/openapi.json", 200), specification)

	client := propertyv1connect.NewPropertyServiceClient(server.Client(), server.URL)
	expected, err := Catalog()
	if err != nil {
		t.Fatal(err)
	}
	c, err := client.GetCatalog(t.Context(), connect.NewRequest(&pv.GetCatalogRequest{}))
	if err != nil || !proto.Equal(c.Msg, expected) {
		t.Fatalf("Connect catalogue differs: %v", err)
	}
	doc, err := client.GetOpenApi(t.Context(), connect.NewRequest(&pv.GetOpenApiRequest{}))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := protojson.Marshal(doc.Msg.Document)
	if err != nil {
		t.Fatal(err)
	}
	equalJSON(t, raw, specification)
	verifyContract(t, raw, c.Msg)
}

func TestGETWithSharedClientHeaders(t *testing.T) {
	server := serve(t, nil)
	request, err := http.NewRequestWithContext(t.Context(), http.MethodGet, server.URL+"/api/v1/openapi.json", nil)
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Connect-Protocol-Version", "1")
	request.Header.Set("Content-Type", "application/json")
	response, err := server.Client().Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err != nil || response.StatusCode != http.StatusOK {
		t.Fatalf("GET with shared headers: HTTP %d, %v", response.StatusCode, err)
	}
	equalJSON(t, data, specification)
}

func verifyContract(t *testing.T, raw []byte, c *pv.GetCatalogResponse) {
	t.Helper()
	type param struct {
		Name   string
		Schema struct {
			Enum    []any
			Minimum *float64
		}
	}
	var doc struct {
		Openapi string
		Paths   map[string]map[string]struct {
			OperationID string
			Summary     string
			Parameters  []param
		}
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if doc.Openapi != "3.1.0" || len(doc.Paths) != len(c.Operations) || len(c.Operations) != descriptor.Methods().Len() {
		t.Fatalf("generated routes differ from service")
	}
	for _, operation := range c.Operations {
		methods := doc.Paths[operation.Path]
		get := methods["get"]
		if len(methods) != 1 || get.OperationID != operation.OperationId || get.Summary != operation.Summary || get.Summary == "" {
			t.Errorf("outdated OpenAPI for %s", operation.Path)
		}
		for _, p := range get.Parameters {
			switch p.Name {
			case "offset":
				if p.Schema.Minimum == nil || *p.Schema.Minimum != 0 {
					t.Errorf("%s offset must start at zero", operation.Procedure)
				}
			case "marginM":
				if !slices.Equal(p.Schema.Enum, []any{float64(40), float64(80)}) {
					t.Errorf("invalid runoff windows %v", p.Schema.Enum)
				}
			case "layer":
				if len(c.Layers) != len(p.Schema.Enum) {
					t.Error("layer count differs")
				}
				for _, value := range p.Schema.Enum {
					if k, ok := value.(string); !ok || c.Layers[k] == "" {
						t.Errorf("missing label for %v", value)
					}
				}
			case "metric":
				if operation.OperationId == "measurementSites" {
					allowed := []any{"width", "frontage", "strip", "buildings", "crowns", "canopy"}
					if !slices.Equal(p.Schema.Enum, allowed) {
						t.Errorf("unexpected field measurements %v", p.Schema.Enum)
					}
					for _, m := range c.Metrics {
						err := protovalidate.Validate(&pv.QueryMeasurementSitesRequest{Metric: proto.String(m.Metric)})
						if (err == nil) != slices.Contains(allowed, any(m.Metric)) || (err == nil && !m.SiteGrouping) {
							t.Errorf("field measurement validation differs for %s", m.Metric)
						}
					}
					continue
				}
				if len(c.Metrics) != len(p.Schema.Enum) {
					t.Error("metric count differs")
				}
				for _, m := range c.Metrics {
					if m.Label == "" || m.Meaning == "" || !slices.Contains(p.Schema.Enum, any(m.Metric)) {
						t.Errorf("invalid catalogue entry %q", m.Metric)
					}
					err := protovalidate.Validate(&pv.ComparePropertiesRequest{Metric: m.Metric, Group: proto.String("site")})
					if (err == nil) != m.SiteGrouping {
						t.Errorf("site grouping disagrees with validation for %s", m.Metric)
					}
				}
			}
		}
	}
}

func TestTransports(t *testing.T) {
	type packet struct {
		op      string
		request []byte
	}
	reads := make(chan packet, 16)
	server := serve(t, func(_ context.Context, op string, data []byte) ([]byte, error) {
		reads <- packet{op, data}
		switch op {
		case "search":
			return []byte(`{"results":[{"id":29790,"uuid":"32db808e-1bd3-454c-a020-8512ee05b6e5","name":"27 CAMBRIDGE ROAD"}]}`), nil
		case "terrain":
			err := connect.NewError(connect.CodeFailedPrecondition, errors.New("insufficient data"))
			err.Meta().Set("Addr-Evidence", "missing")
			return nil, err
		case "model":
			return nil, connect.NewError(connect.CodeNotFound, errors.New("no address"))
		}
		return []byte("{}"), nil
	})
	for _, tt := range []struct {
		path, operation, request string
		status                   int
	}{
		{"/search?q=27%20Cambridge%20Road", "search", `{"q":"27 Cambridge Road","limit":8}`, 200},
		{"/measurement-areas", "measurementAreas", `{}`, 200},
		{"/measurement-sites", "measurementSites", `{"suburb":"MOOROOLBARK","metric":"width","limit":12,"offset":0}`, 200},
		{"/measurement-sites?metric=canopy&offset=3&limit=1", "measurementSites", `{"suburb":"MOOROOLBARK","metric":"canopy","limit":1,"offset":3}`, 200},
		{"/compare?metric=grade", "compare", `{"metric":"grade","order":"desc","suburb":"MOOROOLBARK","group":"address","limit":25,"offset":0}`, 200},
		{"/properties/1/layers/trees", "layer", `{"key":"1","layer":"trees","limit":25,"offset":0}`, 200},
		{"/properties/1/scenarios/wind?bearing=0&trees=false&series=true", "wind", `{"key":"1","bearing":0,"trees":false,"series":true}`, 200},
		{"/properties/1/scenarios/flood?rise=0", "flood", `{"key":"1","rise":0,"series":false}`, 200},
		{"/properties/1/scenarios/heat", "heat", `{"key":"1","season":"summer","hour":15,"trees":true,"series":false}`, 200},
		{"/properties/1/record", "propertyRecord", `{"key":"1","reviewedOnly":false,"includeGeometry":false,"limit":50,"offset":0}`, 200},
		{"/properties/1/record?dimension=roofs&includeGeometry=true&limit=5&offset=4&reviewedOnly=true", "propertyRecord", `{"key":"1","dimension":"roofs","reviewedOnly":true,"includeGeometry":true,"limit":5,"offset":4}`, 200},
		{"/properties/1/ground-section", "groundSection", `{"key":"1","alongPercent":50,"excessMm":10,"includeMap":false,"marginM":40,"includeUpstream":false}`, 200},
		{"/properties/1/ground-section?frontage=2&alongPercent=0&excessMm=0&includeMap=true&marginM=80&includeUpstream=true", "groundSection", `{"key":"1","frontage":2,"alongPercent":0,"excessMm":0,"includeMap":true,"marginM":80,"includeUpstream":true}`, 200},
		{"/properties/1/terrain", "terrain", `{"key":"1","scope":"buffered"}`, 422},
		{"/properties/1/terrain?scope=lot", "terrain", `{"key":"1","scope":"lot"}`, 422},
		{"/sites?planningCode=SBO&minControlPercent=0&planningVersion=1234567890abcdef12345678", "sites", `{"limit":25,"planningCode":"SBO","minControlPercent":0,"planningVersion":"1234567890abcdef12345678"}`, 200},
		{"/properties/1/design?setbackM=2.5&streetSetbackM=6&avoidCodes=SBO%2CBPA&planningVersion=1234567890abcdef12345678", "design", `{"key":"1","setbackM":2.5,"streetSetbackM":6,"avoidCodes":"SBO,BPA","planningVersion":"1234567890abcdef12345678","rainMm":30,"lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"includeCells":false}`, 200},
		{"/properties/28374/station-wind?rainDate=2022-10-26", "stationWind", `{"key":"28374","season":"all","rainDate":"2022-10-26"}`, 200},
		{"/properties/28756/station-wind", "stationWind", `{"key":"28756","season":"all"}`, 200},
		{"/properties/28756/station-wind?year=2024&hour=0&season=autumn&minAirC=0", "stationWind", `{"key":"28756","season":"autumn","year":2024,"hour":0,"minAirC":0}`, 200},
		{"/properties/28374/rainfall", "rainfall", `{"key":"28374","date":"2022-10-26","includeMonth":false,"includePeaks":false}`, 200},
		{"/properties/28374/rainfall?date=2011-02-05&gauge=229249A&includeMonth=true&includePeaks=true", "rainfall", `{"key":"28374","date":"2011-02-05","gauge":"229249A","includeMonth":true,"includePeaks":true}`, 200},
		{"/properties/999/model?rainRecord=229249A:2022-10-26:8:1234567890abcdef12345678", "model", `{"key":"999","rainRecord":"229249A:2022-10-26:8:1234567890abcdef12345678","includeSun":false}`, 404},
		{"/properties/28374/design?rainRecord=229249A:2022-10-26:8:1234567890abcdef12345678", "design", `{"key":"28374","rainRecord":"229249A:2022-10-26:8:1234567890abcdef12345678","lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"includeCells":false}`, 200},
		{"/properties/28374/design", "design", `{"key":"28374","rainMm":30,"lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"includeCells":false}`, 200},
		{"/properties/28374/design?includeCells=true", "design", `{"key":"28374","rainMm":30,"lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"includeCells":true}`, 200},
		{"/properties/28374/design?waterContext=map", "design", `{"key":"28374","rainMm":30,"lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"includeCells":false,"waterContext":"map"}`, 200},
		{"/properties/28374/design?waterContext=hydro&hydroVersion=abcdeffedcba123456789012", "design", `{"key":"28374","rainMm":30,"lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"includeCells":false,"waterContext":"hydro","hydroVersion":"abcdeffedcba123456789012"}`, 200},
		{"/properties/1/design?surfacePolygon=%5B%5B0,0%5D,%5B1,0%5D,%5B1,1%5D%5D&surfaceType=paving&surfaceRetentionMm=0", "design", `{"key":"1","rainMm":30,"lossMm":10,"storageL":0,"detail":false,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"surfacePolygon":"[[0,0],[1,0],[1,1]]","surfaceType":"paving","surfaceRetentionMm":0,"includeCells":false}`, 200},
		{"/properties/1/design?rainMm=0&lossMm=0&storageL=250&detail=true", "design", `{"key":"1","rainMm":0,"lossMm":0,"storageL":250,"detail":true,"heightM":3,"season":"winter","hour":15,"setbackM":0,"streetSetbackM":0,"includeCells":false}`, 200},
		{"/properties/28345", "property", `{"key":"28345","includeHistory":false}`, 200},
		{"/properties/28345?includeHistory=true", "property", `{"key":"28345","includeHistory":true}`, 200},
		{"/properties/28345/assessment", "assessment", `{"key":"28345"}`, 200},
		{"/sites?streetName=Cambridge%20Road&minGrade=10", "sites", `{"limit":25,"streetName":"Cambridge Road","minGrade":10}`, 200},
		{"/sites?heatScope=all&minHeatC=0&blockTreesBelow=15&canopyBelow=10&heatBlock=20653860000&heatVersion=abcdeffedcba123456789012", "sites", `{"limit":25,"heatScope":"all","minHeatC":0,"blockTreesBelow":15,"canopyBelow":10,"heatBlock":"20653860000","heatVersion":"abcdeffedcba123456789012"}`, 200},
		{"/properties/1/assessment?heatVersion=abcdeffedcba123456789012", "assessment", `{"key":"1","heatVersion":"abcdeffedcba123456789012"}`, 200},
		{"/sites?catchmentCode=5560&catchmentSplit=aboveOne&waterLayer=mw_waterways&maxWaterDistanceM=0", "sites", `{"limit":25,"catchmentCode":"5560","catchmentSplit":"aboveOne","waterLayer":"mw_waterways","maxWaterDistanceM":0}`, 200},
		{"/sites?hydroLayer=waterbodies&maxHydroDistanceM=0&hydroVersion=abcdeffedcba123456789012", "sites", `{"limit":25,"hydroLayer":"waterbodies","maxHydroDistanceM":0,"hydroVersion":"abcdeffedcba123456789012"}`, 200},
		{"/sites?catchmentCode=0409&drainageVersion=abcdeffedcba123456789012", "sites", `{"limit":25,"catchmentCode":"0409","drainageVersion":"abcdeffedcba123456789012"}`, 200},
		{"/sites?utilityLayer=vic_easements_approved&utilityInset=below", "sites", `{"limit":25,"utilityLayer":"vic_easements_approved","utilityInset":"below"}`, 200},
		{"/sites?sewerReview=inside&sewerVersion=1234567890abcdef12345678", "sites", `{"limit":25,"sewerReview":"inside","sewerVersion":"1234567890abcdef12345678"}`, 200},
		{"/sites?photoReview=roof&photoVersion=1234567890abcdef12345678", "sites", `{"limit":25,"photoReview":"roof","photoVersion":"1234567890abcdef12345678"}`, 200},
		{"/sites?minPhotoPercent=0&photoVersion=1234567890abcdef12345678", "sites", `{"minPhotoPercent":0,"limit":25,"photoVersion":"1234567890abcdef12345678"}`, 200},
		{"/sites?ground=lotOnly&minStripWidth=12.5", "sites", `{"ground":"lotOnly","minStripWidth":12.5,"limit":25}`, 200},
		{"/sites?flood=either&minGrade=10&canopyBelow=10&strip=estimated", "sites",
			`{"limit":25,"minGrade":10,"canopyBelow":10,"strip":"estimated","flood":"either"}`, 200},
		{"/properties/999/model", "model", `{"key":"999","includeSun":false}`, 404},
		{"/properties/999/model?includeSun=true", "model", `{"key":"999","includeSun":true}`, 404},
	} {
		t.Run(tt.path, func(t *testing.T) {
			get(t, server, "/api/v1"+tt.path, tt.status)
			got := <-reads
			if got.op != tt.operation {
				t.Fatalf("wrong operation %s", got.op)
			}
			equalJSON(t, got.request, []byte(tt.request))
		})
	}

	client := propertyv1connect.NewPropertyServiceClient(server.Client(), server.URL)
	res, err := client.SearchProperties(t.Context(), connect.NewRequest(&pv.SearchPropertiesRequest{Q: "27 Cambridge Road"}))
	if err != nil || len(res.Msg.Results) != 1 || res.Msg.Results[0].Id != 29790 {
		t.Fatalf("search: %v", err)
	}
	equalJSON(t, (<-reads).request, []byte(`{"q":"27 Cambridge Road","limit":8}`))
	_, err = client.ExploreWind(t.Context(), connect.NewRequest(&pv.ExploreWindRequest{Key: "1", Bearing: proto.Float64(360)}))
	if connect.CodeOf(err) != connect.CodeInvalidArgument {
		t.Fatalf("expected invalid angle, got %v", err)
	}
}

func TestInvalidRequests(t *testing.T) {
	server := serve(t, func(context.Context, string, []byte) ([]byte, error) {
		t.Error("invalid request reached the reader")
		return nil, errors.New("unexpected read")
	})
	for _, path := range []string{
		"/measurement-sites?metric=grade", "/measurement-sites?limit=65", "/measurement-sites?version=invalid",
		"/search", "/search?q=%20", "/search?q=x&q=y", "/search?q=a&lat=-37", "/search?q=a&limit=13", "/search?q=a&limit=null",
		"/properties/1/model?rainMm=0&rainRecord=229249A:2022-10-26:8:1234567890abcdef12345678",
		"/properties/1/model?rainRecord=invalid",
		"/properties/1/design?rainMm=NaN", "/properties/1/design?lossMm=-1", "/properties/1/design?storageL=1000001",
		"/properties/1/design?setbackM=-1", "/properties/1/design?streetSetbackM=100.1", "/properties/1/design?setbackM=NaN",
		"/properties/1/design?avoidCodes=SBO,", "/properties/1/design?avoidCodes=sbo", "/properties/1/design?planningVersion=wrong",
		"/properties/1/design?rainMm=1001", "/properties/1/design?polygon=[]",
		"/properties/1/design?outletPercent=0", "/properties/1/design?polygon=%5B%5B0,0%5D,%5B1,0%5D,%5B1,1%5D%5D&outletPercent=101",
		"/properties/1/design?surfaceType=garden", "/properties/1/design?surfaceRetentionMm=20",
		"/properties/1/design?surfacePolygon=%5B%5B0,0%5D,%5B1,0%5D,%5B1,1%5D%5D&surfaceType=garden",
		"/properties/1/design?surfacePolygon=%5B%5B0,0%5D,%5B1,0%5D,%5B1,1%5D%5D&surfaceType=other&surfaceRetentionMm=10",
		"/properties/1/design?surfacePolygon=%5B%5B0,0%5D,%5B1,0%5D,%5B1,1%5D%5D&surfaceType=garden&surfaceRetentionMm=-1",
		"/properties/1/design?waterContext=forecast",
		"/properties/1/design?waterContext=map&hydroVersion=abcdeffedcba123456789012",
		"/properties/1/design?waterContext=hydro&hydroVersion=bad",
		"/sites?maxHydroDistanceM=0", "/sites?hydroLayer=any", "/sites?hydroLayer=hydrants&maxHydroDistanceM=-1",
		"/sites?hydroLayer=drains&maxHydroDistanceM=150.01", "/sites?hydroVersion=abcdeffedcba123456789012",
		"/sites?hydroLayer=streams&hydroVersion=bad",
		"/properties/1/record?limit=4097", "/properties/1/record?dimension=%2E%2E", "/properties/1/record?version=bad",
		"/properties/1/ground-section?includeUpstream=maybe", "/properties/1/ground-section?marginM=60", "/properties/1/ground-section?frontage=0", "/properties/1/ground-section?alongPercent=100.01",
		"/properties/1/ground-section?alongPercent=NaN", "/properties/1/ground-section?excessMm=-1",
		"/properties/1/ground-section?excessMm=1001", "/properties/1/ground-section?version=unsupported",
		"/properties/1/station-wind?rainDate=2022-10-26&hour=0", "/properties/1/station-wind?rainDate=2022-10-26&minAirC=0",
		"/properties/1/station-wind?rainDate=2022-10-26&year=2022", "/properties/1/station-wind?rainDate=2022-10-26&season=summer",
		"/properties/1/station-wind?rainDate=bad", "/properties/1/station-wind?hour=24", "/properties/1/station-wind?year=2019", "/properties/1/station-wind?season=forecast",
		"/properties/1/station-wind?minAirC=NaN", "/properties/1/station-wind?hour=2.5", "/properties/1/station-wind?version=wrong",
		"/properties/1/rainfall?date=2022-13-20", "/properties/1/rainfall?gauge=0", "/properties/1/rainfall?version=stale",
		"/properties/1/design?rainRecord=229249A:2022-10-26:25:1234567890abcdef12345678",
		"/properties/1/design?rainMm=0&rainRecord=229249A:2022-10-26:24:1234567890abcdef12345678",
		"/properties/1/design?heightM=13", "/properties/1/design?season=other", "/properties/1/design?hour=17", "/properties/1/design?key=2",
		"/compare?metric=constructor", "/compare?metric=grade&overlap=none", "/compare?metric=solar&group=site",
		"/compare?metric=planningOverlap&overlap=bad", "/compare?metric=grade&order=ascending", "/compare?metric=grade&min=3&max=1",
		"/properties/1/layers/toString", "/properties/1/layers/trees?limit=0", "/properties/1/layers/trees?offset=1.25",
		"/properties/1?key=2", "/properties/1/layers/lot?layer=street", "/properties/1/scenarios/heat?trees=0",
		"/properties/1/scenarios/flood?hour=9", "/properties/1/scenarios/flood?rise=NaN", "/properties/1/scenarios/heat?hour=23",
		"/properties/1/scenarios/wind?bearing=360", "/properties/1/model?url=http://localhost",
		"/sites?overview=control", "/sites?minControlPercent=0", "/sites?planningCode=BPA&minControlPercent=101", "/sites?planningCode=VHR&minControlPercent=NaN",
		"/sites?planningCode=grz1", "/sites?planningCode=SBO,BPA", "/sites?planningVersion=stale",
		"/sites?heatScope=air", "/sites?minHeatC=NaN", "/sites?minHeatC=51", "/sites?blockTreesBelow=0",
		"/sites?heatScope=unmapped&minHeatC=0", "/sites?heatBlock=2065", "/sites?heatScope=unmapped&heatBlock=20653860000",
		"/sites?heatVersion=abcdeffedcba123456789012", "/properties/1/assessment?heatVersion=bad",
		"/sites?catchmentCode=409", "/sites?catchmentSplit=some", "/sites?waterLayer=osm_drains",
		"/sites?maxWaterDistanceM=0", "/sites?waterLayer=any&maxWaterDistanceM=-1", "/sites?waterLayer=any&maxWaterDistanceM=150.01",
		"/sites?drainageVersion=abcdeffedcba123456789012", "/sites?waterLayer=any&drainageVersion=bad",
		"/sites?utilityLayer=osm_drains", "/sites?utilityInset=below", "/sites?utilityLayer=ga_power_lines&utilityInset=unknown",
		"/sites?utilityLayer=ga_power_lines&utilityDigest=stale", "/sites?utilityDigest=" + strings.Repeat("1", 64),
		"/sites?sewerReview=depth", "/sites?sewerReview=flagged&sewerVersion=stale", "/sites?sewerVersion=1234567890abcdef12345678",
		"/sites?photoReview=building", "/sites?minPhotoPercent=101", "/sites?minPhotoPercent=-1", "/sites?photoVersion=1234567890abcdef12345678",
		"/sites?minPhotoPercent=0&photoVersion=xyz", "/sites?minPhotoPercent=NaN",
		"/sites?streetName=", "/sites?streetName=%20%20", "/sites?streetName=X&streetName=Y",
		"/sites?minStripWidth=-1", "/sites?ground=maybe", "/sites?flood=bogus", "/sites?minGrade=NaN", "/sites?canopyBelow=101", "/sites?strip=maybe",
		"/sites?bbox=0,1,2,3&polygon=[[0,1],[0,2],[1,1]]", "/sites?limit=251", "/sites?cursor=stale",
		"/properties/1/terrain?scope=unknown", "/properties/1/model?rainMm=-1", "/properties/1/model?includeSun=bogus",
		"/properties/1?includeHistory=maybe",
		"/properties/0", "/properties/vicmap-addr-01", "/properties/a", "/properties/27%20Cambridge%20Road",
	} {
		t.Run(path, func(t *testing.T) { get(t, server, "/api/v1"+path, 400) })
	}
	get(t, server, "/api/v1/properties/1/edit", 404)
}
