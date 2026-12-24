package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"connectrpc.com/connect"
	connectcors "connectrpc.com/cors"
	crmv1connect "github.com/benebsworth/addr/gen/go/crm/v1/crmv1connect"
	"github.com/benebsworth/addr/gen/go/geo/v1/geov1connect"
	"github.com/benebsworth/addr/internal/crm"
	"github.com/benebsworth/addr/internal/geo"
	"github.com/benebsworth/addr/internal/property"
	"github.com/benebsworth/addr/internal/service"
	"github.com/benebsworth/addr/internal/tile"
	"github.com/rs/cors"
	"golang.org/x/net/http2"
	"golang.org/x/net/http2/h2c"
)

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	if err := run(ctx, os.Args[1:], os.Getenv, os.Stdout, os.Stderr); err != nil {
		if !errors.Is(err, context.Canceled) {
			slog.Error("server exited with error", "error", err)
			os.Exit(1)
		}
	}
}

// run is the composition root, structured for testability.
func run(ctx context.Context, args []string, getenv func(string) string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("geoserver", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		propertiesOnly       = fs.Bool("properties-only", false, "Serve property discovery and reads without opening the geo, tile or CRM stores")
		propertyWorker       = fs.String("property-worker", "bin/property-evidence.cjs", "Path to the local Explorer data reader")
		bindHost             = fs.String("bind", "", "Host or IP address to listen on")
		port                 = fs.String("port", "8080", "Port to listen on")
		dbPath               = fs.String("db", "data/australia_geo.db", "Path to SQLite database")
		mbtilesPath          = fs.String("tiles", "data/australia_tiles.mbtiles", "Path to MBTiles database")
		tileCacheMB          = fs.Int64("tile-cache-mb", 256, "Tile in-memory LRU cache size in MB")
		tileGeneratorURL     = fs.String("tile-generator-url", "", "Base URL of the realtime AI tile generation service (e.g. http://localhost:8090)")
		tileGeneratorTimeout = fs.Duration("tile-generator-timeout", 120*time.Second, "Timeout for realtime tile generation requests")
		crmNoAuth            = fs.Bool("crm-noauth", false, "Disable CRM API-key auth: unauthenticated requests run as local admin (loopback dev only, never in prod)")
	)

	if err := fs.Parse(args); err != nil {
		return err
	}

	public := getenv("ADDR_PUBLIC") == "1"
	if public {
		if err := checkPublic(fs, getenv); err != nil {
			return err
		}
		*propertiesOnly = true
	}
	if *propertiesOnly && *bindHost == "" {
		*bindHost = "127.0.0.1"
	}
	if getenv("ADDR_LOCAL_FLOOD_STUDY") == "1" && !net.ParseIP(*bindHost).IsLoopback() {
		return fmt.Errorf("the private flood study requires a loopback bind address")
	}
	if getenv("ADDR_LOCAL_UTILITIES") == "1" && !net.ParseIP(*bindHost).IsLoopback() {
		return fmt.Errorf("local utility records require a loopback bind address")
	}
	if envPort := getenv("PORT"); envPort != "" {
		*port = envPort
	}
	if envDB := getenv("DB_PATH"); envDB != "" {
		*dbPath = envDB
	}
	if envTiles := getenv("TILES_PATH"); envTiles != "" {
		*mbtilesPath = envTiles
	}
	if envCacheMB := getenv("TILE_CACHE_MB"); envCacheMB != "" {
		if mb, err := strconv.ParseInt(envCacheMB, 10, 64); err == nil && mb > 0 {
			*tileCacheMB = mb
		}
	}
	if envGenerator := getenv("TILE_GENERATOR_URL"); envGenerator != "" {
		*tileGeneratorURL = envGenerator
	}
	if envGeneratorTimeout := getenv("TILE_GENERATOR_TIMEOUT"); envGeneratorTimeout != "" {
		if timeout, err := time.ParseDuration(envGeneratorTimeout); err == nil && timeout > 0 {
			*tileGeneratorTimeout = timeout
		}
	}
	if envNoAuth := getenv("CRM_NOAUTH"); envNoAuth != "" {
		switch envNoAuth {
		case "1", "true", "TRUE", "yes", "YES":
			*crmNoAuth = true
		case "0", "false", "FALSE", "no", "NO":
			*crmNoAuth = false
		}
	}

	logger := slog.New(slog.NewJSONHandler(stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	slog.SetDefault(logger)

	root := http.NewServeMux()
	explorer := property.NewExplorer(*propertyWorker)
	defer explorer.Close()
	mount := property.Mount
	if public {
		mount = property.MountPublic
	}
	if err := mount(root, explorer); err != nil {
		return fmt.Errorf("initializing property service: %w", err)
	}

	mux := http.NewServeMux()
	if !*propertiesOnly {
		slog.Info("initializing offline geo store", "db", *dbPath)
		store, err := geo.NewStore(*dbPath)
		if err != nil {
			return fmt.Errorf("initializing store: %w", err)
		}
		defer store.Close()

		geoServer := service.NewGeoServer(store)

		// Mount Connect-Go service handler
		path, handler := geov1connect.NewGeoServiceHandler(geoServer)
		mux.Handle(path, handler)

		// Mount per-address CRM (RBAC enforced per RPC via the auth interceptor)
		if crmStore, crmErr := crm.NewStore(*dbPath); crmErr != nil {
			slog.Warn("CRM store unavailable; CRM RPCs disabled", "error", crmErr)
		} else {
			defer crmStore.Close()
			crmServer := crm.NewServer(crmStore)
			crmPath, crmHandler := crmv1connect.NewCrmServiceHandler(
				crmServer,
				connect.WithInterceptors(crm.NewAuthInterceptor(crmStore, *crmNoAuth)),
			)
			mux.Handle(crmPath, crmHandler)
			slog.Info("CRM engine enabled", "path", crmPath)
			if *crmNoAuth {
				slog.Warn("CRM API-key auth disabled: unauthenticated requests run as local admin (dev only)")
			}
		}

		// Mount in-memory LRU vector tile store
		tileStore, err := tile.NewStore(*mbtilesPath, *tileCacheMB*1024*1024)
		if err != nil {
			slog.Warn("tile store initialization warning", "error", err)
		} else {
			defer tileStore.Close()
			if *tileGeneratorURL != "" {
				tileStore.SetGenerator(tile.NewGenerator(*tileGeneratorURL, *tileGeneratorTimeout))
				slog.Info("realtime AI tile generation enabled",
					"generator", *tileGeneratorURL,
					"timeout", tileGeneratorTimeout.String(),
				)
			}
			mux.Handle("/tiles/", tileStore.Handler())
		}
	}

	// Kubernetes Liveness & Readiness endpoints
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	mux.HandleFunc("/readyz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ready"))
	})

	// Geo and CRM have existing cross-origin web clients. Explorer proxies its
	// property reads through the app origin, so keep that API outside this rule.
	corsHandler := cors.New(cors.Options{
		AllowedOrigins: []string{"*"},
		AllowedMethods: connectcors.AllowedMethods(),
		AllowedHeaders: append(connectcors.AllowedHeaders(), "Authorization"),
		ExposedHeaders: connectcors.ExposedHeaders(),
		MaxAge:         7200,
	})

	if public {
		// The website is the only caller, on the same computer. No other origin needs an answer.
		root.Handle("/", mux)
	} else {
		root.Handle("/", corsHandler.Handler(mux))
	}
	// Wrap in h2c (HTTP/2 cleartext) for gRPC, Connect, and HTTP/1.1
	h2Handler := h2c.NewHandler(root, &http2.Server{})

	server := &http.Server{
		Addr:              net.JoinHostPort(*bindHost, *port),
		Handler:           h2Handler,
		ReadHeaderTimeout: 5 * time.Second,
		BaseContext: func(net.Listener) context.Context {
			return ctx
		},
	}

	serverErr := make(chan error, 1)
	go func() {
		slog.Info("starting Connect-Go server", "address", server.Addr, "properties_only", *propertiesOnly, "public", public)
		if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			serverErr <- err
		}
	}()

	select {
	case <-ctx.Done():
		slog.Info("shutdown signal received, draining active requests...")
		shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer shutdownCancel()
		return server.Shutdown(shutdownCtx)
	case err := <-serverErr:
		return fmt.Errorf("http server failed: %w", err)
	}
}
