package property

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"time"

	"connectrpc.com/connect"
)

// Explorer starts at most two private readers, both from the same bundle.
// A slow district scan or cancelled model must not block national discovery.
type Explorer struct {
	properties *evidenceReader
	suburbs    *evidenceReader
}

func NewExplorer(bundle string) *Explorer {
	reader := func() *evidenceReader {
		return &evidenceReader{bundle: bundle, busy: make(chan struct{}, 1)}
	}
	return &Explorer{properties: reader(), suburbs: reader()}
}

func (e *Explorer) Read(ctx context.Context, operation string, request []byte) ([]byte, error) {
	switch operation {
	case "suburbs", "suburbProfile", "suburbBoundary", "suburbProperties", "compareSuburbs", "comparables", "valuation":
		return e.suburbs.read(ctx, operation, request)
	default:
		return e.properties.read(ctx, operation, request)
	}
}

func (e *Explorer) Close() {
	e.suburbs.close()
	e.properties.close()
}

// Each pipe handles one request at a time and retains its own warm indexes.
// Only the Go service listens on a socket.
type evidenceReader struct {
	bundle string
	busy   chan struct{}
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Scanner
}

func (e *evidenceReader) start() error {
	info, err := os.Stat(e.bundle)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return errors.New("property reader must be a regular file")
	}
	cmd := exec.Command("node", "--", e.bundle)
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return err
	}
	if err = cmd.Start(); err != nil {
		return err
	}
	e.cmd = cmd
	e.stdin = stdin
	e.stdout = bufio.NewScanner(stdout)
	e.stdout.Buffer(nil, 16<<20)
	return nil
}

func (e *evidenceReader) stop() {
	if e.cmd == nil {
		return
	}
	_ = e.stdin.Close()
	_ = e.cmd.Process.Kill()
	_ = e.cmd.Wait()
	e.cmd = nil
	e.stdin = nil
	e.stdout = nil
}

func (e *evidenceReader) close() {
	e.busy <- struct{}{}
	defer func() { <-e.busy }()
	e.stop()
}

type reply struct {
	Data   json.RawMessage `json:"data"`
	Error  string          `json:"error"`
	Status int             `json:"status"`
}

func (e *evidenceReader) exchange(ctx context.Context, operation string, request []byte) (reply, error) {
	if e.cmd == nil {
		if err := e.start(); err != nil {
			return reply{}, err
		}
	}
	// An aborted read must never supply the next caller's answer. Interrupt
	// the pipe and discard this process before releasing the request slot.
	process := e.cmd.Process
	stop := context.AfterFunc(ctx, func() { _ = process.Kill() })
	defer stop()
	packet := struct {
		Operation string          `json:"operation"`
		Request   json.RawMessage `json:"request"`
	}{operation, request}
	if err := json.NewEncoder(e.stdin).Encode(packet); err != nil {
		return reply{}, err
	}
	if !e.stdout.Scan() {
		return reply{}, fmt.Errorf("reading property evidence: %w", errors.Join(e.stdout.Err(), io.ErrUnexpectedEOF))
	}
	var r reply
	if err := json.Unmarshal(e.stdout.Bytes(), &r); err != nil {
		return reply{}, err
	}
	if r.Status == 0 && len(r.Data) == 0 {
		return reply{}, errors.New("empty property evidence")
	}
	return r, nil
}

func (e *evidenceReader) read(ctx context.Context, operation string, request []byte) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case e.busy <- struct{}{}:
	}
	defer func() { <-e.busy }()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r, err := e.exchange(ctx, operation, request)
	if err != nil || ctx.Err() != nil {
		e.stop()
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		slog.Error("property reader stopped", "error", err)
		return nil, connect.NewError(connect.CodeUnavailable, errors.New("local property data unavailable"))
	}
	switch r.Status {
	case 0:
		return r.Data, nil
	case 400:
		return nil, connect.NewError(connect.CodeInvalidArgument, errors.New(r.Error))
	case 404:
		return nil, connect.NewError(connect.CodeNotFound, errors.New(r.Error))
	case 422:
		err := connect.NewError(connect.CodeFailedPrecondition, errors.New(r.Error))
		err.Meta().Set("Addr-Evidence", "missing")
		return nil, err
	default:
		return nil, connect.NewError(connect.CodeUnavailable, errors.New("local property data unavailable"))
	}
}
