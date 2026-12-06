// ThaiSLM sign-api front door (Go). Adopted from the Go benchmark (result_reporting/go_benchmark.pdf) — only the parts that measured better:
//
//   - concurrency: a pool of warm Python inference workers (SIGN_WORKERS, auto-sized from CPU + memory), least-loaded routing,
//     a live WebSocket session is pinned to one worker and counts as its load (3 users: p50 3.27 → 2.40 s, face track kept 2x more often)
//   - request front door: zero-allocation JSON scan + packing of the landmarks into binary tensors (request → tensors 6.9 → 3.8 ms p50,
//     41 → 28 ms for > 2 MB bodies; /translate −25 ms paired median) — bit-identical to modules.mediapipe_pose.from_browser
//   - supervisor + health monitor: workers are started, watched and restarted (a crash no longer takes the service down while another
//     worker is ready); a worker that has grown past SIGN_WORKER_MAX_RSS_MB is recycled when idle, only while another worker is ready
//   - back-pressure: frames of a live socket are written to its worker synchronously (a client sending faster than real time is slowed
//     down by TCP instead of growing the server's memory)
//
// NOT adopted (no gain measured): ONNX Runtime called from Go (same kernels, 0.95–1.15x), a general-purpose Go JSON decoder.
// The recognition itself is the unchanged Python pipeline (worker.py imports app.py). Rollback: SIGN_FRONT=python (plain uvicorn, as before).
package main

import (
	"bufio"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/gorilla/websocket"
	"github.com/valyala/fastjson"
)

var (
	maxFrames   = envInt("MAX_FRAMES", 25*60)
	saveOn      = os.Getenv("THAISLM_SAVE_REQUESTS") != ""
	maxRSSMB    = envInt("SIGN_WORKER_MAX_RSS_MB", 0) // 0 = auto (see main)
	arenas      = envInt("SIGN_WORKER_ARENAS", 2)     // MALLOC_ARENA_MAX of the workers (0 = glibc default)
	workers     []*worker
	translating atomic.Int64 // whole-utterance requests in flight (all workers): live streams defer their steps meanwhile, as before
	liveCount   atomic.Int64
	served      atomic.Int64
	fjPool      fastjson.ParserPool
)

func env(k, d string) string {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		return v
	}
	return d
}

func envInt(k string, d int) int {
	if v, err := strconv.Atoi(strings.TrimSpace(os.Getenv(k))); err == nil {
		return v
	}
	return d
}

type httpErr struct {
	status int
	detail any
}

func (e *httpErr) Error() string { return fmt.Sprint(e.detail) }

// ============================================================================ worker pool

type worker struct {
	id       int
	sock     string
	url      string
	ready    atomic.Bool
	load     atomic.Int64
	pid      atomic.Int64
	restarts atomic.Int64
	recycle  atomic.Bool
	threads  int
}

func pick() *worker {
	var best *worker
	for _, w := range workers {
		if w.ready.Load() && (best == nil || w.load.Load() < best.load.Load()) {
			best = w
		}
	}
	return best
}

func readyCount() (n int) {
	for _, w := range workers {
		if w.ready.Load() {
			n++
		}
	}
	return
}

func rssMB(pid int64) int {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return 0
	}
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "VmRSS:") {
			f := strings.Fields(l)
			if len(f) >= 2 {
				kb, _ := strconv.Atoi(f[1])
				return kb / 1024
			}
		}
	}
	return 0
}

func memTotalMB() int {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "MemTotal:") {
			f := strings.Fields(l)
			kb, _ := strconv.Atoi(f[1])
			return kb / 1024
		}
	}
	return 0
}

// supervise starts the worker, watches its readiness, restarts it when it exits, and recycles it when it is idle and too big.
func supervise(wk *worker) {
	for {
		wk.ready.Store(false)
		cmd := exec.Command("python", "/app/worker.py")
		cmd.Env = append(os.Environ(), "WORKER_SOCK="+wk.sock, fmt.Sprintf("WORKER_HTTP_PORT=%d", 8100+wk.id), fmt.Sprintf("WORKER_ID=%d", wk.id))
		if wk.threads > 0 {
			cmd.Env = append(cmd.Env, fmt.Sprintf("ORT_THREADS=%d", wk.threads))
		}
		if os.Getenv("MALLOC_ARENA_MAX") == "" && arenas > 0 { // memory control: glibc's per-thread malloc arenas made one process grow to 4-5 GB
			cmd.Env = append(cmd.Env, fmt.Sprintf("MALLOC_ARENA_MAX=%d", arenas))
		}
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		start := time.Now()
		if err := cmd.Start(); err != nil {
			log.Printf("worker %d: start failed: %v", wk.id, err)
			time.Sleep(2 * time.Second)
			continue
		}
		wk.pid.Store(int64(cmd.Process.Pid))
		exited := make(chan struct{})
		go func() { cmd.Wait(); close(exited) }()
		go monitor(wk, cmd, start, exited)
		<-exited
		wk.ready.Store(false)
		if wk.recycle.Swap(false) {
			log.Printf("worker %d recycled (memory)", wk.id)
		} else {
			wk.restarts.Add(1)
			log.Printf("worker %d exited unexpectedly; restarting", wk.id)
			time.Sleep(time.Second)
		}
	}
}

func monitor(wk *worker, cmd *exec.Cmd, start time.Time, exited chan struct{}) {
	hc := &http.Client{Timeout: 3 * time.Second}
	fails := 0
	for {
		wait := 500 * time.Millisecond
		if wk.ready.Load() {
			wait = 2 * time.Second
		}
		select {
		case <-exited:
			return
		case <-time.After(wait):
		}
		resp, err := hc.Get(wk.url + "/health/ready")
		ok := err == nil && resp.StatusCode == 200
		if resp != nil {
			resp.Body.Close()
		}
		if ok && !wk.ready.Load() {
			log.Printf("worker %d ready after %.1f s (ORT threads %d)", wk.id, time.Since(start).Seconds(), wk.threads)
		}
		if ok {
			fails = 0
			wk.ready.Store(true)
		} else if wk.ready.Load() {
			// a busy worker can answer its health probe late (GIL): only 3 misses in a row take it out of rotation
			if fails++; fails >= 3 {
				wk.ready.Store(false)
			}
		}
		// memory recycle: only while idle, only when another worker keeps serving
		if maxRSSMB > 0 && wk.ready.Load() && wk.load.Load() == 0 && readyCount() > 1 && rssMB(wk.pid.Load()) > maxRSSMB {
			wk.ready.Store(false)
			time.Sleep(300 * time.Millisecond) // requests picked just before are allowed to land
			if wk.load.Load() == 0 {
				wk.recycle.Store(true)
				cmd.Process.Signal(syscall.SIGTERM)
				return
			}
			wk.ready.Store(true)
		}
	}
}

// ============================================================================ worker protocol: [1 byte kind][uint32 LE length][payload]

func wsend(w io.Writer, kind byte, p []byte) error {
	h := [5]byte{kind}
	binary.LittleEndian.PutUint32(h[1:], uint32(len(p)))
	if _, err := w.Write(h[:]); err != nil {
		return err
	}
	_, err := w.Write(p)
	return err
}

func wrecv(r io.Reader) (byte, []byte, error) {
	var h [5]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return 0, nil, err
	}
	p := make([]byte, binary.LittleEndian.Uint32(h[1:]))
	_, err := io.ReadFull(r, p)
	return h[0], p, err
}

// call runs one op on the least-loaded ready worker. blobs are sent as B frames after the J header. onProgress gets P payloads.
func call(hdr map[string]any, blobs [][]byte, onProgress func([]byte)) ([]byte, error) {
	wk := pick()
	if wk == nil {
		return nil, &httpErr{503, "starting"}
	}
	wk.load.Add(1)
	defer wk.load.Add(-1)
	c, err := net.Dial("unix", wk.sock)
	if err != nil {
		return nil, &httpErr{503, "starting"}
	}
	defer c.Close()
	hdr["blobs"] = len(blobs)
	hb, _ := json.Marshal(hdr)
	bw := bufio.NewWriterSize(c, 1<<20)
	wsend(bw, 'J', hb)
	for _, b := range blobs {
		wsend(bw, 'B', b)
	}
	if err := bw.Flush(); err != nil {
		return nil, &httpErr{503, "worker unavailable"}
	}
	br := bufio.NewReaderSize(c, 1<<16)
	for {
		k, p, err := wrecv(br)
		if err != nil {
			return nil, &httpErr{500, "worker connection lost"}
		}
		switch k {
		case 'P':
			if onProgress != nil {
				onProgress(p)
			}
		case 'R':
			return p, nil
		case 'E':
			var e struct {
				Error  any `json:"error"`
				Status int `json:"status"`
			}
			json.Unmarshal(p, &e)
			return nil, &httpErr{e.Status, e.Error}
		}
	}
}

// ============================================================================ packing (= modules.mediapipe_pose.from_browser before its numpy post-steps)

const frameBytes = 8 + 4*(33*4+21*3+21*3+68*2+52) + 2

func put32(buf []byte, off int, v float64) { binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(float32(v))) }

// rows: `a = np.asarray(v, np.float32); if a.ndim == 2 and a.shape[0] == rows: arr[k, :, :min(d, a.shape[1])] = a[:, :d]`
func rows(buf []byte, base int, v *fastjson.Value, n, d int) error {
	if v == nil || v.Type() != fastjson.TypeArray {
		return nil
	}
	a, _ := v.Array()
	if len(a) == 0 || len(a) != n {
		return nil
	}
	r0, err := a[0].Array()
	if err != nil {
		return nil
	}
	w := len(r0)
	for _, r := range a {
		rr, err := r.Array()
		if err != nil || len(rr) != w {
			return &httpErr{422, "inhomogeneous landmark rows"}
		}
	}
	m := w
	if m > d {
		m = d
	}
	for i, r := range a {
		rr, _ := r.Array()
		for j := 0; j < m; j++ {
			f, err := rr[j].Float64()
			if err != nil {
				return &httpErr{422, "landmark values must be numbers"}
			}
			put32(buf, base+4*(i*d+j), f)
		}
	}
	return nil
}

func flag(v *fastjson.Value) bool {
	switch v.Type() {
	case fastjson.TypeTrue:
		return true
	case fastjson.TypeNumber:
		return v.GetFloat64() != 0
	}
	return false
}

// packFrames: t[T] f64 (s) | pose[T,33,4] | lh[T,21,3] | rh[T,21,3] | face[T,68,2] | bs[T,52] f32 | filled[T,2] u8.
// live = the old /v1/live rule: a hand that came from the browser's full-frame fill is dropped from the live preview.
func packFrames(frames []*fastjson.Value, live bool) ([]byte, error) {
	T := len(frames)
	buf := make([]byte, T*frameBytes)
	oP := 8 * T
	oL := oP + 4*T*33*4
	oR := oL + 4*T*21*3
	oF := oR + 4*T*21*3
	oB := oF + 4*T*68*2
	oX := oB + 4*T*52
	for k, f := range frames {
		binary.LittleEndian.PutUint64(buf[8*k:], math.Float64bits(f.GetFloat64("t")/1000.0))
		lh, rh := f.Get("lh"), f.Get("rh")
		fl := f.GetArray("fl")
		if live && len(fl) > 0 {
			if flag(fl[0]) {
				lh = nil
			}
			if len(fl) > 1 && flag(fl[1]) {
				rh = nil
			}
		}
		if len(fl) == 2 {
			if flag(fl[0]) {
				buf[oX+2*k] = 1
			}
			if flag(fl[1]) {
				buf[oX+2*k+1] = 1
			}
		}
		for _, x := range []struct {
			v       *fastjson.Value
			base, n int
			d       int
		}{{f.Get("pose"), oP + 4*k*33*4, 33, 4}, {lh, oL + 4*k*21*3, 21, 3}, {rh, oR + 4*k*21*3, 21, 3}, {f.Get("face"), oF + 4*k*68*2, 68, 2}} {
			if err := rows(buf, x.base, x.v, x.n, x.d); err != nil {
				return nil, err
			}
		}
		b := f.GetArray("bs")
		if len(b) > 52 {
			b = b[:52]
		}
		for j, v := range b {
			x, err := v.Float64()
			if err != nil {
				return nil, &httpErr{422, "bs values must be numbers"}
			}
			put32(buf, oB+4*(k*52+j), x)
		}
	}
	return buf, nil
}

// packCrops: app._crops (base64 → 2304 / 9216 bytes, anything else skipped) → metadata + the raw bytes in one blob
func packCrops(items []*fastjson.Value) ([]map[string]any, []byte) {
	meta, blob := []map[string]any{}, []byte{}
	if len(items) > maxFrames {
		items = items[:maxFrames]
	}
	for _, c := range items {
		gv, tv := c.Get("g"), c.Get("t")
		if gv == nil || tv == nil || gv.Type() != fastjson.TypeString {
			continue
		}
		g, err := base64.StdEncoding.DecodeString(string(gv.GetStringBytes()))
		if err != nil || len(g) != 2304 {
			continue
		}
		var side any
		if s := c.Get("side"); s != nil && s.Type() == fastjson.TypeNumber {
			side = s.GetFloat64()
		}
		m := map[string]any{"t": tv.GetFloat64(), "side": side, "occ": c.GetFloat64("occ")}
		blob = append(blob, g...)
		if g96v := c.Get("g96"); g96v != nil && g96v.Type() == fastjson.TypeString {
			if g96, err := base64.StdEncoding.DecodeString(string(g96v.GetStringBytes())); err == nil && len(g96) == 9216 {
				m["has96"] = true
				blob = append(blob, g96...)
			}
		}
		if p := c.GetArray("pts"); len(p) == 136 {
			pts := make([]float64, 136)
			for i, v := range p {
				pts[i] = v.GetFloat64()
			}
			m["pts"] = pts
		}
		meta = append(meta, m)
	}
	return meta, blob
}

// ============================================================================ HTTP handlers

func writeErr(w http.ResponseWriter, err error) {
	he, ok := err.(*httpErr)
	if !ok {
		he = &httpErr{500, err.Error()}
	}
	w.Header().Set("content-type", "application/json")
	w.WriteHeader(he.status)
	b, _ := json.Marshal(map[string]any{"detail": he.detail})
	w.Write(b)
}

func readBody(r *http.Request) ([]byte, error) {
	var src io.Reader = http.MaxBytesReader(nil, r.Body, 200<<20)
	// Mobile v2: the phone sends its landmark JSON gzip-compressed (Content-Encoding: gzip, lossless, ~5x smaller on a phone uplink).
	// The decompressed body is bounded the same way; a body without the header is read exactly as before.
	if strings.EqualFold(strings.TrimSpace(r.Header.Get("Content-Encoding")), "gzip") {
		zr, err := gzip.NewReader(src)
		if err != nil {
			return nil, &httpErr{400, "bad gzip body"}
		}
		defer zr.Close()
		src = io.LimitReader(zr, 200<<20+1)
	}
	b, err := io.ReadAll(src)
	if err != nil {
		return nil, &httpErr{413, "body too large or unreadable"}
	}
	if len(b) > 200<<20 {
		return nil, &httpErr{413, "body too large"}
	}
	return b, nil
}

// parseTranslate: the TranslateRequest rules of app.py (pydantic defaults + app._check) → worker header + [tensors+crops, (raw body)]
func parseTranslate(body []byte) (map[string]any, [][]byte, error) {
	p := fjPool.Get()
	defer fjPool.Put(p)
	v, err := p.ParseBytes(body)
	if err != nil {
		return nil, nil, &httpErr{422, "invalid JSON: " + err.Error()}
	}
	fr, wv, hv := v.Get("frames"), v.Get("width"), v.Get("height")
	if fr == nil || fr.Type() != fastjson.TypeArray || wv == nil || hv == nil || wv.Type() != fastjson.TypeNumber || hv.Type() != fastjson.TypeNumber {
		return nil, nil, &httpErr{422, "frames, width and height are required"}
	}
	frames, _ := fr.Array()
	for _, f := range frames {
		if t := f.Get("t"); t == nil || t.Type() != fastjson.TypeNumber {
			return nil, nil, &httpErr{422, "every frame needs a numeric t"}
		}
	}
	str := func(k, d string) string {
		if x := v.Get(k); x != nil && x.Type() == fastjson.TypeString {
			return string(x.GetStringBytes())
		}
		return d
	}
	boo := func(k string, d bool) bool {
		if x := v.Get(k); x != nil && x.Type() != fastjson.TypeNull {
			return flag(x)
		}
		return d
	}
	vocab, voice, al := str("vocab", "conversation"), str("voice", "male"), str("alphabet", "en")
	minp := 0.8
	if x := v.Get("speak_min_p"); x != nil && x.Type() != fastjson.TypeNull {
		minp = x.GetFloat64()
		if minp < 0 || minp > 1 {
			return nil, nil, &httpErr{422, "speak_min_p must be in [0, 1]"}
		}
	}
	if len(frames) == 0 {
		return nil, nil, &httpErr{400, "no frames"}
	}
	if len(frames) > maxFrames {
		return nil, nil, &httpErr{413, fmt.Sprintf("too many frames (max %d)", maxFrames)}
	}
	if vocab != "conversation" && vocab != "full" {
		return nil, nil, &httpErr{400, "vocab must be conversation | full"}
	}
	blob, err := packFrames(frames, false)
	if err != nil {
		return nil, nil, err
	}
	meta, cb := packCrops(v.GetArray("face_crops"))
	ub := []map[string]string{}
	for _, m := range v.GetArray("user_bank") {
		ub = append(ub, map[string]string{"word": string(m.GetStringBytes("word")), "z": string(m.GetStringBytes("z"))})
	}
	var fb any
	if x := v.Get("face_baseline"); x != nil && x.Type() == fastjson.TypeArray {
		a := x.GetArray()
		f := make([]float64, len(a))
		for i, e := range a {
			f[i] = e.GetFloat64()
		}
		fb = f
	}
	hdr := map[string]any{"op": "translate", "T": len(frames), "width": wv.GetInt(), "height": hv.GetInt(), "vocab": vocab, "llm": boo("llm", true),
		"speak": boo("speak", false), "speak_min_p": minp, "voice": voice, "face_question": boo("face_question", false), "face_baseline": fb,
		"user_bank": ub, "alphabet": al, "spell_only": boo("spell_only", false), "crops": meta}
	blobs := [][]byte{append(blob, cb...)}
	if saveOn { // diagnosis copy (app._save_request): the worker re-reads the body on its background thread, off the response path
		blobs = append(blobs, body)
	}
	return hdr, blobs, nil
}

func translate(stream bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		translating.Add(1)
		defer translating.Add(-1)
		body, err := readBody(r)
		if err != nil {
			writeErr(w, err)
			return
		}
		hdr, blobs, err := parseTranslate(body)
		if err != nil {
			writeErr(w, err)
			return
		}
		if stream {
			streamJob(w, hdr, blobs)
			return
		}
		res, err := call(hdr, blobs, nil)
		if err != nil {
			writeErr(w, err)
			return
		}
		w.Header().Set("content-type", "application/json")
		w.Write(res)
	}
}

// streamJob: NDJSON exactly as app._stream — {"stage": "received"} first, the worker's progress lines, then {"result": …} or {"error", "status"}
func streamJob(w http.ResponseWriter, hdr map[string]any, blobs [][]byte) {
	hdr["stream"] = true
	w.Header().Set("content-type", "application/x-ndjson")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("Cache-Control", "no-cache")
	fl, _ := w.(http.Flusher)
	var mu sync.Mutex
	line := func(b []byte) {
		mu.Lock()
		w.Write(b)
		w.Write([]byte("\n"))
		if fl != nil {
			fl.Flush()
		}
		mu.Unlock()
	}
	line([]byte(`{"stage": "received", "p": 0.02}`))
	res, err := call(hdr, blobs, line)
	if err != nil {
		he, ok := err.(*httpErr)
		if !ok {
			he = &httpErr{500, err.Error()}
		}
		b, _ := json.Marshal(map[string]any{"error": fmt.Sprint(he.detail), "status": he.status})
		line(b)
		return
	}
	line(append(append([]byte(`{"result": `), res...), '}'))
}

func face(w http.ResponseWriter, r *http.Request) {
	body, err := readBody(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	p := fjPool.Get()
	defer fjPool.Put(p)
	v, err := p.ParseBytes(body)
	if err != nil {
		writeErr(w, &httpErr{422, "invalid JSON"})
		return
	}
	crops := v.GetArray("crops")
	if len(crops) > 64 {
		writeErr(w, &httpErr{413, "too many crops"})
		return
	}
	meta, blob := packCrops(crops)
	var st any
	if s := v.Get("state"); s != nil && s.Type() != fastjson.TypeNull {
		st = json.RawMessage(s.MarshalTo(nil))
	}
	res, err := call(map[string]any{"op": "face", "crops": meta, "state": st}, [][]byte{blob}, nil)
	if err != nil {
		writeErr(w, err)
		return
	}
	w.Header().Set("content-type", "application/json")
	w.Write(res)
}

// video (mobile app / uploads): the multipart file is streamed to a temp file by Go; the worker reads the path and deletes it
func video(stream bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		translating.Add(1)
		defer translating.Add(-1)
		mr, err := r.MultipartReader()
		if err != nil {
			writeErr(w, &httpErr{422, "multipart body expected"})
			return
		}
		var path, name string
		for {
			part, err := mr.NextPart()
			if err != nil {
				break
			}
			if part.FormName() == "file" && path == "" {
				name = part.FileName()
				ext := filepath.Ext(name)
				if ext == "" {
					ext = ".mp4"
				}
				f, err := os.CreateTemp("", "upload-*"+ext)
				if err == nil {
					_, err = io.Copy(f, part)
					f.Close()
					path = f.Name()
				}
				if err != nil {
					writeErr(w, &httpErr{500, "upload failed"})
					return
				}
			}
			part.Close()
		}
		if path == "" {
			writeErr(w, &httpErr{422, "file is required"})
			return
		}
		q := r.URL.Query()
		qb := func(k string, d bool) bool {
			if v := q.Get(k); v != "" {
				switch strings.ToLower(v) {
				case "1", "true", "on", "yes", "t", "y":
					return true
				}
				return false
			}
			return d
		}
		qs := func(k, d string) string {
			if v := q.Get(k); v != "" {
				return v
			}
			return d
		}
		minp := 0.8
		if v := q.Get("speak_min_p"); v != "" {
			if minp, err = strconv.ParseFloat(v, 64); err != nil || minp < 0 || minp > 1 {
				os.Remove(path)
				writeErr(w, &httpErr{422, "speak_min_p must be in [0, 1]"})
				return
			}
		}
		hdr := map[string]any{"op": "video", "path": path, "name": name, "vocab": qs("vocab", "conversation"), "llm": qb("llm", true), "speak": qb("speak", false),
			"face_question": qb("face_question", false), "speak_min_p": minp, "voice": qs("voice", "male"), "alphabet": qs("alphabet", "en"),
			"spell_only": qb("spell_only", false)}
		if stream {
			streamJob(w, hdr, nil)
			return
		}
		res, err := call(hdr, nil, nil)
		if err != nil {
			os.Remove(path)
			writeErr(w, err)
			return
		}
		w.Header().Set("content-type", "application/json")
		w.Write(res)
	}
}

// ============================================================================ live WebSocket: one worker session per socket (session manager)

var goRoutes = map[string]bool{"/v1/translate": true, "/v1/translate/stream": true, "/v1/translate/video": true, "/v1/translate/video/stream": true,
	"/v1/face": true, "/v1/live": true}

var upgrader = websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }, ReadBufferSize: 1 << 16, WriteBufferSize: 1 << 14}

func live(w http.ResponseWriter, r *http.Request) {
	ws, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer ws.Close()
	ws.SetReadLimit(8 << 20)
	liveCount.Add(1)
	defer liveCount.Add(-1)
	_, initb, err := ws.ReadMessage()
	if err != nil {
		return
	}
	var init map[string]json.RawMessage
	json.Unmarshal(initb, &init)
	hw := []int{720, 1280}
	if v, ok := init["hw"]; ok && string(v) != "null" {
		var x []float64
		if json.Unmarshal(v, &x) == nil && len(x) == 2 {
			hw = []int{int(x[0]), int(x[1])}
		}
	} else {
		h, wd := 720.0, 1280.0
		if v, ok := init["height"]; ok {
			json.Unmarshal(v, &h)
		}
		if v, ok := init["width"]; ok {
			json.Unmarshal(v, &wd)
		}
		hw = []int{int(h), int(wd)}
	}
	hdr := map[string]any{"op": "live", "hw": hw, "vocab": "conversation", "busy": translating.Load()}
	if v, ok := init["vocab"]; ok {
		var s string
		json.Unmarshal(v, &s)
		hdr["vocab"] = s
	}
	if v, ok := init["alphabet"]; ok {
		var s any
		json.Unmarshal(v, &s)
		hdr["alphabet"] = s
	}
	wk := pick()
	if wk == nil {
		ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(1013, "starting"))
		return
	}
	wk.load.Add(1) // a live session counts as load: the utterance's own /translate goes to another worker when there is one
	defer wk.load.Add(-1)
	c, err := net.Dial("unix", wk.sock)
	if err != nil {
		ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(1013, "starting"))
		return
	}
	defer c.Close()
	hb, _ := json.Marshal(hdr)
	if wsend(c, 'J', hb) != nil {
		return
	}
	done := make(chan struct{})
	go func() { // worker → browser
		defer close(done)
		br := bufio.NewReader(c)
		for {
			k, p, err := wrecv(br)
			if err != nil {
				return
			}
			if k == 'U' {
				ws.WriteMessage(websocket.TextMessage, p)
				var u struct {
					Final bool `json:"final"`
				}
				if json.Unmarshal(p, &u) == nil && u.Final {
					return
				}
			}
		}
	}()
	var parser fastjson.Parser
	lastBusy := translating.Load()
	for { // browser → worker (synchronous writes = back-pressure)
		_, msg, err := ws.ReadMessage()
		if err != nil {
			c.Close() // disconnect: the worker closes the stream without flushing, as before
			<-done
			return
		}
		if b := translating.Load(); b != lastBusy { // the "a whole-utterance request is running" signal, across all workers
			lastBusy = b
			wsend(c, 'C', []byte(fmt.Sprintf(`{"busy": %d}`, b)))
		}
		v, err := parser.ParseBytes(msg)
		if err != nil {
			continue
		}
		if e := v.Get("end"); e != nil && flag(e) {
			wsend(c, 'C', []byte(`{"end": true}`))
			break
		}
		if pz := v.Get("pause"); pz != nil {
			wsend(c, 'C', []byte(fmt.Sprintf(`{"pause": %t}`, flag(pz))))
			continue
		}
		blob, err := packFrames([]*fastjson.Value{v}, true)
		if err != nil {
			continue
		}
		if wsend(c, 'F', blob) != nil {
			<-done
			return
		}
	}
	<-done
	ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""))
}

// ============================================================================ main

func autoWorkers() (n, threads int) {
	cpus := runtime.NumCPU()
	n = envInt("SIGN_WORKERS", 0)
	if n <= 0 { // auto: one worker per 6 logical CPUs, and only as many as the memory holds: SIGN_WORKER_MEM_MB per worker (measured peak
		// 3.6 GB with the live pipeline loaded) after SIGN_MEM_RESERVE_MB for the rest of the stack (tts, text→sign, web ≈ 4 GB)
		per := envInt("SIGN_WORKER_MEM_MB", 3500)
		n = cpus / 6
		if mem := memTotalMB(); mem > 0 {
			if byMem := (mem - envInt("SIGN_MEM_RESERVE_MB", 4096)) / per; byMem < n {
				n = byMem
			}
		}
		if mx := envInt("SIGN_WORKERS_MAX", 4); n > mx {
			n = mx
		}
		if n < 1 {
			n = 1
		}
	}
	threads = envInt("ORT_THREADS", 0)
	if threads <= 0 && n > 1 { // the cores are shared out (one worker keeps the old automatic min(8, cores))
		threads = cpus / n
		if threads > 8 {
			threads = 8
		}
		if threads < 1 {
			threads = 1
		}
	}
	return
}

func main() {
	if strings.ToLower(env("SIGN_FRONT", "go")) == "python" { // rollback: the old single uvicorn process, nothing of Go in the path
		args := []string{"uvicorn", "app:app", "--host", "0.0.0.0", "--port", env("PORT", "8000"), "--workers", "1"}
		bin, _ := exec.LookPath("uvicorn")
		log.Fatal(syscall.Exec(bin, args, os.Environ()))
	}
	n, threads := autoWorkers()
	if maxRSSMB == 0 && n > 1 {
		maxRSSMB = envInt("SIGN_WORKER_MEM_MB", 3500) + 500
	}
	log.Printf("sign front door: %d worker(s), ORT threads per worker %d (0 = automatic), recycle above %d MB RSS (0 = off), CPUs %d, memory %d MB",
		n, threads, maxRSSMB, runtime.NumCPU(), memTotalMB())
	for i := 0; i < n; i++ {
		wk := &worker{id: i, sock: fmt.Sprintf("/tmp/sign-worker-%d.sock", i), url: fmt.Sprintf("http://127.0.0.1:%d", 8100+i), threads: threads}
		workers = append(workers, wk)
		go supervise(wk)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/translate", translate(false))
	mux.HandleFunc("POST /v1/translate/stream", translate(true))
	mux.HandleFunc("POST /v1/translate/video", video(false))
	mux.HandleFunc("POST /v1/translate/video/stream", video(true))
	mux.HandleFunc("POST /v1/face", face)
	mux.HandleFunc("GET /v1/live", live)
	mux.HandleFunc("GET /health/live", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("content-type", "application/json")
		w.Write([]byte(`{"ok":true}`))
	})
	mux.HandleFunc("GET /v1/front", func(w http.ResponseWriter, r *http.Request) { // the front door's own state (workers, load, memory)
		ws := []map[string]any{}
		for _, wk := range workers {
			ws = append(ws, map[string]any{"id": wk.id, "ready": wk.ready.Load(), "load": wk.load.Load(), "rss_mb": rssMB(wk.pid.Load()),
				"restarts": wk.restarts.Load(), "ort_threads": wk.threads})
		}
		w.Header().Set("content-type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"front": "go", "workers": ws, "translating": translating.Load(), "live_sessions": liveCount.Load(),
			"served": served.Load(), "recycle_rss_mb": maxRSSMB})
	})
	proxies := map[int]*httputil.ReverseProxy{}
	for _, wk := range workers {
		u, _ := url.Parse(wk.url)
		p := httputil.NewSingleHostReverseProxy(u)
		p.FlushInterval = -1
		proxies[wk.id] = p
	}
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) { // the other routes (health, info, vocab, capture …): the unchanged FastAPI app
		wk := pick()
		if wk == nil {
			writeErr(w, &httpErr{503, "starting"})
			return
		}
		proxies[wk.id].ServeHTTP(w, r)
	})
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		served.Add(1)
		if goRoutes[r.URL.Path] { // proxied routes keep the FastAPI app's own CORS headers (never two)
			w.Header().Set("Access-Control-Allow-Origin", env("CORS_ORIGINS", "*"))
		}
		if r.Method == http.MethodOptions && goRoutes[r.URL.Path] {
			w.Header().Set("Access-Control-Allow-Methods", "*")
			w.Header().Set("Access-Control-Allow-Headers", "*")
			return
		}
		if r.URL.Path != "/health/live" && r.URL.Path != "/v1/front" && readyCount() == 0 {
			writeErr(w, &httpErr{503, "starting"}) // nothing is served until a worker has loaded + warmed the models (as before: port opened after start-up)
			return
		}
		mux.ServeHTTP(w, r)
	})
	srv := &http.Server{Addr: ":" + env("PORT", "8000"), Handler: h, ReadHeaderTimeout: 15 * time.Second}
	log.Fatal(srv.ListenAndServe())
}
