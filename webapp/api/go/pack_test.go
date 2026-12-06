package main

// Parity helper (scripts/latency_opt/go_front_tensors.py): GO_PACK_IN = a JSON list of frame lists → GO_PACK_OUT/<i>_<live>.bin, the exact
// tensors the front door sends to a worker, so they can be compared byte for byte with modules.mediapipe_pose.from_browser.
import (
	"bytes"
	"compress/gzip"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/valyala/fastjson"
)

func TestPackDump(t *testing.T) {
	in, out := os.Getenv("GO_PACK_IN"), os.Getenv("GO_PACK_OUT")
	if in == "" || out == "" {
		t.Skip("GO_PACK_IN / GO_PACK_OUT not set")
	}
	b, err := os.ReadFile(in)
	if err != nil {
		t.Fatal(err)
	}
	v, err := fastjson.ParseBytes(b)
	if err != nil {
		t.Fatal(err)
	}
	for i, utt := range v.GetArray() {
		for _, live := range []bool{false, true} {
			var blob []byte
			if live { // the WebSocket path packs one frame per message
				for _, f := range utt.GetArray() {
					one, err := packFrames([]*fastjson.Value{f}, true)
					if err != nil {
						t.Fatal(err)
					}
					blob = append(blob, one...)
				}
			} else {
				blob, err = packFrames(utt.GetArray(), false)
				if err != nil {
					t.Fatal(err)
				}
			}
			l := 0
			if live {
				l = 1
			}
			os.WriteFile(filepath.Join(out, fmt.Sprintf("%d_%d.bin", i, l)), blob, 0o644)
		}
	}
}

func TestRejectsLikePydantic(t *testing.T) {
	cases := map[string]int{
		`{"width":1,"height":1,"frames":[]}`:                                     400,
		`{"width":1,"height":1}`:                                                 422,
		`{"width":1,"height":1,"frames":[{"pose":[]}]}`:                          422,
		`{"width":1,"height":1,"frames":[{"t":0}],"vocab":"x"}`:                  400,
		`{"width":1,"height":1,"frames":[{"t":0}],"speak_min_p":2}`:              422,
		`{"width":1,"height":1,"frames":[{"t":0,"lh":[[1,2],[1]]}]}`:              0, // a hand of 2 points ≠ 21: ignored, as from_browser
		`{"width":1,"height":1,"frames":[{"t":0,"pose":[[1,2,3]]}]}`:              0,
	}
	for body, want := range cases {
		_, _, err := parseTranslate([]byte(body))
		got := 0
		if err != nil {
			got = err.(*httpErr).status
		}
		if got != want {
			t.Errorf("%s → %d, want %d", body, got, want)
		}
	}
}

// Mobile v2: a gzip body (Content-Encoding: gzip) reads to the same bytes as the plain one; a broken one is a 400, never a panic.
func TestReadBodyGzip(t *testing.T) {
	raw := []byte(`{"frames":[{"t":0,"pose":[],"lh":[],"rh":[],"face":[],"bs":[]}],"width":640,"height":480}`)
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	zw.Write(raw)
	zw.Close()
	r := httptest.NewRequest("POST", "/v1/translate", bytes.NewReader(buf.Bytes()))
	r.Header.Set("Content-Encoding", "gzip")
	b, err := readBody(r)
	if err != nil || !bytes.Equal(b, raw) {
		t.Fatalf("gzip body: %v %q", err, b)
	}
	r = httptest.NewRequest("POST", "/v1/translate", bytes.NewReader(raw))
	if b, err = readBody(r); err != nil || !bytes.Equal(b, raw) {
		t.Fatalf("plain body: %v", err)
	}
	r = httptest.NewRequest("POST", "/v1/translate", bytes.NewReader([]byte("not gzip")))
	r.Header.Set("Content-Encoding", "gzip")
	if _, err = readBody(r); err == nil {
		t.Fatal("broken gzip accepted")
	}
}
