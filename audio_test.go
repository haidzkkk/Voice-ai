package main

import (
	"bytes"
	"math"
	"testing"
)

// fakeMP3: n frame MPEG2 Layer III 24 kHz 48 kbps (giống MP3 giọng trực tuyến), có frame Info đầu.
func fakeMP3(n int) []byte {
	h := []byte{0xFF, 0xF3, 0x64, 0xC4}
	f, _ := mp3Header(h)
	frame := make([]byte, f.end)
	copy(frame, h)
	for i := 4; i < len(frame); i++ {
		frame[i] = 0x55
	}
	info := append([]byte(nil), frame...)
	copy(info[4+9:], "Info")
	return append(info, bytes.Repeat(frame, n)...)
}

func fakeWav(secs float64) []byte {
	fmtc := []byte{1, 0, 1, 0, 0xC0, 0x5D, 0, 0, 0x80, 0xBB, 0, 0, 2, 0, 16, 0} // PCM mono 24 kHz 16-bit
	return buildWav(fmtc, make([]byte, int(secs*24000)*2))
}

func near(a, b float64) bool { return math.Abs(a-b) < 0.06 }

func TestMergeMP3(t *testing.T) {
	a, b := fakeMP3(100), fakeMP3(50) // 2.4 s, 1.2 s
	if d := audioDuration(a, "mp3"); !near(d, 2.4) {
		t.Fatalf("dur a = %v", d)
	}
	out, dur, err := mergeAudio([][]byte{a, b}, "mp3", []float64{0, 1})
	if err != nil || !near(dur, 4.6) || !near(audioDuration(out, "mp3"), dur) {
		t.Fatalf("merge: %v %v %v", dur, audioDuration(out, "mp3"), err)
	}
	if bytes.Contains(out, []byte("Info")) {
		t.Fatal("frame Info của từng file phải bị bỏ")
	}
	lead, _ := prependSilence(a, "mp3", 2)
	if d := audioDuration(lead, "mp3"); !near(d, 4.4) {
		t.Fatalf("lead dur = %v", d)
	}
}

func TestMergeWav(t *testing.T) {
	out, dur, err := mergeAudio([][]byte{fakeWav(1), fakeWav(2)}, "wav", []float64{2, 0.5})
	if err != nil || !near(dur, 5.5) || !near(audioDuration(out, "wav"), 5.5) {
		t.Fatalf("%v %v", dur, err)
	}
	if _, _, err := mergeAudio([][]byte{fakeMP3(10), fakeWav(1)}, "mp3", []float64{0, 0}); err == nil {
		t.Fatal("phải báo lỗi khi lẫn định dạng")
	}
}

func TestOutPath(t *testing.T) {
	for _, bad := range []string{"../x.mp3", "a/../x.mp3", "a/b/c.mp3", "a/x.txt", "/x.mp3", `a\x.mp3`, ""} {
		if _, ok := outPath(bad); ok {
			t.Errorf("%q phải bị chặn", bad)
		}
	}
	for _, good := range []string{"x.mp3", "Chương_4/1.1_Chương_4.wav"} {
		if _, ok := outPath(good); !ok {
			t.Errorf("%q phải hợp lệ", good)
		}
	}
	if g := groupSlug("{giọng vui} Chương 4. Thói quen nhỏ, thay đổi lớn"); g != "Chương_4._Thói_quen_nhỏ,_thay" {
		t.Errorf("groupSlug = %q", g)
	}
}
