package main

// Ghép / chèn lặng cho audio đã tạo (MP3 hoặc WAV PCM) mà không cần bộ mã hoá:
// MP3 nối theo frame, khoảng lặng là các frame Layer III rỗng (side info = 0 → giải mã ra
// im lặng) dựng từ header của chính file đó; WAV nối thẳng mẫu PCM.

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
)

var (
	mp3Bitrates = [2][16]int{ // [0] MPEG1 Layer III, [1] MPEG2/2.5 Layer III (kbps)
		{0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0},
		{0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0},
	}
	mp3Rates = map[int][3]int{3: {44100, 48000, 32000}, 2: {22050, 24000, 16000}, 0: {11025, 12000, 8000}}
)

type mp3Frame struct {
	start, end int
	rate, spf  int // tần số mẫu, số mẫu mỗi frame
	version    int // 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
}

// mp3Header đọc header frame Layer III tại b[0:4]; ok=false nếu không phải header hợp lệ.
func mp3Header(b []byte) (f mp3Frame, ok bool) {
	if len(b) < 4 || b[0] != 0xFF || b[1]&0xE0 != 0xE0 {
		return f, false
	}
	ver, layer := int(b[1]>>3&3), int(b[1]>>1&3)
	bri, sri, pad := int(b[2]>>4), int(b[2]>>2&3), int(b[2]>>1&1)
	if ver == 1 || layer != 1 || bri == 0 || bri == 15 || sri == 3 {
		return f, false
	}
	row, spf, k := 0, 1152, 144
	if ver != 3 {
		row, spf, k = 1, 576, 72
	}
	f.rate, f.spf, f.version = mp3Rates[ver][sri], spf, ver
	f.end = k*mp3Bitrates[row][bri]*1000/f.rate + pad
	return f, f.end > 4
}

// mp3Frames tách các frame audio (bỏ ID3v2 đầu, ID3v1 cuối và frame Xing/Info/VBRI — frame
// đó mang tổng thời lượng của riêng file, để lại sau khi ghép thì trình phát báo sai độ dài).
func mp3Frames(data []byte) []mp3Frame {
	i := 0
	if len(data) > 10 && string(data[:3]) == "ID3" {
		i = 10 + int(data[6]&0x7F)<<21 | int(data[7]&0x7F)<<14 | int(data[8]&0x7F)<<7 | int(data[9]&0x7F)
	}
	var out []mp3Frame
	for i+4 <= len(data) {
		f, ok := mp3Header(data[i:])
		if !ok || i+f.end > len(data) {
			if len(data)-i >= 128 && string(data[i:i+3]) == "TAG" {
				break
			}
			i++ // mất đồng bộ: dò tiếp
			continue
		}
		f.start, f.end = i, i+f.end
		head := data[f.start:min(f.end, f.start+48)]
		if !(len(out) == 0 && (bytes.Contains(head, []byte("Xing")) || bytes.Contains(head, []byte("Info")) || bytes.Contains(head, []byte("VBRI")))) {
			out = append(out, f)
		}
		i = f.end
	}
	return out
}

// mp3Silence: các frame rỗng đủ dài secs giây, cùng định dạng với frame mẫu f; trả kèm số frame.
func mp3Silence(data []byte, f mp3Frame, secs float64) ([]byte, int) {
	h := append([]byte(nil), data[f.start:f.start+4]...)
	h[1] |= 0x01  // không CRC
	h[2] &^= 0x02 // không padding
	g, _ := mp3Header(h)
	n := int(math.Ceil(secs * float64(f.rate) / float64(f.spf)))
	frame := make([]byte, g.end)
	copy(frame, h)
	return bytes.Repeat(frame, n), n
}

type wavInfo struct {
	fmtChunk []byte // nội dung chunk "fmt "
	data     []byte
	rate     int
	align    int
}

func parseWav(b []byte) (w wavInfo, err error) {
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return w, errors.New("không phải WAV")
	}
	for i := 12; i+8 <= len(b); {
		id, n := string(b[i:i+4]), int(binary.LittleEndian.Uint32(b[i+4:i+8]))
		body := b[i+8 : min(len(b), i+8+n)]
		switch id {
		case "fmt ":
			if len(body) < 16 {
				return w, errors.New("WAV hỏng")
			}
			w.fmtChunk = body
			w.rate = int(binary.LittleEndian.Uint32(body[4:8]))
			w.align = int(binary.LittleEndian.Uint16(body[12:14]))
		case "data":
			w.data = body
		}
		i += 8 + n + n%2
	}
	if w.fmtChunk == nil || w.data == nil || w.align == 0 {
		return w, errors.New("WAV thiếu fmt/data")
	}
	return w, nil
}

func buildWav(fmtChunk, data []byte) []byte {
	var b bytes.Buffer
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, uint32(4+8+len(fmtChunk)+len(fmtChunk)%2+8+len(data)))
	b.WriteString("WAVEfmt ")
	binary.Write(&b, binary.LittleEndian, uint32(len(fmtChunk)))
	b.Write(fmtChunk)
	if len(fmtChunk)%2 == 1 {
		b.WriteByte(0)
	}
	b.WriteString("data")
	binary.Write(&b, binary.LittleEndian, uint32(len(data)))
	b.Write(data)
	return b.Bytes()
}

func wavSilence(w wavInfo, secs float64) []byte {
	return make([]byte, int(secs*float64(w.rate))*w.align)
}

// prependSilence chèn secs giây lặng vào đầu audio (dùng cho đoạn đầu mỗi group).
func prependSilence(data []byte, ext string, secs float64) ([]byte, error) {
	if secs <= 0 {
		return data, nil
	}
	out, _, err := mergeAudio([][]byte{data}, ext, []float64{secs})
	return out, err
}

// mergeAudio nối các file cùng định dạng; gaps[i] = giây lặng chèn TRƯỚC file i.
// Trả audio ghép + tổng thời lượng (giây).
func mergeAudio(parts [][]byte, ext string, gaps []float64) ([]byte, float64, error) {
	if len(parts) == 0 {
		return nil, 0, errors.New("không có đoạn nào để ghép")
	}
	if ext == "wav" {
		var first wavInfo
		var data []byte
		for i, p := range parts {
			w, err := parseWav(p)
			if err != nil {
				return nil, 0, err
			}
			if i == 0 {
				first = w
			} else if !bytes.Equal(w.fmtChunk, first.fmtChunk) {
				return nil, 0, errors.New("các đoạn khác định dạng âm thanh, không ghép được")
			}
			data = append(append(data, wavSilence(w, gaps[i])...), w.data...)
		}
		return buildWav(first.fmtChunk, data), float64(len(data)/first.align) / float64(first.rate), nil
	}
	var out []byte
	var ref mp3Frame
	samples := 0
	for i, p := range parts {
		fr := mp3Frames(p)
		if len(fr) == 0 {
			return nil, 0, errors.New("file MP3 hỏng hoặc rỗng")
		}
		if i == 0 {
			ref = fr[0]
		} else if fr[0].rate != ref.rate || fr[0].version != ref.version {
			return nil, 0, errors.New("các đoạn khác tần số mẫu (đổi giọng/chế độ giữa chừng?), không ghép được")
		}
		if gaps[i] > 0 {
			s, n := mp3Silence(p, fr[0], gaps[i])
			out = append(out, s...)
			samples += n * fr[0].spf
		}
		for _, f := range fr {
			out = append(out, p[f.start:f.end]...)
		}
		samples += len(fr) * fr[0].spf
	}
	return out, float64(samples) / float64(ref.rate), nil
}

// audioDuration: thời lượng (giây) của một file MP3/WAV.
func audioDuration(data []byte, ext string) float64 {
	if ext == "wav" {
		if w, err := parseWav(data); err == nil {
			return float64(len(w.data)/w.align) / float64(w.rate)
		}
		return 0
	}
	fr := mp3Frames(data)
	if len(fr) == 0 {
		return 0
	}
	return float64(len(fr)*fr[0].spf) / float64(fr[0].rate)
}
