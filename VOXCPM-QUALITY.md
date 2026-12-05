# VoxCPM2 + giọng cá nhân — Phân tích lỗi đọc & kế hoạch nâng chất lượng

Tài liệu dev. Mục tiêu: giọng clone đọc **đúng chữ tuyệt đối**, **đều sắc thái**, **đều tốc độ**
xuyên suốt cả bài. Hiện tại ~70–80% lần gen là sạch; 20–30% còn lỗi.

Phạm vi: chỉ đường đi `engine=voxcpm` + `custom=true` (giọng cá nhân). Giọng mẫu (file gốc) nghe
bình thường → lỗi nằm ở **phần model sinh ra**, không phải ở mẫu.

---

## 1. Ca kiểm thử chuẩn

```
Năm 1915, ông hoàn thành thuyết tương đối rộng, giải thích trọng lực là sự uốn cong của không gian và thời gian. Năm 1919, đoàn quan sát nhật thực của Arthur Eddington xác nhận ánh sáng bị bẻ cong khi đi gần Mặt Trời, và Einstein trở thành ngôi sao toàn cầu gần như chỉ sau một đêm.
Thú vị là giải Nobel Vật lý năm 1921 trao cho ông không phải vì thuyết tương đối, mà vì công trình về hiệu ứng quang điện. Ngày nay, GPS trên điện thoại của bạn vẫn phải tính đến thuyết tương đối, nếu không vị trí sẽ lệch dần mỗi ngày.
```

### Pipeline hiện tại làm gì với câu này (đã chạy thật qua `engine_server.py`)

`synthesize()` → `space_after_punct()` → `desc_spans()` → `coarse_groups(limit=700)` → `normalize_vi()`:

| Cụm | Loại | Độ dài | Văn bản đưa vào model |
|---|---|---|---|
| 1 | para | 282 ký tự / 69 âm tiết | `năm một nghìn chín trăm mười lăm, ông hoàn thành … của arthur eddington xác nhận … và einstein trở thành … sau một đêm.` |
| 2 | para | 235 ký tự / 57 âm tiết | `thú vị là giải nobel vật lý năm một nghìn chín trăm hai mươi mốt … ngày nay, gps trên điện thoại … mỗi ngày.` |

Hệ quả quan trọng:

- **Cả bài = 2 lần `generate()` độc lập**, mỗi lần ~18–22 giây audio. 4 câu nhưng model chỉ
  "thấy" 2 cụm; ranh giới **câu** nằm *bên trong* một lần sinh, ranh giới **đoạn** nằm *giữa* hai
  lần sinh.
- Mỗi lần sinh nhận **cùng một prompt** (giọng mẫu), **không biết** đoạn trước đã đọc thế nào.
- Nhiễu khởi tạo của bộ khuếch tán là ngẫu nhiên, không seed
  (`voxcpm/modules/locdit/unified_cfm.py`: `z = torch.randn(...)`) → hai lần sinh = hai "lần
  diễn" khác nhau.
- `normalize_vi()` hạ toàn bộ về chữ thường: `GPS → gps`, `Arthur Eddington → arthur eddington`,
  `Einstein → einstein`, `Nobel → nobel`. Không có bước Việt hoá tên riêng/viết tắt.
- Tokenizer VoxCPM2 tách chữ có dấu tiếng Việt thành **từng byte** (ví dụ `những` →
  `nh,�,�,�,ng`) → chuỗi token dài, model dễ "trượt" hơn với tiếng Việt so với tiếng Anh/Trung.

### Cơ chế bám giọng (nhắc lại, xem `voxcpm2.py::_generate_with_prompt_cache`)

Khi giọng cá nhân có `ref_text_verified=true`, app chạy reference **+ prompt** (`engine_server.py`
`use_refprompt`): model nhận `[ref_audio] + tokens(prompt_text + target_text) + [audio prompt]`
và **đọc tiếp** từ cuối audio prompt. `prompt_text + target_text` được nối **thẳng**, không có
ký tự ngăn cách.

---

## 2. Ba loại lỗi — triệu chứng, vị trí, nguyên nhân

Ký hiệu: ✅ = đã xác nhận bằng code/dữ liệu; 🔶 = giả thuyết, cần đo (Phase 0).

### Lỗi 1 — Sắc thái câu sau khác câu trước

| Vị trí | Nguyên nhân |
|---|---|
| Giữa 2 **đoạn** (cụm 1 → cụm 2) | ✅ Hai lần `generate()` độc lập, nhiễu ngẫu nhiên, không có ngữ cảnh audio đoạn trước → mỗi đoạn tự "chọn" một cách diễn. |
| Giữa 2 **câu** trong cùng đoạn | 🔶 Một lần sinh dài ~20 s: càng xa prompt, giọng càng trôi khỏi giọng mẫu. Model cũng tự "diễn" theo nghĩa câu (ví dụ "ngôi sao toàn cầu" → hào hứng hơn). |
| Cả hai | 🔶 Giọng mẫu không trung tính (nhạc nền, giọng "MC YouTube", cảm xúc mạnh) → model có nhiều "chế độ" để chọn. Ví dụ giọng `Huy 12`: cắt ở đúng 12.00 s giữa âm thanh, chỉ ~5.5 s là tiếng. |
| Cả hai | 🔶 Ô "Mô tả cách đọc" / marker `{…}` (nếu dùng) gắn `(mô tả)` vào đầu mỗi cụm → mỗi cụm diễn giải mô tả một kiểu. |

### Lỗi 2 — Tốc độ câu sau nhanh/chậm hơn câu trước

| Vị trí | Nguyên nhân |
|---|---|
| Giữa 2 đoạn | ✅ Cùng lý do lỗi 1: VoxCPM **không có tham số tốc độ/độ dài**, độ dài do model tự quyết qua stop token. Mỗi lần sinh ra một nhịp khác. |
| Giữa 2 câu | 🔶 Trôi nhịp trong một lần sinh dài. Câu có nhiều số đọc thành chữ ("một nghìn chín trăm mười lăm") hoặc tên lạ → model thường đọc gấp hơn. |
| Toàn bài | ✅ Pipeline **không đo và không chỉnh** tốc độ từng đoạn. `librosa.time_stretch` chỉ áp *đồng đều* cho cả bài khi người dùng chỉnh thanh tốc độ. |

### Lỗi 3 — Đọc thừa một đoạn "tiếng lạ" (líu lưỡi) giữa 2 câu / 2 đoạn

| Vị trí | Nguyên nhân |
|---|---|
| **Đầu** mỗi cụm (= đầu đoạn) | ✅ Lời thoại mẫu không khớp audio mẫu: kịch bản 43–47 từ nhưng ghi âm/file bị cắt còn 12 s mà vẫn `verified=true`. Model "đọc nốt" phần lời mẫu còn thiếu. |
| **Đầu** mỗi cụm | ✅ `prompt_text + target_text` nối không có dấu cách: `…hấp dẫn`+`xin chào` → token `nx` dính. Xảy ra khi lời mẫu không kết thúc bằng dấu câu (như `Huy 12`). |
| **Đầu** mỗi cụm | 🔶 Đuôi prompt bị cắt sát (40 ms sau âm cuối, `prep_voxcpm_ref(pad=False)`) → chữ đầu tiên dính vào âm cuối của mẫu. |
| **Cuối** mỗi cụm (trước khoảng nghỉ đoạn) | 🔶 Stop token đến muộn: model lấp thời gian thừa bằng âm lí nhí/lảm nhảm. `trim_trailing_silence()` chỉ cắt phần **nhỏ tiếng** (< 8% đỉnh), không cắt được tiếng lảm nhảm to. Giới hạn `max_len = tokens×6+10` rất rộng, và `retry_badcase` chỉ bắt ca dài gấp 6 lần. |
| Ở dấu `.` **giữa** cụm | 🔶 Model tự chèn khoảng nghỉ ở dấu chấm và đôi khi lấp khoảng nghỉ bằng âm vô nghĩa. Không có bước nào kiểm tra nội dung giữa các câu. |
| Quanh **tên riêng / viết tắt** | 🔶 `arthur eddington`, `einstein`, `nobel`, `gps` sau khi hạ chữ thường không còn là tiếng Việt chuẩn, cũng không còn dấu hiệu "viết tắt" → model đọc thành chuỗi âm lai, nghe như "tiếng Thái". Trong câu mẫu: `Ngày nay, GPS…` nằm ngay sau ranh giới câu. |

### Lỗi 4 — Khựng một quãng dài rồi câu sau đọc "dè" (bổ sung 2026-12-05)

Mẫu: `~/Downloads/20261205_110254_Bốn._Khổng_Tử,_người_thầy_bị.mp3` (25.25 s, chưa có văn bản gốc).

Đo năng lượng: các khoảng nghỉ trong bài là 0.1–0.6 s, riêng **11.48 → 13.02 s nghỉ 1.54 s**. So
sánh hai bên quãng nghỉ (pyin + RMS + onset):

| Đoạn | F0 trung vị | Biên độ cao độ (p10–p90) | Nhịp (onset/s tiếng) | Âm lượng |
|---|---|---|---|---|
| 0 – 11.5 s | 186 Hz | 8.9 st | 10.2 | −18.4 dB |
| **13 – 17 s (ngay sau quãng nghỉ)** | **196 Hz (+0.9 st)** | **7.2 st (phẳng hơn)** | **9.4 (chậm hơn ~8%)** | −16.7 dB (to hơn) |
| 17 – 25 s | 182 Hz | 8.0 st | 10.4 | −16.8 dB |

→ Câu ngay sau quãng nghỉ **cao hơn, đều đều hơn, chậm hơn**, đúng với cảm giác "dè"; sau
khoảng 4 s thì giọng trở lại bình thường. Đây là hiện tượng "khởi động nguội": sau một khoảng lặng
dài, model mất ngữ cảnh nhịp trước đó.

Nguyên nhân (cần văn bản gốc để chốt):

| Nếu 11.5 s là… | Nguyên nhân |
|---|---|
| ranh giới **đoạn văn** (xuống dòng) | ✅ `join_voxcpm` chèn 0.5 s, **cộng** khoảng lặng đầu của cụm sau, vốn **không bao giờ bị cắt** (chỉ cắt đuôi, `trim_trailing_silence`) → quãng nghỉ đoạn dài bất thường và không đều. Cụm sau là một lần sinh mới, không có ngữ cảnh → đọc "dè" (giống lỗi 1). |
| giữa **một đoạn** | 🔶 Model tự sinh khoảng lặng dài ở dấu câu. `cap_internal_silence` **chỉ áp cho cụm không có dấu câu**, nên quãng lặng này lọt qua. Sau quãng lặng, model mất đà → "khởi động nguội". |

Ghi chú: ở đầu file có 2 mẩu âm rất ngắn (0.10–0.24 s và 0.60–0.64 s) **trước** chữ đầu tiên
(1.34 s) → nghi là âm lạ đầu cụm (lỗi 3), trùng đúng chữ "Bốn" ở lỗi 5.

#### Chốt với văn bản gốc (2026-12-05)

Văn bản: dòng tiêu đề `4, Khổng Tử, người thầy bị từ chối khắp thiên hạ` (không có dấu kết câu),
một dòng trống, rồi một đoạn 4 câu. (Tên file là `Bốn._Khổng_Tử,…`, tức bản đã gen dùng `Bốn.`;
cả hai đều chuẩn hoá thành `bốn` + dấu, không khác về bản chất.)

Pipeline cắt thành **2 lần sinh**:

| Cụm | Âm tiết | Nội dung | Vị trí ước tính trong audio |
|---|---|---|---|
| 1 (tiêu đề) | 11 | `bốn, khổng tử, người thầy bị từ chối khắp thiên hạ` | 0.1 → 2.7 s |
| — | | nghỉ đoạn | 2.7 → 3.3 s (0.58 s) |
| 2 câu 1 | 13 | `quay ngược xa hơn, … trước công nguyên.` | 3.3 → ~7 s |
| 2 câu 2 | 19 | `khổng tử, tên thật khổng khâu, sinh năm năm trăm năm mươi mốt trước công nguyên ở nước lỗ.` | ~7 → 11.5 s |
| — | | **quãng lặng 1.54 s** | 11.48 → 13.02 s |
| 2 câu 3 | 18 | `cha mất sớm, nhà nghèo, … chăn nuôi gia súc.` | 13.0 → 17.1 s ("dè") |
| — | | nghỉ câu 0.52 s | |
| 2 câu 4 | 31 | `giữa thời xuân thu … phải làm gương.` | 17.7 → 25.2 s |

(Vị trí ước tính bằng cách chia âm tiết theo thời lượng tiếng; tổng 92 âm tiết / 25.2 s. Mốc
11.5 s rơi đúng ranh giới câu 2 → câu 3 với sai số ±2 âm tiết; cần ASR ở Phase 0 để chốt tuyệt đối.)

Kết luận:
- ✅ Quãng 1.54 s nằm **giữa một cụm**, ở dấu chấm sau `ở nước lỗ.` → **model tự sinh** quãng lặng.
  `cap_internal_silence` bỏ qua vì cụm có dấu câu. Các dấu chấm khác trong cùng cụm chỉ nghỉ
  ~0.5 s → độ dài nghỉ do model quyết, rất thất thường.
- ✅ Không phải do bắt chước giọng mẫu: mọi giọng mẫu đã lưu có quãng lặng dài nhất chỉ 0.48–0.76 s.
- 🔶 Câu 2 là câu **dày số nhất** (`sinh năm năm trăm năm mươi mốt`: chữ "năm" lặp 3 lần, hai
  nghĩa "năm" khác nhau). Model hay "ngập ngừng" sau chuỗi lặp âm kiểu này → quãng lặng dài, rồi
  câu sau khởi động nguội (cao hơn ~0.9 st, biên độ phẳng 8.9 → 7.2 st).
- ✅ Tiêu đề (11 âm tiết, không có dấu kết) là **một lần sinh riêng** và là cụm đầu tiên → chữ `bốn`
  là chữ đầu tiên sau prompt. Mẩu âm đầu tiên (0.10–0.24 s, chỉ 0.14 s, nhỏ hơn các âm tiết sau) rất
  có thể chính là `bốn` bị **nuốt / đọc hụt**; ngay sau đó là lặng 0.36 s ở dấu phẩy.
- 🔶 Tiêu đề thiếu dấu kết câu → model không có tín hiệu hạ giọng kết thúc. Tiêu đề và đoạn thân
  sinh riêng nên sắc thái hai phần cũng có thể khác nhau (lỗi 1).

### Lỗi 5 — Đọc sai số, nhất là số ở đầu câu (bổ sung 2026-12-05)

Đã chạy `normalize_vi()` thật trên máy:

| Đầu vào | Văn bản đưa vào model | Đánh giá |
|---|---|---|
| `Bốn. Khổng Tử, người thầy bị` | `bốn. khổng tử, người thầy bị` | đúng |
| `4. Khổng Tử, người thầy bị` | `bốn. khổng tử, người thầy bị` | đúng, **giống hệt** dòng trên |
| `Năm 1915, ông` | `năm một nghìn chín trăm mười lăm, ông` | đúng |
| `50% dân số` | `năm mươi% dân số` | ❌ không đọc "phần trăm" |
| `Ngày 5/12/2026 lúc 11:02` | `ngày năm/mười hai/hai nghìn hai mươi sáu lúc mười một: hai` | ❌ còn `/`, `:`, sai nghĩa |
| `IV. Khổng Tử` | `iv. khổng tử` | ❌ số La Mã thành chữ vô nghĩa |

Hai nguyên nhân **độc lập**:

**5a. Lỗi số ở đầu câu không phải do chuẩn hoá.** ✅ Viết `4.` hay `Bốn.` thì model đều nhận cùng
một chuỗi `bốn.`, đúng như bạn quan sát (viết chữ vẫn lỗi). Lỗi nằm ở **vị trí**:
- Số ở **đầu cụm** = chữ **đầu tiên sau prompt** → chịu cả ba lỗi đầu cụm (lời mẫu không khớp, dính
  token `…tối.bốn`, đuôi prompt cắt sát). Mẫu `Bốn. Khổng Tử…` đúng là chữ đầu bài.
- `Bốn.` là **câu 1 âm tiết** đứng riêng: rất ít âm thanh, rồi một dấu chấm → model dễ nuốt, kéo
  dài, hoặc chèn âm lạ quanh nó. 🔶
- Thanh điệu số (bốn/năm/sáu/bảy/tám/chín) ít ngữ cảnh khi đứng đầu → dễ sai thanh. 🔶

**5c. Vì sao riêng chữ "bốn" hay lỗi (2026-12-05).** Giọng `Dương` (`836ecd97cf024c1f`) đang chạy
**reference thuần**: `ref_text` rỗng nên **không** có prompt ghép → các lỗi ghép prompt (dính token,
lời mẫu lệch) **không** áp dụng ở đây. Nguyên nhân phải nằm ở chính chữ "bốn". Soi tokenizer
VoxCPM2 trên máy:

| Chữ | Token | Ghi chú |
|---|---|---|
| hai / ba / chín | `▁h ai` / `▁ba` / `▁ch ín` | token chữ bình thường |
| năm / sáu / bảy / tám | `▁n ă m` / `▁s á u` / `▁b ả y` / `▁t á m` | mỗi nguyên âm có dấu là 1 token |
| **bốn** | `▁b` `<0xE1>` `<0xBB>` `<0x91>` `n` | **"ố" không có trong từ điển** → tách thành **3 byte thô** |
| bồn (khác "bốn" 1 dấu) | `▁b` `<0xE1>` `<0xBB>` `<0x93>` `n` | chỉ khác **byte cuối** (0x91 vs 0x93) |
| một / mười | cũng tách byte (`ộ`, `ờ`) | nhưng là chữ cực phổ biến |

Các nguyên âm thuộc khối Unicode "Latin Extended Additional" (ố ồ ổ ỗ ộ ớ ờ ở ỡ ợ ấ ầ ẩ ẫ ậ ế ề ể ễ ệ
ứ ừ ử ữ ự…) đều thành 3 byte dùng chung tiền tố `E1 BA/BB`. Dấu thanh và nguyên âm bị **dồn vào
đúng một byte cuối**, nên model dễ đọc nhầm thanh (bốn → bồn/bổn/bộn) hoặc đọc hụt. Chữ "bốn" hội
đủ 3 yếu tố bất lợi:

1. Nguyên âm "ố" bị tách byte (giả thuyết mạnh nhất, cần đo).
2. Phụ âm đầu /b/ là âm tắc: sau khoảng lặng, phần đóng miệng gần như im → dễ bị nuốt khi đứng
   **đầu cụm**. "năm/sáu/hai" mở đầu bằng âm kéo dài (n, s, h) nên ít bị.
3. Trong bài của bạn, "bốn" hay rơi đúng **đầu cụm** (tiêu đề `4, …`, `Chương 4`). Audio Khổng Tử:
   âm đầu tiên chỉ dài **0.14 s**, nhỏ hơn các âm tiết sau → "bốn" bị đọc hụt.

Bench Phase 0 có bộ ca `num_head_*` / `num_mid_*`: 10 số × (đầu cụm, giữa câu) × 3 seed, để tách
yếu tố 1 (lỗi cả ở giữa câu) khỏi yếu tố 2 và 3 (chỉ lỗi ở đầu cụm). Hướng sửa sẽ chọn theo kết
quả: Việt hoá đặc biệt ("bốn" → dạng tách dấu NFD, hoặc "tư" trong ngữ cảnh hợp lệ như "thứ tư",
"hai mươi tư"), từ mồi đầu cụm, hoặc kiểm tra ASR rồi sinh lại.

**5b. ⚠️ ĐÍNH CHÍNH (2026-12-05):** app đang dùng thật chạy từ `~/GiongAI` (venv có `sea_g2p
0.10.0`, cài 2026-11-25). Bản thiếu `sea_g2p` là **bản cài cũ** ở `~/Library/Application
Support/GiongAI`, không phải bản đang chạy. Với sea_g2p, `%`, ngày, số La Mã đều đúng. Còn 2 điểm
nhỏ: `11:02 → mười một, không hai` (nên là "mười một giờ hai phút"), và `Năm 2001,` cuối chuỗi
mất dấu phẩy. Kết luận cũ dưới đây vẫn đúng cho **máy khác** cài trước 2026-11-12:

**5b (cũ). Bộ chuẩn hoá `sea-g2p` KHÔNG được cài trên máy này.** ✅ `venv-voxcpm` thiếu `sea_g2p`;
`engine.log` ghi `thiếu sea_g2p, chỉ đọc số bằng bộ nội bộ`. Nguyên nhân:
- `sea-g2p` được thêm vào lệnh cài ngày 2026-11-12 (commit `8edc91b`), nhưng venv trên máy cài từ
  trước đó (marker `installed-voxcpm.json`, ~2026-10-30).
- `engineVersion` vẫn là `"2"` → app không biết bản cài cũ thiếu gói, không yêu cầu cài lại.
- → **Mọi máy cài VoxCPM2 trước 2026-11-12 đều thiếu sea-g2p**, chỉ còn bộ đọc số nội bộ: không
  xử lý %, ngày tháng, giờ, phân số, số La Mã, đơn vị.

### Điểm chung của cả 5 lỗi

1. **Không có vòng kiểm tra.** Pipeline sinh một lần rồi ghép, không nghe lại xem đúng chữ chưa,
   nhịp có lệch không, có âm lạ không.
2. **Đơn vị sinh quá to** (cả đoạn văn) → không cô lập được lỗi để sinh lại phần hỏng, và nhịp/sắc
   thái trôi trong một lần sinh dài.
3. **Không có liên kết giữa các lần sinh** → mỗi đoạn là một "lần diễn" mới.
4. **Đầu vào chưa sạch:** lời mẫu không khớp audio, tên/viết tắt chưa Việt hoá.

---

## 3. Giải pháp tổng thể

Ý tưởng: chuyển từ **"sinh một lần, ghép, hy vọng"** sang **"sinh từng câu → đo → chấp nhận
hoặc sinh lại → chuẩn hoá → ghép"**, có ngữ cảnh nối giữa các câu.

```
văn bản
  └─ chuẩn hoá + Việt hoá tên/viết tắt (lexicon)                    [Phase 1]
      └─ cắt theo CÂU (≤ ~200 ký tự)                                [Phase 2]
          └─ với mỗi câu i:
               prompt = (câu i-1 đã được chấp nhận) hoặc giọng mẫu    [Phase 2]
               lặp tối đa N lần (seed khác nhau):
                  sinh → ASR + đo nhịp/cao độ/âm lượng → chấm điểm  [Phase 3]
               chọn ứng viên tốt nhất
               cắt đầu/đuôi theo timestamp từ, chuẩn âm lượng, chỉnh nhịp nhẹ  [Phase 4]
          └─ ghép: nghỉ câu / nghỉ đoạn cố định
```

### Phase 0 — Bộ đo và baseline (làm trước tiên, bắt buộc)

Không đo được thì không biết sửa có hiệu quả không.

- Script `engine/bench_voxcpm.py`, chạy độc lập, không cần UI:
  - Input: id giọng cá nhân, file văn bản (dùng ca chuẩn ở mục 1 + 2–3 ca khác: hội thoại, nhiều
    số, nhiều tên riêng), số lần chạy `--runs 10`, các cờ cấu hình (env `GIONGAI_VOXCPM_*`).
  - Gọi thẳng `synthesize()`, lưu wav từng lần.
  - Chấm từng **câu** (cắt theo timestamp ASR):
    - **CER/WER** so với văn bản đã chuẩn hoá (bắt lỗi 3: chữ thừa/thiếu/sai).
    - **Từ thừa ở ranh giới câu/đoạn**: ASR trả chữ không có trong văn bản (đếm riêng).
    - **Tốc độ**: âm tiết / giây tiếng (bỏ khoảng lặng) (lỗi 2).
    - **Cao độ trung vị (F0)** bằng `librosa.pyin`, **độ biến thiên F0**, **RMS dB** (đại diện lỗi
      1; sắc thái khó đo trọn vẹn, nhưng lệch cao độ/âm lượng/độ "hăng" là phần lớn cảm nhận).
  - Báo cáo: % lần chạy sạch hoàn toàn; trung bình/độ lệch giữa các câu; câu nào hay lỗi.
- ASR: **PhoWhisper** (`vinai/PhoWhisper-small` hoặc `-medium`, qua `transformers`, chạy được trên
  MPS/CUDA), có timestamp theo từ. Cài vào `venv-voxcpm` (chỉ phục vụ dev ở phase này).
- Ngưỡng "sạch" ban đầu (tinh chỉnh sau khi có baseline):
  - CER câu ≤ 2% và 0 từ thừa ở ranh giới.
  - Tốc độ mỗi câu trong khoảng ±10% trung vị cả bài.
  - F0 trung vị mỗi câu trong khoảng ±1.5 semitone trung vị cả bài.
- **Đầu ra Phase 0:** con số baseline cho từng loại lỗi, đối chiếu với cảm nhận 20–30%. Ghi vào
  mục 6 của file này.

### Phase 1 — Làm sạch đầu vào (sửa chắc chắn, rủi ro thấp)

1. **Enrollment khớp tuyệt đối** (`web/index.html`)
   - Rút 3 `PV_SCRIPTS` xuống ~25–30 từ (8–10 s), kết thúc bằng dấu chấm, giọng kể trung tính.
   - Chế độ kịch bản: giới hạn ghi 15 s; chạm giới hạn → **không** gửi `ref_text`, báo "đọc chưa
     hết, hãy ghi lại".
   - File tải lên > giới hạn: xoá ô lời thoại, bắt nhập lại cho đúng đoạn đã cắt.
   - (Tuỳ chọn, sau Phase 0 khi đã có ASR) Lúc lưu giọng: ASR đoạn mẫu, so với `ref_text`; lệch
     > 5% → không đánh dấu `verified`.
2. **Ghép prompt sạch** (`engine_server.py`, chỗ `use_refprompt`)
   - `prompt_text` luôn kết thúc bằng dấu câu và một dấu cách (`"… hấp dẫn. "`).
   - Giữ ~0.2 s lặng tự nhiên ở cuối audio prompt (không cắt còn 40 ms, cũng không đệm 0.5 s).
3. **Lexicon tên riêng / viết tắt** (`normalize_vi`)
   - Bảng thay thế **trước** khi hạ chữ thường: `GPS → gi pi ét`, `Einstein → anh xtanh`,
     `Eddington → ét đinh tơn`, `Arthur → a thơ`, `Nobel → nô ben`, …
   - Từ viết hoa toàn bộ 2–5 chữ cái mà không có trong bảng → đánh vần theo bảng chữ cái tiếng Việt.
   - Lưu thành file JSON người dùng sửa được (`voices/lexicon.json`); UI thêm sau.
4. **Giọng mẫu:** khuyến nghị trong UI rằng mẫu tốt là đọc kể trung tính, không nhạc nền, 8–10 s,
   kết thúc trọn câu. Đánh dấu cảnh báo cho các giọng đã lưu bị cắt giữa âm (như `Huy 12`).
5. **Đảm bảo sea-g2p có mặt** (lỗi 5b)
   - Lúc khởi động engine VoxCPM: thử `import sea_g2p`; thiếu → báo trạng thái "thiếu bộ đọc số" và
     tự `uv pip install sea-g2p` (gói nhỏ), hoặc nâng `engineVersion` để UI yêu cầu "Cài lại".
   - Kiểm tra lại toàn bộ đầu ra của sea-g2p với bộ ca số (mục 5c) trước khi tin dùng.
6. **Bộ ca kiểm thử chuẩn hoá số** (test Python, không cần GPU): số đầu câu, năm, %, ngày `d/m/y`,
   giờ `hh:mm`, số thập phân `3,14`, hàng nghìn `1.000`, số La Mã ở tiêu đề (`IV.`), số thứ tự
   (`thứ 2`), khoảng (`3–5`), đơn vị (`km`, `kg`, `°C`). Bổ sung luật còn thiếu vào bộ nội bộ để
   **không phụ thuộc hoàn toàn** vào sea-g2p.
7. **Dòng tiêu đề:** dòng ngắn không có dấu kết (như `4, Khổng Tử, người thầy…`) → tự thêm dấu
   chấm khi đưa vào model, để có ngữ điệu kết câu rõ ràng.
8. **Chữ đầu tiên của bài là số** (`4,` / `Bốn,`): ngoài các sửa ở chỗ ghép prompt, cân nhắc đệm
   một "từ mồi" vô hại ở đầu cụm đầu tiên rồi cắt bỏ theo timestamp ASR (Phase 4). Chỉ thử nếu
   Phase 0 cho thấy chữ đầu bài vẫn hụt sau khi đã sửa Phase 1.2.
9. **Số ở đầu câu / cụm** (lỗi 5a): câu ≤ 2 âm tiết kiểu tiêu đề (`Bốn.`, `IV.`, `Chương 3.`)
   → gộp vào câu sau nhưng giữ một quãng nghỉ ngắn cố định (sinh như một câu, chèn nghỉ ở hậu xử
   lý), thay vì để model tự sinh một câu một chữ.

Kỳ vọng: giảm mạnh lỗi 3 ở **đầu đoạn** và quanh tên riêng. Lỗi 1, 2 gần như không đổi.

### Phase 2 — Sinh theo câu, có ngữ cảnh nối

1. **Cắt theo câu** (thay `coarse_groups(700)` cho VoxCPM): mỗi cụm 1 câu; câu > ~200 ký tự thì cắt
   ở dấu phẩy gần giữa nhất; câu quá ngắn (< ~25 ký tự) thì gộp với câu sau.
2. **Ngữ cảnh nối** (thử A/B bằng Phase 0, giữ cả hai qua cờ `GIONGAI_VOXCPM_CHAIN`):
   - **A — Neo cố định:** mọi câu dùng cùng prompt là giọng mẫu (như hiện nay, nhưng theo câu).
   - **B — Chuỗi:** câu i dùng chế độ `ref_continuation`: `reference` = giọng mẫu (giữ chất giọng),
     `prompt` = audio + chữ của **câu i-1 đã được chấp nhận** (giữ nhịp và sắc thái liền mạch).
     Chỉ lấy 1 câu trước (không cộng dồn), để lỗi không lan xa và prompt không phình. Câu đầu tiên
     dùng giọng mẫu + lời mẫu.
   - B gần với cách gói voxcpm tự gợi ý (`merge_prompt_cache` ghi "to stabilize voice"), nhưng có
     rủi ro **lan lỗi**: câu trước hỏng thì câu sau hỏng theo. Vì vậy B **chỉ an toàn khi có Phase 3
     làm cổng kiểm tra**.
3. **Seed theo job:** `torch.manual_seed(base_seed + i*1000 + attempt)` → tái lập được kết quả để
   debug, và "sinh lại" thực sự là một lần thử khác.
4. **Nghỉ cố định:** câu → 0.25 s, đoạn → 0.5 s (hiện nay trong đoạn là crossfade liền; khi sinh
   theo câu cần khoảng nghỉ thật, cắt lặng thừa của model rồi chèn khoảng nghỉ chuẩn).
5. Cache prompt: `build_prompt_cache` cho giọng mẫu chỉ làm 1 lần mỗi job (gọi thẳng
   `tts_model.build_prompt_cache` / `_generate_with_prompt_cache` thay vì `generate()`), vì sinh
   theo câu sẽ gọi model nhiều lần hơn.

Kỳ vọng: lỗi 1, 2 giữa các đoạn giảm (B), lỗi trôi trong câu dài giảm, và mọi lỗi được cô lập
trong 1 câu, sinh lại được.

### Phase 3 — Kiểm định từng câu & sinh lại

- Sau mỗi câu: ASR (PhoWhisper, timestamp theo từ) và đo tốc độ, F0, RMS.
- Điểm = trọng số (CER, từ thừa, lệch tốc độ, lệch F0, lệch RMS) so với **đích**:
  - Đích tốc độ/F0/RMS = đo từ giọng mẫu (câu đầu tiên) hoặc trung vị các câu đã chấp nhận.
- Đạt ngưỡng → chấp nhận. Không đạt → sinh lại (seed mới), tối đa `N=3` (env
  `GIONGAI_VOXCPM_RETRIES`). Hết lượt → lấy ứng viên điểm tốt nhất và ghi log cảnh báo câu đó.
- Tiến độ UI: `job.total` = số câu; thêm `detail` "Câu 3/4 · thử lại 1".
- Cài đặt: PhoWhisper (~250 MB bản small) tải lần đầu như model chính; thêm vào `doInstall` case
  `voxcpm` (`transformers` đã có sẵn trong venv do voxcpm kéo theo; cần kiểm tra).
- Có thể **tắt** bằng tuỳ chọn "Chế độ chính xác" trong UI (mặc định bật cho giọng cá nhân), vì tốn
  thêm thời gian.

Kỳ vọng: đây là bước biến "~80%" thành "gần tuyệt đối" cho lỗi 3. Với lỗi 1, 2 nó là lưới an toàn
cho các câu lệch quá ngưỡng.

### Phase 4 — Hậu xử lý đồng nhất

1. **Cắt theo timestamp ASR:** bỏ mọi âm **trước từ đầu tiên − 60 ms** và **sau từ cuối cùng +
   120 ms** → xoá triệt để tiếng lảm nhảm đầu/đuôi câu mà `trim_*_silence` (dựa năng lượng) bỏ sót.
2. **Chuẩn âm lượng từng câu** về cùng RMS/LUFS (khác biệt âm lượng là một phần lớn của cảm giác
   "sắc thái khác").
3. **Chỉnh nhịp nhẹ:** câu lệch tốc độ so với đích trong khoảng 5–12% → `time_stretch` về đích
   (giới hạn ±12% để không méo). Lệch > 12% thì do Phase 3 sinh lại.
4. Ghép với khoảng nghỉ cố định (Phase 2.4) + fade 10–20 ms ở mép.
5. **Cắt cả lặng ĐẦU mỗi cụm** (hiện chỉ cắt đuôi) và **giới hạn mọi quãng lặng nội bộ > 0.7 s**
   (kể cả cụm có dấu câu) về quãng nghỉ chuẩn → hết khựng 1.5 s (lỗi 4). Quãng nghỉ đoạn/câu do
   pipeline quyết định, không để model quyết.

---

## 4. Thứ tự triển khai & tiêu chí nghiệm thu

| Bước | Nội dung | File chính | Nghiệm thu (đo bằng Phase 0, 10 lần × 3 ca) |
|---|---|---|---|
| 0 | Bench + baseline | `engine/bench_voxcpm.py` (mới) | Có số liệu baseline từng lỗi |
| 1 | Enrollment, ghép prompt, lexicon | `web/index.html`, `engine_server.py` | Lỗi 3 ở đầu đoạn ≈ 0; không còn âm lạ quanh tên riêng |
| 2 | Sinh theo câu + chuỗi ngữ cảnh + seed | `engine_server.py` | A/B chọn A hoặc B; độ lệch tốc độ/F0 giữa câu giảm ≥ 30% so với baseline |
| 3 | ASR gate + sinh lại | `engine_server.py`, `engine.go` (cài PhoWhisper) | ≥ 98% câu đạt CER ≤ 2%, 0 từ thừa |
| 4 | Cắt theo timestamp, chuẩn âm lượng, chỉnh nhịp | `engine_server.py` | 100% câu trong ±10% tốc độ, ±1.5 st F0 |
| 5 | UI: "Chế độ chính xác", lexicon, cảnh báo giọng mẫu xấu | `web/index.html`, `main.go` | — |

Mỗi bước: thêm test Python với `FakeCloneModel` (không cần GPU) cho phần cắt câu, lexicon, ghép
prompt, cắt theo timestamp; số liệu chất lượng đo bằng bench trên máy thật (Mac MPS).

## 5. Đánh đổi & rủi ro

- **Thời gian gen tăng:** sinh theo câu ≈ thời gian cũ cộng overhead mỗi lần gọi; ASR thêm ~10–20%;
  sinh lại chỉ áp cho câu hỏng. Ước tính tổng ×1.3–2. Cần đo ở Phase 0/3.
- **Sinh theo câu có thể làm ngữ điệu xuyên câu kém tự nhiên hơn** so với sinh cả đoạn → phương án
  B (chuỗi) và Phase 2.4 (nghỉ cố định) để bù. Nếu đo thấy kém hơn, có thể dùng cụm 2 câu.
- **Chuỗi (B) lan lỗi** nếu không có Phase 3 → không bật B khi tắt "Chế độ chính xác".
- **ASR sai trên tên riêng** → so khớp sau khi đã qua lexicon và chuẩn hoá cả hai phía (bỏ dấu
  câu, chữ thường); cho phép sai khác nhỏ ở token tên riêng.
- **F0/RMS chỉ là đại diện của "sắc thái"**, không bắt được hết. Kiểm tra cảm quan vẫn cần ở mỗi
  bước.
- Lexicon Việt hoá tên riêng là **quyết định nội dung** (đọc "anh xtanh" hay "ai xờ tai"), cần
  người dùng duyệt.

## 5a. Trạng thái triển khai

**engine v1.8.5 / web v1.9.20 (2026-12-05)**, chưa có số liệu bench, cần nghe thử trên máy thật:

| Đã làm | Sửa lỗi | Chỗ sửa |
|---|---|---|
| `prompt_join`: lời mẫu luôn kết thúc bằng dấu câu + dấu cách trước khi model ghép với văn bản | 3 (đầu cụm), 5a | `engine_server.py` |
| Chừa 0.2 s lặng ở cuối audio prompt (`GIONGAI_VOXCPM_PROMPT_TAIL`) | 3, 5a | `prep_voxcpm_ref` |
| `close_lines`: dòng tiêu đề không có dấu kết → thêm dấu chấm | 5a | `synthesize` |
| Rút quãng lặng > 0.7 s trong cụm có dấu câu về 0.45 s (`GIONGAI_VOXCPM_MAXPAUSE`) | 4 | `synthesize` |
| Rút lặng ĐẦU mỗi cụm về ≤ 0.12 s, ngưỡng thấp để giữ âm đầu nhỏ | 4 (nghỉ đoạn không đều) | `trim_lead_silence_soft` |
| Tự cài bổ sung `sea-g2p` nếu thiếu; engine thử import lại sau 60 s | 5b | `engine.go::ensureSeaG2P`, `normalize_vi` |
| Kịch bản ghi âm rút còn 25–31 âm tiết (8–10 s) | 2 (điểm 2) | `web/index.html` |
| Chế độ kịch bản **thật sự gửi** lời kịch bản (trước đây `startRec` xoá ô lời thoại nên luôn gửi rỗng); chỉ khi ghi micro; bị ngắt ở 12 s thì chặn lưu | 2, 3 | `web/index.html` |

Chưa làm (chờ bench): sinh theo câu + chuỗi ngữ cảnh (Phase 2), ASR gate (Phase 3), lexicon tên
riêng (cần duyệt cách đọc), xử lý riêng chữ "bốn".

Lưu ý: giọng tạo bằng kịch bản từ bản này sẽ **bật chế độ bám giọng gốc** (reference + prompt).
Nếu nghe kém hơn, tắt bằng `GIONGAI_VOXCPM_REFPROMPT=0` hoặc xoá lời thoại của giọng (Sửa lời thoại).

**engine v1.8.6 (2026-12-05)**, làm theo bench 6.1:

| Đã làm | Sửa lỗi | Chỗ sửa |
|---|---|---|
| Cổng lặng đầu cụm. Nếu cụm thô vào tiếng ngay (lặng đầu < 15 ms, đo theo ngưỡng 3% RMS lớn nhất) thì sinh lại, tối đa 2 lần (`GIONGAI_VOXCPM_ONSET_RETRY`), giữ bản có lặng đầu dài nhất. Chạy thử trên dữ liệu 6.1: bắt 5/8 cụm sai chữ đầu, báo nhầm 1/60; ~10% cụm bị sinh lại | 5 (chữ đầu cụm) | `lead_silence`, `synthesize` |
| Cắt đuôi mềm: giữ âm tắt dần tới 3% đỉnh, tối đa 0.15 s sau điểm hết tiếng rõ, fade-out 30 ms. Thay cho cắt sát ở 8% + 40 ms | chữ cuối cụm gắt/méo | `trim_tail_soft` |
| Bộ đo: quãng lặng đo bằng năng lượng; đệm 0.5 s cho ASR và lọc `unk`/từ ảo ở đuôi; ghi số cụm sinh lại | đo đúng hơn | `bench_voxcpm.py` |

**engine v1.8.7 (2026-12-05)**, Phase 3: nghe lại từng cụm bằng PhoWhisper-small:

| Việc | Chi tiết |
|---|---|
| Tải và nạp | `asr_load`: tải `vinai/PhoWhisper-small` (~970 MB) vào `engine/models/phowhisper-small` lúc khởi động, sau VoxCPM (có thanh tiến độ). Lỗi tải thì chỉ tắt bước nghe lại. Mặc định chỉ bật trên CUDA (`GIONGAI_VOXCPM_ASR=auto/1/0`). |
| Nghe | `asr_words`: đệm 0.5 s, bỏ `unk` và từ nằm trong phần đệm. Giới hạn `max_new_tokens = 4×số âm tiết + 24`, vì không giới hạn thì Whisper lặp trên cụm ngắn, mất 2 phút cho 2.5 s audio. |
| Phân xử | `asr_judge` căn Levenshtein theo âm tiết. Bỏ qua lỗi dính tên ngoại hoặc viết tắt (không khớp mẫu âm tiết tiếng Việt `_VI_SYL`). **Sinh lại** khi: sai hoặc thừa ở chữ đầu; mất 1 trong 2 chữ cuối; ≥ 2 chữ lạ liền nhau chen giữa; hoặc ≥ max(3, 8%) lỗi lẻ. **Cắt** (không sinh lại) khi chỉ thừa chữ sau chữ cuối: `cut_after` tìm quãng lặng ≥ 60 ms trong 0.6 s sau chữ cuối. |
| Sinh lại | `asr_checked`: tối đa `GIONGAI_VOXCPM_ASR_RETRY` = 2 lần, giữ bản có `cost` thấp nhất. Chạy sau cổng lặng đầu. Request có thể tắt bằng `asr_check: false`. |
| Bộ đo | ghi `asr` (phán xử từng lần), `asr_cuts`; cờ `--no-asr-check` để so. Chấm điểm vẫn dùng PhoWhisper-**medium**, khác model dùng trong vòng sinh, nên đánh giá độc lập. |

**engine v1.8.8 (2026-12-05)**, làm theo bench 6.3:

| Đã làm | Lý do | Chỗ sửa |
|---|---|---|
| Đệm 0.3 s lặng **trước** cụm khi đưa cho PhoWhisper-small (trừ lại vào mốc thời gian) | Cụm vào tiếng sát khung đầu làm small hay nghe sai chữ đầu: 22/60 cụm đầu bị báo "đầu sai", có cụm bị báo 3 lần liền dù medium nghe đúng → sinh lại thừa, chậm thêm ~35% | `asr_words` |
| Ghi chữ small nghe được (5 âm tiết đầu + 5 cuối) vào log `asr` | Lần đo sau phân biệt được báo đúng / báo nhầm | `asr_checked` |

**engine v1.8.9 (2026-12-05) — Phase 2: nối ngữ cảnh giữa các cụm**

| Đã làm | Sửa lỗi | Chỗ sửa |
|---|---|---|
| Cụm sau dùng **đoạn cuối cụm trước** (≤ 6 s, `GIONGAI_VOXCPM_CHAIN_SEC`) làm prompt, kèm lời thoại của đoạn đó; giọng mẫu vẫn giữ làm reference. Model đọc tiếp cùng tông/tốc độ thay vì "bắt đầu lại" ở mỗi đoạn | 1, 2 (đổi tông/tốc độ ở ranh giới đoạn) | `chain_tail`, `chain_prompt`, `synthesize` |
| Chỗ cắt: đầu một chữ mà PhoWhisper-small nghe khớp; ưu tiên ngay sau dấu câu và dài ≥ 3 s; cắt ở khung 10 ms nhỏ tiếng nhất trong 0.25 s trước chữ (mốc ASR lệch). Đuôi prompt: cắt mềm + 0.2 s lặng | tránh prompt lệch lời / dính chữ | `chain_tail` |
| Chỉ nối khi cụm trước đã được nghe lại là **sạch** (không thì quay về giọng mẫu, tránh lan lỗi); không nối cụm có mô tả cảm xúc `{…}`; cần ASR (mặc định chỉ máy CUDA). Cụm nối tiếp bỏ cổng lặng đầu (vào tiếng sớm là bình thường), cổng ASR vẫn chạy. Tắt: `GIONGAI_VOXCPM_CHAIN=0` hoặc `chain: false` trong request | an toàn | `synthesize` |
| Bộ đo: bài thật chạy cả **đơn** và **nối tiếp** (`_noi`), thêm bài dài `dai` (Einstein + Khổng Tử, 4 cụm, 3 ranh giới); cột mới: nhảy F0 / tốc độ ở ranh giới đoạn, số cụm nối tiếp. Baseline v1.8.7 (đơn): nhảy F0 Einstein 1.78 st (max 3.10), Khổng Tử 2.73 st (max 6.25, dòng tiêu đề) | đo lỗi 1 trực tiếp | `bench_voxcpm.py` |

**engine v1.8.10 (2026-12-05) — cụm đầu bài cũng nối tiếp**

| Đã làm | Sửa lỗi | Chỗ sửa |
|---|---|---|
| Giọng chưa có lời mẫu tin cậy: PhoWhisper-small nghe giọng mẫu (đã dọn) **một lần** (nhớ theo file + mtime), lấy đoạn cuối ≤ 6 s ở ranh giới chữ làm prompt cho cụm đầu bài và cho cụm đứng sau một cụm lỗi (thay vì vào lạnh). Mẫu nghe ra < 4 âm tiết hoặc < 80% âm tiết tiếng Việt → bỏ, giữ reference thuần. Tắt: `GIONGAI_VOXCPM_HEADPROMPT=0` | 5 (chữ đầu bài: 3/6 lỗi số còn lại ở 6.4 sai cả 3 lần sinh) | `voice_prompt`, `synthesize` |
| Cổng lặng đầu chỉ chạy khi cụm không có prompt (có prompt thì vào tiếng sớm là bình thường; cổng ASR vẫn chạy) | tránh sinh lại thừa | `synthesize` |
| Bộ đo: ca số cũng chạy cả đơn và nối (`_noi`), bảng số tách theo chế độ + dòng tổng | đo trực tiếp lỗi 5 | `bench_voxcpm.py` |

**engine v1.9.0 + web v1.10.0 (2026-12-05) — tạo theo từng đoạn**

| Đã làm | Chỗ sửa |
|---|---|
| Web: mỗi dòng có chữ là **một đoạn audio riêng**, tên `đoạn văn.dòng` (đoạn văn ngăn bằng dòng trống). Cột trái ô nhập: số đoạn, nút nghe, thời lượng, ô tick "ưng". Tạo audio = tạo lần lượt các đoạn **chưa tick**; khoá ô nhập khi đang tạo; file bản cũ của đoạn được tạo lại bị xoá. Sửa chữ một dòng → dòng đó mất audio + tick (file cũ xoá ở lần tạo sau). Áp cho mọi chế độ. Thẻ `{mô tả}`/`[cảm xúc]` được mang sang các dòng sau (chỉ với VoxCPM) | `web/index.html` (parseSegments, runSegments, renderGutter) |
| VoxCPM: mỗi đoạn là một lần sinh riêng; đoạn sau nhận **audio của đoạn ngay trước** (đã tick hoặc vừa tạo) + lời của nó làm prompt. Đoạn trước ≤ 8 s dùng cả đoạn (không cần ASR); dài hơn thì cắt đoạn cuối bằng ASR (chỉ máy CUDA), không có ASR thì nối từ giọng mẫu như cụm đầu | `segment_prompt`, `synthesize`; Go `chain_file`/`chain_text`, `chainPath` |
| File đặt tên `…_doan2.1_…` | Go `startJob` (`label`) |

**engine v1.10.0 + web v1.11.0 (2026-12-06) — group + ghép cả bài**

| Đã làm | Chỗ sửa |
|---|---|
| Group = chữ dòng đầu văn bản (6 từ, như tên file cũ). File lưu vào folder riêng `<group>/1.1_<group>.mp3`…; đổi dòng đầu = group mới, group cũ giữ nguyên (quay lại văn bản cũ thì audio + tick hiện lại) | Go `groupSlug`, `outPath`, `startJob`; web `groupSlug`, `segRefresh` |
| Chèn/xoá dòng làm số đoạn dịch đi → trước khi tạo, đổi tên file cũ cho khớp số mới (`/api/rename`, hai bước qua tên tạm) | Go `/api/rename`; web `runSegments` |
| Ghép cả bài `<group>/all_<group>.mp3` tự động sau mỗi lần tạo: nghỉ 0.5 s giữa dòng, 1 s giữa đoạn văn. Nối frame MP3 (lặng = frame Layer III rỗng) / mẫu PCM WAV, không mã hoá lại | `audio.go` `mergeAudio`, Go `/api/merge` |
| Khoảng lặng đầu đoạn 1.1 (mặc định 2 s, bật/tắt + số giây trong Cài đặt) chèn thẳng vào file 1.1 | `prependSilence`, `ttsRequest.Lead`; web `leadSecs` |
| Web: hàng "ĐOẠN · 📁 Group" trên ô nhập; thanh ▶ Đọc tất cả / ⤓ Tải cả bài dưới ô nhập; Thư viện audio gom theo group (mở ra xem từng đoạn, xoá cả group) | `web/index.html` |

## 5b. Ghi chú môi trường đo (2026-12-05)

- Bench: `engine/bench_voxcpm.py` (`gen` → `score`). Dữ liệu app thật ở `~/GiongAI` (engine, voices).
- Mac M1 Pro 16 GB: gói voxcpm **ép float32 trên MPS** (`voxcpm/model/utils.py::pick_runtime_dtype`,
  vì bf16/fp16 trên MPS gây glitch, có thể ghi đè bằng `VOXCPM_MPS_DTYPE` nhưng không khuyến
  nghị) → tiến trình chiếm **~12 GB** → swap nặng. Chạy thử: **3.2 s audio mất 586 s**. App thật
  trên máy này cũng chậm (11 s audio ≈ 3.4 phút). Máy NVIDIA chạy bf16 (đúng cấu hình đa số người
  dùng Windows) nên nhanh và tiêu biểu hơn để đo.
- ASR: `vinai/PhoWhisper-medium` (~3 GB, cache ở `~/GiongAI/engine/hf`).

## 6. Nhật ký số liệu

### 6.1 Lần đo đầu: engine v1.8.5, giọng Dương, reference, Windows NVIDIA (2026-12-05)

Bộ đo `bench_voxcpm.py`, ASR PhoWhisper-medium, seed 1000+. Có 76 lần sinh, trung bình 41–49 s cho mỗi bài ~25 s audio.

| Ngày | Cấu hình | Ca | % lần sạch (thô) | SER thô | SER nếu bỏ tên ngoại/viết tắt/lỗi ASR | Quãng lặng dài nhất | σ tốc độ giữa câu | σ F0 giữa câu | Gen TB |
|---|---|---|---|---|---|---|---|---|---|
| 05/12 | v1.8.5 | Einstein ×8 | 0% | 8.0% | ~0.3% (2/8 lần nuốt "mươi") | 0.62 s | 5.5% | 0.76 st | 49 s |
| 05/12 | v1.8.5 | Khổng Tử ×8 | 12% | 2.0% | ~0.5–2% (cần nghe "lễ"/"lẽ") | 0.63 s | 5.6% | 1.26 st | 41 s |

**Đọc kết quả**

1. **Lỗi 4 (khựng lâu) đã hết.** Đo lại bằng năng lượng thì quãng lặng dài nhất trong 16 bài là 0.63 s, phần lớn ở 0.25–0.6 s. Lúc trước có quãng ~1.5 s.
2. **Bài Einstein: gần như toàn bộ lỗi chữ đến từ tên ngoại và viết tắt.** Arthur Eddington ra "a-tơ đinh thần", Einstein ra "anh-tai"/"anh sờ tanh", Nobel ra "nô-ben", còn GPS mỗi lần đọc một kiểu ("gờ pê ét", "the best", "vps").
   - Lý do: `normalize_vi` hạ chữ thường, model tự đoán cách đọc nên mỗi lần một khác.
   - "nghìn" ra "ngàn" là do PhoWhisper chuẩn hoá chữ, không tính là lỗi.
   - Phần tiếng Việt thuần chỉ có một lỗi thật: "hai mươi mốt" bị đọc thành "hai mốt", 2/8 lần.
   - → Từ điển phiên âm (Phase 1 mục 3) là việc có lợi nhất cho loại văn bản này.
3. **Bài Khổng Tử: tiếng Việt thuần đã khá sạch.**
   - "lễ" ra "lẽ" 6/8 lần và "còn" ra "con" 3/8 lần. Rất có thể PhoWhisper nghe nhầm, nhưng cần người nghe để xác nhận: file `gen/khongtu/0*.wav`, khoảng giây 20–23.
   - "hạ" ra "hạng" và "gương" ra "gường" đều rơi vào **chữ cuối cụm**, xem mục 5 bên dưới.
4. **Lỗi 1 (sắc thái lệch) xác nhận ở ranh giới cụm/đoạn, chưa thấy giữa các câu trong cùng một cụm.**
   - Einstein: F0 đoạn 2 cao hơn đoạn 1 khoảng 2 nửa cung ở 3/8 lần (#2 168→188 Hz, #3 160→180, #6 159→180).
   - Khổng Tử: dòng tiêu đề (cụm riêng) thấp hơn và nhỏ hơn hẳn thân bài: 135–165 Hz so với ~190 Hz, có lần -26 dB so với -18 dB.
   - Trong cùng một cụm, cao độ và tốc độ khá đều.
   - → Phase 2 (nối ngữ cảnh: lấy cuối cụm trước làm prompt cho cụm sau) đúng hướng. Nhịp đọc σ ≈ 5.5% là chấp nhận được.
5. **Số "bốn" không lỗi riêng: đầu cụm 3/3, giữa câu 3/3.**
   - Lỗi là do **vị trí đầu cụm**, và gặp với mọi chữ. Ở đầu cụm, chữ đầu sai khoảng 8/30 lần (ba, năm×2, sáu, bảy, tám×2, chín). Giữa câu chỉ khoảng 1/30 lần ("bảy" ra "bày").
   - Kiểu lỗi: mất chữ đầu (ba, năm), thêm một âm lạ phía trước ("cao năm", "hà tám"), hoặc méo phụ âm đầu ("háu", "khám", "mổ").
   - **Dấu hiệu nhận biết rõ:** trong 6 cụm thô mà model bắt đầu phát tiếng ngay từ frame đầu (lặng đầu < 0.01 s), có 5 cụm sai chữ đầu. Các cụm có ≥ 0.06 s lặng đầu gần như luôn đúng (sai thật chỉ "tám" #1).
   - → Cách sửa rẻ, không cần ASR: **cổng kiểm tra lặng đầu**. Nếu cụm thô không có lặng đầu ≥ ~30 ms thì sinh lại cụm đó (tối đa 2 lần).
   - Lần trước "bốn" lỗi nhiều có lẽ do bản cũ chưa có `close_lines`, `prompt_join`, cắt lặng đầu, cộng thêm xác suất ~25% ở đầu cụm. Chữ "bốn" không có gì đặc biệt.
6. **Phát hiện mới: chữ cuối cụm bị cắt đuôi.**
   - `trim_trailing_silence` cắt ở ngưỡng 8% đỉnh + 40 ms, nên file kết thúc chỉ 0.01 s sau khung còn tiếng (đo ở ngưỡng 3%).
   - Hệ quả: âm tắt dần của chữ cuối bị xén, nghe gắt. Đây có thể là nguyên nhân "hạ" ra "hạng" và "gương" ra "gường" ở cuối cụm.
   - Cũng vì thế, ở 6 bài số ngắn, Whisper sinh ảo "unk unk…" ở đuôi. Đó là lỗi của ASR chứ không phải model nói thừa; tương tự, `num_mid_mười/02` là Whisper bị lặp.
   - → Hạ ngưỡng còn ~3%, chừa đuôi ~120 ms và fade-out 30 ms.

### 6.2 Đo lại: engine v1.8.6 (cổng lặng đầu + cắt đuôi mềm), cùng seed, phần số 6 lần

| Ca | % sạch | SER | Lặng dài nhất | Cụm sinh lại / lần | σ tốc độ | σ F0 | Gen TB |
|---|---|---|---|---|---|---|---|
| Einstein ×8 | 0% | 7.9% (vẫn do tên ngoại/GPS) | 0.63 s | 0.0 | 5.5% | 0.75 st | 40 s |
| Khổng Tử ×8 | 0% | 6.1% (≈1.6% nếu bỏ #6, #7) | 0.67 s | 0.4 | 7.1% | 1.28 st | 37 s |

1. **Chữ đầu cụm:** dùng cùng seed 0–2, số lần sai giảm từ 8/30 xuống 6/30. Tính cả 60 lần thì sai 11/60 (18%), trước là 27%. Giữa câu: 0/60.
   - Cổng sửa được "ba" #0 và "sáu" #0.
   - "năm" #0 và "tám" #0 chuyển từ thêm âm lạ phía trước ("cao năm", "hà tám") sang đọc sai thanh/vần ("nam", "nắm").
   - Phần lớn lỗi còn lại xảy ra ở cụm có lặng đầu bình thường (retry 0), nên **cổng năng lượng không bắt được**.
2. **Cắt đuôi mềm:** không còn "hạ" ra "hạng" và "gương" ra "gường" ở cuối cụm. Mẫu còn nhỏ, chưa khẳng định chắc.
3. **Lỗi 3 (đọc thừa tiếng lạ) xuất hiện rõ:** Khổng Tử #6 và #7 đọc thêm 2–5 s chữ vô nghĩa sau "làm gương". Do dòng tiêu đề bị sinh lại nên nhiễu ngẫu nhiên của cụm thân bài khác lần đo trước, tức đây vẫn là lỗi ngẫu nhiên khoảng 2/8.
   - **Tỉ lệ thời lượng không phát hiện được:** cụm lỗi có tỉ lệ patch/token 0.475, trong khi cụm sạch nằm trong khoảng 0.40–0.48.
   - Ngưỡng `retry_badcase` của voxcpm là 6.0, nên cơ chế này không bao giờ kích hoạt.
4. Bộ đo: bộ lọc từ ảo ở đuôi đã cắt nhầm chữ cuối "hạ" ở 11 file số, đã sửa (chỉ bỏ từ nằm hẳn trong phần đệm).

**Kết luận:** các lỗi còn lại (chữ đầu cụm và đọc thừa ở cuối cụm) đều là lỗi ngẫu nhiên, không nhận ra được qua năng lượng hay độ dài. Cách chắc chắn là **Phase 3: nghe lại từng cụm bằng ASR rồi sinh lại**. ASR chỉ cần kiểm tra chữ đầu, chữ cuối và việc có thừa chữ sau chữ cuối hay không.

**Hạn chế của bộ đo (cần sửa trước lần đo sau)**
- PhoWhisper trả mốc thời gian **liền nhau** (từ sau bắt đầu đúng lúc từ trước kết thúc). Vì vậy cột "nghỉ trước" luôn ra 0.0 và cột "tiếng lạ" luôn ra 0 trên bài dài: hai chỉ số này **chưa đo được**. Số liệu quãng lặng ở trên được đo lại bằng năng lượng.
  - Cần đổi sang đo quãng lặng bằng năng lượng, và dò tiếng lạ bằng cách căn chỉnh cưỡng bức hoặc ASR riêng từng cụm.
- Cần lọc bỏ ảo giác đuôi của Whisper (chuỗi `unk`, lặp lại) trước khi tính SER.
- Tên ngoại cần ánh xạ phiên âm cả ở phía tham chiếu, để SER phản ánh đúng cách đọc mong muốn.

**Việc tiếp theo, theo thứ tự lợi ích / công sức**
1. Cổng lặng đầu cụm + sinh lại (cho lỗi 5).
2. Sửa cắt đuôi (cho chữ cuối cụm).
3. Từ điển phiên âm tên/viết tắt (cho Einstein); cần người dùng duyệt cách đọc.
4. Phase 2: nối ngữ cảnh giữa các cụm (cho lỗi 1 ở ranh giới đoạn).
5. Sửa bộ đo như trên, rồi đo lại để so sánh.

### 6.3 Đo lại: engine v1.8.7 (nghe lại bằng PhoWhisper-small), cùng seed

| Ca | SER v1.8.6 → v1.8.7 | Lặng dài nhất | Cụm sinh lại / lần | Cắt đuôi / lần | σ tốc độ | σ F0 | Gen TB v1.8.6 → v1.8.7 |
|---|---|---|---|---|---|---|---|
| Einstein ×8 | 7.9% → 8.2% | 0.60 s | 0.2 | 0 | 5.4% | 0.74 st | 40 → 55 s |
| Khổng Tử ×8 | 6.1% → **1.8%** | 0.62 s | 0.6 | 0.2 | 6.5% | 1.39 st | 37 → 49 s |

1. **Chữ đầu cụm (lỗi 5): sai 11/60 → 2/60** ("năm" #0, "chín" #3 đọc thêm "chi"). Giữa câu vẫn ~0 lỗi số.
2. **Đọc thừa tiếng lạ (lỗi 3): Khổng Tử #6, #7** (đúng hai seed bị thừa 2–5 s ở v1.8.6) **đều được cắt đuôi**, bản cuối sạch. Khổng Tử #2 có cụm thân bài sai 7 chữ → được sinh lại.
3. **Lỗi còn lại của Khổng Tử** gần như chỉ là "lễ"→"lẽ" (7/8) và "còn"→"con" (4/8), lặp lại ở mọi seed. Có thể là cách giọng đọc hoặc medium nghe lệch thanh, **cần nghe tai để xác nhận**.
4. **Einstein**: lỗi vẫn gần như toàn bộ là tên ngoại/viết tắt: model đọc kiểu Việt hoá "a-tơ ê-đinh-tơn", "anh-xtanh", "gờ/giê pê ét". Cổng ASR bỏ qua tên ngoại nên không sinh lại. Lỗi thật duy nhất là "hai mươi mốt" → "hai mốt" (2/8); small chỉ coi đây là 1 lỗi lẻ nên bỏ qua.
5. **Báo nhầm của small**: 22/60 cụm đầu (số) bị báo "đầu sai", nhiều hơn hẳn số lỗi thật. Ví dụ "ba" #3 bị báo cả 3 lần nhưng medium nghe đúng. Báo nhầm tập trung ở cụm có lặng đầu ngắn (0–0.07 s). Đây là lý do gen chậm hơn ~35% → v1.8.8 đệm lặng trước khi nghe.
6. **Sắc thái (lỗi 1) chưa đổi**: F0 nhảy 2.3–3.1 st ở ranh giới đoạn (Einstein #2, #3, #6). Dòng tiêu đề Khổng Tử #4 trầm/nhỏ (135 Hz, −26.5 dB). Cần Phase 2 (nối ngữ cảnh giữa các cụm).
7. Lỗi 4 (khựng dài) không còn: lặng dài nhất ≤ 0.62 s.

### 6.4 Đo lại: engine v1.8.9 (Phase 2 nối ngữ cảnh + đệm lặng cho ASR), cùng seed

| Ca | SER | Nhảy F0 ranh giới đoạn TB / max (st) | Nhảy tốc độ ranh giới (%) | Sinh lại / lần | Gen TB |
|---|---|---|---|---|---|
| Einstein đơn → nối | 7.8% → 7.6% | 1.57 / 2.60 → **0.61 / 1.10** | 4.2 → 5.8 | 0.1 → 0.1 | 52 → 52 s |
| Khổng Tử đơn → nối | 1.9% → 1.9% | 2.78 / 6.25 → 2.63 / 4.75 | 20.5 → 18.5 | 0.6 → 0.6 | 50 → 50 s |
| Dài (4 cụm) ×4 đơn → nối | 5.6% → 4.9% | 2.55 / 5.30 → **0.85 / 1.80** | 9.6 → 8.6 | 0.8 → 0.0 | 93 → 94 s |

1. **Lỗi 1 (đổi tông giữa đoạn): nối ngữ cảnh giảm nhảy F0 ở ranh giới đoạn ~60–67%**, không thêm lỗi chữ, không tốn thêm thời gian. Không thấy model đọc lại lời của prompt (không có `ins` ở đầu cụm nối).
2. Khổng Tử gần như không đổi vì ranh giới duy nhất là **dòng tiêu đề → thân bài**: tiêu đề vốn đọc ngữ điệu khác, và là cụm đầu (không có gì để nối).
3. Tốc độ ở ranh giới không đổi rõ (dao động 5–9%, trong mức tự nhiên).
4. **Chữ đầu cụm (số)**: medium chấm đúng 54/60 (v1.8.7: 58/60, dao động mẫu). Small báo "đầu sai" giảm 22 → 13/60 cụm, tổng lượt sinh 80 cho 60 cụm. Chữ small nghe được cho thấy báo đúng là chính: "bà" cho "ba", "nam" cho "năm", "vốn", "mốt".
   - 3/6 lỗi còn lại: **cả 3 lần sinh đều sai** ("năm" ×2, "ba" ×1). Model sai có hệ thống khi chữ đầu là chữ đầu tiên của cả bài (cụm đầu, không có gì để nối).
   - 3/6: small nghe đúng, medium chấm sai ("chín"→"chính"/"chi chín"); chưa rõ bên nào đúng.
5. "lễ"→"lẽ" (≈7/8) và "còn"→"con" lặp ở mọi chế độ. **Người dùng nghe tai: giọng đọc đúng "lễ"** → lỗi của PhoWhisper-medium, bỏ qua.

**Việc tiếp theo:** cụm đầu bài vẫn "vào lạnh" (không có ngữ cảnh). Hướng: cho cụm đầu nối tiếp từ chính giọng mẫu (lời mẫu tự lấy bằng ASR khi giọng chưa có `ref_text`), giống cơ chế đã sửa ranh giới đoạn.

### 6.5 Đo lại: engine v1.8.10 (cụm đầu nối từ đoạn cuối giọng mẫu), 6 lần/bài, cùng seed

Chế độ đơn ra **y hệt** v1.8.9 với cùng seed: sinh là tất định theo seed, nên so đơn ↔ nối là so cặp.

| Ca | SER đơn → nối | Nhảy F0 ranh giới TB / max (st) đơn → nối | Gen TB đơn → nối |
|---|---|---|---|
| Einstein ×6 | 7.8% → 8.9% (chênh do cách đọc tên ngoại) | 1.48 / 2.60 → 0.73 / 1.20 | 47 → 57 s |
| Khổng Tử ×6 | 1.8% → 2.0% | 3.23 / 6.25 → **2.07 / 4.85** | 42 → 41 s |
| Dài ×4 | 5.6% → 6.4% | 2.55 / 5.30 → **0.56 / 1.40** | 93 → 103 s |

- Lỗi chữ thật (bỏ tên ngoại, "nghìn", "lễ") gần như như nhau giữa hai chế độ; chênh SER chủ yếu do biến thể đọc tên ngoại.
- Prompt giọng mẫu lấy được 5.85 s: «…mười năm tại một công ty đóng tàu lớn sau đó nghỉ việc để ra kinh doanh riêng nhưng cuối cùng.». Mẫu kết thúc giữa câu và ASR không có dấu câu, nên chưa chọn được chỗ cắt ở ranh giới câu.
- **Chữ đầu (số), medium chấm: đơn 54/60, nối 53/60.** "ba" tăng 4→5/6, "chín" 4→6/6, nhưng **"năm" giảm 4→1/6** (medium nghe "nam").
  - Ở 3/5 lần "năm" bị chấm sai, small lại nghe là "năm". "năm"/"nam" chỉ khác độ dài nguyên âm, cần nghe tai.
- Giữa câu: nối 60/60, đơn 58/60.
- **Người dùng nghe tai: cả `_noi/01`, `_noi/04`, `num_head_năm/02` đều đọc đúng "năm"** → "năm"→"nam" là lỗi của PhoWhisper-medium (như "lễ"). Bỏ lỗi đó thì chữ đầu: nối ≥ 58/60, đơn ≥ 54/60.
- Kết luận: chế độ nối (1.8.10) tốt hơn ở cả tông ranh giới đoạn lẫn chữ đầu → deploy, web yêu cầu engine 1.8.10.
- Bộ đo: PhoWhisper-medium hay nhầm thanh/độ dài nguyên âm ("lễ/lẽ", "năm/nam", "còn/con", "khổng/không"), nên các lỗi này cần nghe tai trước khi kết luận.

