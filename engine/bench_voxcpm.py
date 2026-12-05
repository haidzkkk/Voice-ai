"""
Bộ đo chất lượng VoxCPM2 + giọng cá nhân (Phase 0, xem VOXCPM-QUALITY.md).

Hai bước, chạy ở hai tiến trình riêng để không giữ cả hai model trong RAM:

  gen   : sinh audio bằng ĐÚNG pipeline của app (engine_server.synthesize), lưu wav
          cả bài + từng cụm thô (trước khi cắt/ghép) + metadata.
  score : nhận dạng lại bằng PhoWhisper (timestamp theo từ), so với văn bản đã chuẩn
          hoá, đo từng câu (tốc độ, cao độ, âm lượng, quãng nghỉ, âm không thành chữ)
          và ghi report.md.

Chạy bằng python của venv-voxcpm (cần voxcpm, sea_g2p, transformers, librosa):

  PY=~/GiongAI/engine/venv-voxcpm/bin/python
  $PY engine/bench_voxcpm.py gen   --voice 836ecd97cf024c1f --suite all --runs 8 --out /tmp/bench
  $PY engine/bench_voxcpm.py score --out /tmp/bench

Chỉ đo, không sửa gì trong engine. Tắt app (engine VoxCPM) trước khi chạy để đủ RAM.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

EINSTEIN = """Năm 1915, ông hoàn thành thuyết tương đối rộng, giải thích trọng lực là sự uốn cong của không gian và thời gian. Năm 1919, đoàn quan sát nhật thực của Arthur Eddington xác nhận ánh sáng bị bẻ cong khi đi gần Mặt Trời, và Einstein trở thành ngôi sao toàn cầu gần như chỉ sau một đêm.
Thú vị là giải Nobel Vật lý năm 1921 trao cho ông không phải vì thuyết tương đối, mà vì công trình về hiệu ứng quang điện. Ngày nay, GPS trên điện thoại của bạn vẫn phải tính đến thuyết tương đối, nếu không vị trí sẽ lệch dần mỗi ngày."""

KHONGTU = """4, Khổng Tử, người thầy bị từ chối khắp thiên hạ

Quay ngược xa hơn, về Trung Quốc thế kỷ 6 trước Công nguyên. Khổng Tử, tên thật Khổng Khâu, sinh năm 551 trước Công nguyên ở nước Lỗ. Cha mất sớm, nhà nghèo, thời trẻ ông từng trông coi kho lương và chăn nuôi gia súc. Giữa thời Xuân Thu loạn lạc, Khổng Tử tin rằng muốn thiên hạ yên ổn thì con người phải sống có nhân, có lễ, còn người cầm quyền phải làm gương."""

NUMBERS = ["Một", "Hai", "Ba", "Bốn", "Năm", "Sáu", "Bảy", "Tám", "Chín", "Mười"]


def suites():
    """Các ca đo. 'main' = bài thật; 'num' = dò lỗi số ở đầu cụm so với giữa câu."""
    # 'dai' = cả hai bài liền nhau: 4 cụm, 3 ranh giới đoạn → đo tông giữ được qua nhiều cụm.
    main = {"einstein": EINSTEIN, "khongtu": KHONGTU, "dai": EINSTEIN + "\n" + KHONGTU}
    num = {}
    for w in NUMBERS:
        k = w.lower()
        num[f"num_head_{k}"] = f"{w}, Khổng Tử, người thầy bị từ chối khắp thiên hạ"
        num[f"num_mid_{k}"] = f"Đây là chương {k} trong câu chuyện về Khổng Tử, người thầy bị từ chối khắp thiên hạ."
    return {"main": main, "num": num, "all": {**main, **num}}


# ------------------------------------------------------------------ gen ----

def setup_env(engine_dir):
    """Giống childEnv() bên Go: cache HF trong thư mục engine, MPS fallback."""
    os.environ.setdefault("HF_HOME", str(Path(engine_dir) / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTHONUTF8", "1")


def cmd_gen(a):
    setup_env(a.engine_dir)
    import numpy as np
    import soundfile as sf
    import torch
    import engine_server as E

    E.ARGS = argparse.Namespace(model="voxcpm", data=a.engine_dir, voices_dir=a.voices_dir,
                                force_cpu=False, token="", port=0, no_watch=True)
    E.VOXCPM_ASR = "0" if a.no_asr_check else E.VOXCPM_ASR
    t0 = time.time()
    E.load_model()
    if E.STATE["state"] != "ready":
        sys.exit("Không nạp được VoxCPM: " + E.STATE.get("error", ""))
    print(f"[bench] model ready sau {time.time() - t0:.0f}s, device={E.STATE['device']}, "
          f"nghe lại: {'bật' if E.ASR['pipe'] is not None else 'tắt ' + E.ASR['error'][:80]}", flush=True)

    # Ghi lại từng cụm thô mà model trả về (trước trim/ghép) để soi lỗi đầu/cuối cụm.
    chunks = []
    real_synth = E.MODEL.synth

    def spy(text, *args, **kw):
        wav = real_synth(text, *args, **kw)
        chunks.append((text, np.asarray(wav, dtype=np.float32).reshape(-1)))
        return wav
    E.MODEL.synth = spy

    out = Path(a.out)
    cases = suites()[a.suite]
    if a.only:
        cases = {k: v for k, v in cases.items() if re.search(a.only, k)}
    # Mỗi ca chạy hai chế độ: đơn (mỗi cụm chỉ nghe giọng mẫu) và nối tiếp (tên ca thêm "_noi":
    # cụm đầu nối từ đoạn cuối giọng mẫu, cụm sau nối từ đoạn cuối cụm trước — Phase 2).
    chains = {"off": [False], "on": [True], "both": [False, True]}[a.chain]
    todo = []
    for ch in chains:
        for c in cases:
            n_runs = a.long_runs if c == "dai" else a.runs if c in suites()["main"] else a.num_runs
            todo += [(c + ("_noi" if ch else ""), c, r, ch) for r in range(n_runs)]
    print(f"[bench] {len(todo)} lần sinh ({len(cases)} ca)", flush=True)
    for n, (case, src, run, ch) in enumerate(todo, 1):
        d = out / "gen" / case
        wav_path = d / f"{run:02d}.wav"
        if wav_path.exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        seed = a.seed + run
        torch.manual_seed(seed)
        chunks.clear()
        req = {"text": cases[src], "custom_id": a.voice, "vox_mode": a.mode, "format": "wav", "chain": ch}
        t = time.time()
        job = {"done": 0, "total": 0, "cancel": False}
        data, ext = E.synthesize(req, job)
        dt = time.time() - t
        wav_path.write_bytes(data)
        sr = E.MODEL.sample_rate
        meta = {"case": case, "run": run, "seed": seed, "voice": a.voice, "mode": a.mode,
                "text": cases[src], "chain_on": ch, "gen_seconds": round(dt, 1), "sr": sr, "chunks": [],
                "retries": len(chunks) - job["total"],   # cụm sinh lại (cổng lặng đầu + nghe lại)
                "asr": job.get("asr", []),                # phán xử của PhoWhisper-small từng lần
                "asr_cuts": sum(1 for x in job.get("asr", []) if x.get("cut")),
                "chain": job.get("chain", []),             # đoạn cuối cụm trước dùng làm prompt
                "head_prompt": job.get("head_prompt")}     # đoạn cuối giọng mẫu cho cụm đầu
        for i, (ctext, cw) in enumerate(chunks):
            sf.write(str(d / f"{run:02d}_chunk{i}.wav"), cw, sr)
            meta["chunks"].append({"text": ctext, "seconds": round(len(cw) / sr, 2)})
        (d / f"{run:02d}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        audio_s = sf.info(str(wav_path)).duration
        extra = f", sinh lại {meta['retries']} cụm" if meta["retries"] else ""
        print(f"[bench] {n}/{len(todo)} {case} #{run} seed={seed}: {audio_s:.1f}s audio trong {dt:.0f}s{extra}", flush=True)
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


# ---------------------------------------------------------------- score ----

PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def sylls(text):
    return [s for s in PUNCT.sub(" ", text.lower()).split() if s]


def ref_units(E, text):
    """Văn bản tham chiếu → danh sách âm tiết, mỗi âm tiết kèm (cụm, câu) chứa nó.
    Dùng đúng chuẩn hoá của engine (space_after_punct + desc_spans + normalize_vi)."""
    units = []
    for ci, (part, _kind, _d) in enumerate(E.desc_spans(E.space_after_punct(text), "")):
        norm = E.normalize_vi(part)
        for si, sent in enumerate(s for s in re.split(r"(?<=[.!?…])\s+", norm) if s.strip()):
            for w in sylls(sent):
                units.append({"w": w, "chunk": ci, "sent": f"{ci}.{si}", "sent_text": sent})
    return units


def hyp_units(E, words):
    """Từ ASR (có timestamp) → âm tiết đã chuẩn hoá. Một 'từ' ASR như '1915' nở ra
    nhiều âm tiết; chia đều khoảng thời gian của nó."""
    out = []
    for w in words:
        text = (w.get("text") or "").strip()
        ts = w.get("timestamp") or (None, None)
        s, e = ts[0], ts[1]
        if not text or s is None:
            continue
        e = e if e is not None else s + 0.2
        ss = sylls(E.normalize_vi(text)) or sylls(text)
        step = (e - s) / max(1, len(ss))
        for i, x in enumerate(ss):
            out.append({"w": x, "s": s + i * step, "e": s + (i + 1) * step})
    return out


def align(ref, hyp):
    """Levenshtein theo âm tiết, trả danh sách (op, ref_idx, hyp_idx)."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0 if ref[i - 1] == hyp[j - 1] else 1
            D[i][j] = min(D[i - 1][j - 1] + c, D[i - 1][j] + 1, D[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return ops[::-1]


def activity(wav, sr, win=0.02):
    import numpy as np
    n = int(sr * win)
    f = wav[: len(wav) // n * n].reshape(-1, n)
    rms = np.sqrt((f * f).mean(1))
    return rms > max(0.01, rms.max() * 0.08), n


def silences(wav, sr, min_dur=0.25):
    """Các quãng lặng giữa tiếng ≥ min_dur giây (khung 10 ms, ngưỡng 3% RMS lớn nhất)."""
    import numpy as np
    win = int(sr * 0.01)
    f = wav[: len(wav) // win * win].reshape(-1, win)
    rms = np.sqrt(np.convolve((f * f).mean(1), [0.5, 0.5], "same"))
    act = rms > max(0.003, rms.max() * 0.03)
    out, run, seen = [], 0, False
    for i, a in enumerate(act):
        if a:
            if seen and run * 0.01 >= min_dur:
                out.append({"t": round((i - run) * 0.01, 2), "dur": round(run * 0.01, 2)})
            seen, run = True, 0
        else:
            run += 1
    return out


def prosody(wav, sr):
    import librosa
    import numpy as np
    if len(wav) < sr * 0.3:
        return {}
    f0, vf, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=sr, frame_length=1024)
    f = f0[vf] if vf is not None else []
    rms = librosa.feature.rms(y=wav)[0]
    act = rms > rms.max() * 0.08
    r = {"rms_db": float(20 * np.log10(rms[act].mean() + 1e-9))}
    if len(f) > 5:
        p10, p50, p90 = np.percentile(f, [10, 50, 90])
        r.update(f0=float(p50), f0_range_st=float(12 * np.log2(p90 / p10)))
    return r


def score_file(E, asr, wav_path, meta):
    import librosa
    import numpy as np
    import soundfile as sf
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    w16 = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    dur = len(w16) / 16000
    # Đệm 0.5 s lặng: file kết thúc sát chữ cuối làm Whisper bịa "unk unk…"/lặp câu ở đuôi.
    padded = np.concatenate([w16, np.zeros(8000, dtype=np.float32)])
    res = asr({"raw": padded, "sampling_rate": 16000}, return_timestamps="word",
              generate_kwargs={"language": "vi", "task": "transcribe"}, **({"chunk_length_s": 30} if dur > 28 else {}))
    ref = ref_units(E, meta["text"])
    words = [w for w in res.get("chunks") or []
             if (w.get("text") or "").strip(" .").lower() != "unk"
             and (w.get("timestamp") or (0,))[0] is not None and w["timestamp"][0] < dur]   # bỏ từ nằm hẳn trong phần đệm
    hyp = hyp_units(E, words)
    ops = align([u["w"] for u in ref], [u["w"] for u in hyp])

    errors, n_err = [], 0
    for op, ri, hi in ops:
        if ri is not None:
            ref[ri]["op"] = op
        if op == "ok":
            ref[ri]["s"], ref[ri]["e"] = hyp[hi]["s"], hyp[hi]["e"]
            continue
        n_err += 1
        ctx_i = ri if ri is not None else next((r for o, r, h in ops if r is not None and h is not None and h >= hi), len(ref) - 1)
        ctx = " ".join(u["w"] for u in ref[max(0, ctx_i - 3): ctx_i + 3])
        errors.append({"op": op, "ref": ref[ri]["w"] if ri is not None else "",
                       "hyp": hyp[hi]["w"] if hi is not None else "",
                       "t": round(hyp[hi]["s"], 2) if hi is not None else None, "ctx": ctx})
        if op == "sub":
            ref[ri]["s"], ref[ri]["e"] = hyp[hi]["s"], hyp[hi]["e"]

    # Từng câu: thời điểm đầu/cuối lấy từ các âm tiết đã khớp.
    sents = []
    for key in dict.fromkeys(u["sent"] for u in ref):
        us = [u for u in ref if u["sent"] == key]
        timed = [u for u in us if "s" in u]
        item = {"sent": key, "text": us[0]["sent_text"], "syll": len(us)}
        if len(timed) >= max(2, len(us) // 2):
            s, e = timed[0]["s"], timed[-1]["e"]
            item.update(start=round(s, 2), end=round(e, 2))
            seg = w16[int(s * 16000): int(e * 16000)]
            act, _ = activity(seg, 16000) if len(seg) > 1600 else (None, None)
            speech_s = float(act.mean() * len(seg) / 16000) if act is not None else e - s
            item["rate"] = round(len(us) / max(0.3, e - s), 2)           # âm tiết / giây (kể cả nghỉ ngắn trong câu)
            item["rate_speech"] = round(len(us) / max(0.3, speech_s), 2)  # âm tiết / giây tiếng
            item.update({k: round(v, 2) for k, v in prosody(seg, 16000).items()})
        sents.append(item)
    # Quãng lặng đo bằng NĂNG LƯỢNG (timestamp từ của Whisper liền nhau, không thấy
    # khoảng nghỉ). Tiếng lạ/lí nhí thì hiện thành lỗi `ins` trong căn chỉnh ở trên.
    gaps = silences(w16, 16000)
    for a_, b_ in zip(sents, sents[1:]):
        if "end" in a_ and "start" in b_:
            lo, hi = a_["end"] - 0.3, b_["start"] + 0.3
            b_["pause_before"] = max([g["dur"] for g in gaps if lo <= g["t"] <= hi] or [0.0])

    first = ref[0]
    return {"file": str(wav_path), "case": meta["case"], "run": meta["run"], "seed": meta["seed"],
            "asr": res.get("text", "").strip(), "ref_syll": len(ref), "errors": errors,
            "ser": round(n_err / max(1, len(ref)), 4), "sentences": sents, "gaps": gaps,
            "max_gap": max([g["dur"] for g in gaps] or [0.0]), "retries": meta.get("retries", 0),
            "asr_cuts": meta.get("asr_cuts", 0), "chain": meta.get("chain", []), "head_prompt": meta.get("head_prompt"),
            "first_word": {"ref": first["w"], "ok": first.get("op") == "ok",
                           "dur": round(first["e"] - first["s"], 2) if "s" in first else None},
            "duration": round(len(wav) / sr, 2), "gen_seconds": meta.get("gen_seconds")}


def load_asr(model_id):
    import torch
    from transformers import pipeline, GenerationConfig
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    asr = pipeline("automatic-speech-recognition", model=model_id, device=dev, torch_dtype=torch.float32)
    gc = asr.model.generation_config
    if not getattr(gc, "alignment_heads", None):
        # PhoWhisper fine-tune từ Whisper cùng cỡ nhưng thiếu alignment_heads (cần cho
        # timestamp theo từ) → mượn của bản Whisper gốc cùng kiến trúc.
        base = "openai/whisper-" + model_id.rsplit("-", 1)[-1]
        gc.alignment_heads = GenerationConfig.from_pretrained(base).alignment_heads
        print(f"[bench] mượn alignment_heads từ {base}", flush=True)
    return asr


def cmd_score(a):
    setup_env(a.engine_dir)
    import engine_server as E
    E.ARGS = argparse.Namespace(model="voxcpm", data=a.engine_dir, voices_dir=a.voices_dir)
    out = Path(a.out)
    asr = load_asr(a.asr)
    results = []
    for meta_path in sorted((out / "gen").glob("*/[0-9][0-9].json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cache = meta_path.with_suffix(".score.json")
        if cache.exists() and not a.rescore:
            results.append(json.loads(cache.read_text(encoding="utf-8")))
            continue
        r = score_file(E, asr, meta_path.with_suffix(".wav"), meta)
        cache.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        results.append(r)
        print(f"[bench] {r['case']} #{r['run']}: SER {r['ser']:.1%}, lỗi {len(r['errors'])}, lặng dài nhất {r['max_gap']}s", flush=True)
    report = build_report(results, a)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)


def is_clean(r):
    long_pause = any(s.get("pause_before", 0) > 0.9 for s in r["sentences"])
    return not r["errors"] and r.get("max_gap", 0) <= 0.9 and not long_pause


def build_report(results, a):
    import numpy as np
    L = [f"# Bench VoxCPM2 — {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"ASR: `{a.asr}`. SER = tỉ lệ lỗi theo âm tiết (thay/thiếu/thừa). 'Sạch' = SER 0, không "
         "quãng lặng > 0.9 s (đo bằng năng lượng). Tiếng lạ/lí nhí hiện thành lỗi `ins`.", ""]
    main = [r for r in results if not r["case"].startswith("num_")]
    if main:
        L += ["## Bài thật", "",
              "| Ca | Lần | % sạch | SER TB | Lỗi chữ / lần | Lặng dài nhất (s) | Cụm sinh lại / lần | Cắt đuôi thừa / lần | σ tốc độ giữa câu (%) | σ F0 giữa câu (st) | Nhảy F0 ranh giới đoạn TB / lớn nhất (st) | Nhảy tốc độ ranh giới đoạn TB (%) | Cụm nối tiếp / lần | Gen TB (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for case in dict.fromkeys(r["case"] for r in main):
            rs = [r for r in main if r["case"] == case]
            cv, f0sd, jumps, rjumps = [], [], [], []
            for r in rs:
                ss = [x for x in r["sentences"] if "f0" in x and "rate_speech" in x]
                for p0, p1 in zip(ss, ss[1:]):   # câu cuối đoạn trước → câu đầu đoạn sau
                    if p0["sent"].split(".")[0] != p1["sent"].split(".")[0]:
                        jumps.append(abs(12 * np.log2(p1["f0"] / p0["f0"])))
                        rjumps.append(abs(p1["rate_speech"] / p0["rate_speech"] - 1) * 100)
                rates = [s["rate_speech"] for s in r["sentences"] if "rate_speech" in s]
                f0s = [s["f0"] for s in r["sentences"] if "f0" in s]
                if len(rates) > 1:
                    cv.append(np.std(rates) / np.mean(rates) * 100)
                if len(f0s) > 1:
                    f0sd.append(np.std(12 * np.log2(np.array(f0s) / np.median(f0s))))
            L.append(f"| {case} | {len(rs)} | {np.mean([is_clean(r) for r in rs]):.0%} | {np.mean([r['ser'] for r in rs]):.1%} | "
                     f"{np.mean([len(r['errors']) for r in rs]):.1f} | {max(r.get('max_gap', 0) for r in rs):.2f} | "
                     f"{np.mean([r.get('retries', 0) for r in rs]):.1f} | {np.mean([r.get('asr_cuts', 0) for r in rs]):.1f} | "
                     f"{np.mean(cv) if cv else float('nan'):.1f} | {np.mean(f0sd) if f0sd else float('nan'):.2f} | "
                     f"{np.mean(jumps) if jumps else float('nan'):.2f} / {max(jumps) if jumps else float('nan'):.2f} | "
                     f"{np.mean(rjumps) if rjumps else float('nan'):.1f} | "
                     f"{np.mean([sum(1 for c in r.get('chain', []) if c.get('sec')) for r in rs]):.1f} | "
                     f"{np.mean([r['gen_seconds'] or 0 for r in rs]):.0f} |")
        L += ["", "### Chi tiết từng lần", ""]
        for r in main:
            L.append(f"**{r['case']} #{r['run']}** (seed {r['seed']}, {r['duration']}s) — SER {r['ser']:.1%}"
                     f", lặng dài nhất {r.get('max_gap', '?')}s, sinh lại {r.get('retries', 0)} cụm, cắt đuôi {r.get('asr_cuts', 0)}")
            for s in r["sentences"]:
                L.append(f"- câu {s['sent']}: {s.get('start', '?')}→{s.get('end', '?')}s, nghỉ trước {s.get('pause_before', '-')}s, "
                         f"{s.get('rate_speech', '?')} âm tiết/s, F0 {s.get('f0', '?')}Hz, biên độ {s.get('f0_range_st', '?')}st, {s.get('rms_db', '?')}dB")
            if r.get("head_prompt"):
                L.append(f"  - 🔗 cụm 1: nối {r['head_prompt']['sec']}s cuối giọng mẫu «{r['head_prompt']['text']}»")
            for c in r.get("chain", []):
                L.append(f"  - 🔗 cụm {c['from'] + 1}→{c['from'] + 2}: " + (f"nối {c['sec']}s «{c['text']}»" if c.get("sec") else "không nối (cụm trước chưa sạch / không có chỗ cắt)"))
            for e in r["errors"]:
                L.append(f"  - ❌ {e['op']} `{e['ref']}`→`{e['hyp']}` @{e['t']}s · …{e['ctx']}…")
            for g in r.get("gaps", []):
                if g["dur"] > 0.9:
                    L.append(f"  - ⚠️ lặng dài @{g['t']}s ({g['dur']}s)")
            L.append("")
    num = [r for r in results if r["case"].startswith("num_")]
    if num:
        L += ["## Dò số ở đầu cụm vs giữa câu", "",
              "| Số | Chế độ | Đầu cụm: đúng | Đầu cụm: độ dài chữ đầu (s) | Giữa câu: đúng | Lỗi đầu cụm thường gặp | Gen TB (s) |",
              "|---|---|---|---|---|---|---|"]
        tot = {}
        for w in NUMBERS:
            k = w.lower()
            for sfx, label in (("", "đơn"), ("_noi", "nối")):
                head = [r for r in num if r["case"] == f"num_head_{k}{sfx}"]
                mid = [r for r in num if r["case"] == f"num_mid_{k}{sfx}"]
                if not head and not mid:
                    continue
                hit_h = [r["first_word"]["ok"] for r in head]
                hit_m = [not any(e["ref"] == k for e in r["errors"]) for r in mid]
                t = tot.setdefault(label, [0, 0, 0, 0])
                t[0] += sum(hit_h); t[1] += len(head); t[2] += sum(hit_m); t[3] += len(mid)
                durs = [r["first_word"]["dur"] for r in head if r["first_word"]["dur"]]
                errs = [f"{e['op']}:{e['ref']}→{e['hyp']}" for r in head for e in r["errors"][:2]]
                gen = np.mean([r["gen_seconds"] or 0 for r in head]) if head else float("nan")
                L.append(f"| {k} | {label} | {sum(hit_h)}/{len(head)} | {np.median(durs) if durs else '-'} | "
                         f"{sum(hit_m)}/{len(mid)} | {', '.join(errs[:4])} | {gen:.1f} |")
        for label, t in tot.items():
            L.append(f"| **tổng** | {label} | **{t[0]}/{t[1]}** | | **{t[2]}/{t[3]}** | | |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    home = Path.home() / "GiongAI"
    for name in ("gen", "score"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--engine-dir", default=str(home / "engine"))
        p.add_argument("--voices-dir", default=str(home / "voices"))
    g = sub.choices["gen"]
    g.add_argument("--voice", required=True)
    g.add_argument("--mode", default="reference", choices=["reference", "continuation", "ref_continuation"])
    g.add_argument("--suite", default="all", choices=["main", "num", "all"])
    g.add_argument("--only", help="regex lọc tên ca")
    g.add_argument("--runs", type=int, default=8, help="số lần cho mỗi bài thật")
    g.add_argument("--num-runs", type=int, default=3, help="số lần cho mỗi ca dò số")
    g.add_argument("--seed", type=int, default=1000)
    g.add_argument("--no-asr-check", action="store_true", help="tắt bước nghe lại PhoWhisper-small (để so)")
    g.add_argument("--chain", default="both", choices=["off", "on", "both"], help="nối ngữ cảnh giữa các cụm (Phase 2)")
    g.add_argument("--long-runs", type=int, default=4, help="số lần cho bài dài 'dai'")
    s = sub.choices["score"]
    s.add_argument("--asr", default="vinai/PhoWhisper-medium")
    s.add_argument("--rescore", action="store_true")
    a = ap.parse_args()
    (cmd_gen if a.cmd == "gen" else cmd_score)(a)


if __name__ == "__main__":
    main()
