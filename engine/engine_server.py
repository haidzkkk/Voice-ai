"""
Engine giọng AI trên máy cho Giọng AI.

Một tiến trình cho mỗi mô hình (--model):
  vieneu : VieNeu-TTS v3 Turbo — 25 giọng có sẵn + nhân bản giọng (nhanh)
  voxcpm : VoxCPM2 (OpenBMB) — clone giọng đa ngữ (reference/continuation)

Được app chính khởi chạy; tự thoát khi app chính đóng (stdin bị đóng).
Chỉ lắng nghe trên 127.0.0.1 và yêu cầu token.
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def add_runtime_dll_dirs():
    """Cho Windows tìm msvcp140.dll do gói msvc-runtime chép vào venv.

    Python không tìm DLL phụ thuộc trong thư mục venv, nên thiếu bước này thì
    onnxruntime/PyTorch vẫn báo "DLL load failed" trên máy chưa cài VC++
    Redistributable. Phải chạy trước mọi import thư viện C++ (kể cả numpy).
    """
    if os.name != "nt":
        return []
    handles = []
    for d in (sys.prefix, os.path.join(sys.prefix, "Scripts")):
        if os.path.isfile(os.path.join(d, "msvcp140.dll")):
            try:
                handles.append(os.add_dll_directory(d))
            except OSError:
                pass
    return handles


DLL_DIRS = add_runtime_dll_dirs()  # giữ tham chiếu: handle bị thu hồi thì thư mục bị gỡ

import numpy as np

ARGS = None
STATE = {"state": "loading", "error": "", "backend": "", "device": "", "detail": "Đang khởi động…"}
MODEL = None
MODEL_LOCK = threading.Lock()
JOBS = {}  # job id -> {"done", "total", "cancel"}
META = {}  # preset name -> metadata (gender, region, style, description, featured)

REGION_ORDER = {"Bắc": 0, "Trung": 1, "Nam": 2}
FAKE = bool(os.environ.get("GIONGAI_FAKE_ENGINE"))
LEGACY_REF_TEXT = "Xin chào, đây là giọng nói của tôi. Hôm nay trời rất đẹp, tôi muốn kể cho bạn nghe một câu chuyện thú vị về quê hương mình."
# Khoảng lặng (giây) chèn giữa các cụm theo loại ngắt: cuối đoạn văn, cuối câu.
GAP = {"para": 0.45, "sent": 0.2}
# Số bước khử nhiễu của VoxCPM (mặc định gói = 10). Chỉnh qua GIONGAI_VOXCPM_STEPS
# nếu muốn thử cao hơn (vd 16–24, sạch hơn nhưng chậm hơn).
VOXCPM_TIMESTEPS = max(4, int(os.environ.get("GIONGAI_VOXCPM_STEPS") or 10))
# Hệ số guidance của VoxCPM (mặc định gói = 2.0). Chỉnh qua GIONGAI_VOXCPM_CFG.
VOXCPM_CFG = float(os.environ.get("GIONGAI_VOXCPM_CFG") or 2.0)
# Câu dài KHÔNG dấu: model hay tự chèn nhịp nghỉ giữa câu. Khoảng lặng GIỮA đoạn
# dài hơn VOXCPM_MAXGAP (giây) bị rút xuống VOXCPM_GAP_KEEP để đọc liền mạch. Chỉ
# áp cho cụm không có dấu câu (xem synthesize). Chỉnh qua GIONGAI_VOXCPM_MAXGAP;
# đặt 0 để tắt.
VOXCPM_MAXGAP = max(0.0, float(os.environ.get("GIONGAI_VOXCPM_MAXGAP") or 0.30))
VOXCPM_GAP_KEEP = 0.10
# Cụm CÓ dấu câu: model đôi khi tự sinh quãng lặng rất dài ở dấu chấm (đo được 1.5 s)
# rồi đọc câu sau "dè" (khởi động nguội). Mọi quãng lặng giữa cụm dài hơn
# VOXCPM_MAXPAUSE bị rút về VOXCPM_PAUSE_KEEP (≈ nghỉ hết câu). Ngắt ở dấu phẩy
# (ngắn hơn ngưỡng) giữ nguyên. Chỉnh qua GIONGAI_VOXCPM_MAXPAUSE; đặt 0 để tắt.
VOXCPM_MAXPAUSE = max(0.0, float(os.environ.get("GIONGAI_VOXCPM_MAXPAUSE") or 0.7))
VOXCPM_PAUSE_KEEP = 0.45
# Lặng ĐẦU mỗi cụm sinh ra (trước khi vào tiếng) không đều → quãng nghỉ giữa đoạn lúc
# ngắn lúc dài. Rút về tối đa VOXCPM_LEAD_KEEP giây; dùng ngưỡng thấp để không cắt
# phải âm đầu nhỏ tiếng (vd chữ "bốn" mở đầu bằng âm tắc /b/).
VOXCPM_LEAD_KEEP = 0.12
# Cụm mà model phát tiếng ngay từ khung đầu (không có chút lặng nào) hay méo/mất chữ
# đầu ("ba"→mất, "sáu"→"háu", "cao năm"): bench 05/12 cổng này bắt 5/8 cụm sai chữ đầu,
# báo nhầm 1/60. Lặng đầu < VOXCPM_ONSET_MIN giây → sinh lại cụm, tối đa
# VOXCPM_ONSET_RETRY lần (GIONGAI_VOXCPM_ONSET_RETRY=0 để tắt).
VOXCPM_ONSET_MIN = 0.015
VOXCPM_ONSET_RETRY = max(0, int(os.environ.get("GIONGAI_VOXCPM_ONSET_RETRY") or 2))
# Đuôi cụm: giữ phần âm tắt dần của chữ cuối (tới 3% đỉnh) nhưng tối đa
# VOXCPM_TAIL_KEEP giây sau điểm hết tiếng rõ, rồi fade-out — cắt sát quá làm chữ cuối
# gắt/méo ("hạ"→"hạng"), để dài thì lọt hơi thở lí nhí model lấp cuối.
VOXCPM_TAIL_KEEP = 0.15
# Nghe lại từng cụm bằng PhoWhisper-small (~1 GB, tải lúc khởi động lần đầu) rồi cắt chữ
# thừa ở đuôi / sinh lại cụm sai chữ đầu, có chuỗi tiếng lạ, mất chữ cuối (lỗi ngẫu nhiên
# không nhận ra được bằng năng lượng hay độ dài — VOXCPM-QUALITY.md 6.2). Mặc định chỉ bật
# trên GPU NVIDIA (trên Mac nghe lại cụm 20 s mất ~20 s); GIONGAI_VOXCPM_ASR=1 bật mọi nơi,
# =0 tắt hẳn. Số lần sinh lại tối đa mỗi cụm: GIONGAI_VOXCPM_ASR_RETRY.
VOXCPM_ASR = (os.environ.get("GIONGAI_VOXCPM_ASR") or "auto").strip().lower()
VOXCPM_ASR_RETRY = max(0, int(os.environ.get("GIONGAI_VOXCPM_ASR_RETRY") or 2))
# Phase 2 — nối ngữ cảnh: cụm sau lấy vài giây cuối của cụm trước (đã được nghe lại là
# sạch) làm prompt, để giữ tông/tốc độ qua ranh giới đoạn thay vì "bắt đầu lại" từ giọng
# mẫu. Cần ASR để biết chữ của đoạn cuối đó. GIONGAI_VOXCPM_CHAIN=0 để tắt.
VOXCPM_CHAIN = (os.environ.get("GIONGAI_VOXCPM_CHAIN") or "1") != "0"
VOXCPM_CHAIN_SEC = max(1.5, float(os.environ.get("GIONGAI_VOXCPM_CHAIN_SEC") or 6.0))
# Cụm đầu bài không có gì để nối → nối từ đoạn cuối giọng mẫu, lời lấy bằng ASR (khi giọng
# chưa có lời mẫu tin cậy). GIONGAI_VOXCPM_HEADPROMPT=0 để tắt.
VOXCPM_HEADPROMPT = (os.environ.get("GIONGAI_VOXCPM_HEADPROMPT") or "1") != "0"
# Khoảng NGHỈ (giây) chèn giữa hai ĐOẠN VĂN (ranh giới "para", tức người dùng
# tách bằng dòng trống) khi VoxCPM nối các đoạn — để nghỉ như hết đoạn thay vì
# đọc dính liền. Trong cùng một đoạn vẫn nối liền mạch (crossfade). Chỉnh qua
# GIONGAI_VOXCPM_PARAGAP; đặt 0 để nối liền như cũ.
VOXCPM_PARA_GAP = max(0.0, float(os.environ.get("GIONGAI_VOXCPM_PARAGAP") or 0.5))
# Các chế độ clone của VoxCPM2 (xem build_prompt_cache của gói voxcpm):
#   reference        : chỉ dùng giọng mẫu (ref_audio tokens) — không "nối tiếp",
#                      hết lỗi thừa/sai ở đầu đoạn; không cần lời thoại mẫu.
#   continuation     : đọc nối tiếp từ 1 audio đoạn trước + lời thoại của nó.
#   ref_continuation : giọng mẫu + nối tiếp từ audio đoạn trước.
VOXCPM_MODES = {"reference", "continuation", "ref_continuation"}


def log(*a):
    print("[engine]", *a, flush=True)


# ------------------------------------------------------------ chuẩn hóa ----

_NORM = None
_NORM_RETRY_AT = 0.0   # lần thử import sea_g2p kế tiếp (khi đang thiếu)

_VI_ONES = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
# Bậc mỗi 3 chữ số. Đủ cho năm/giá tiền thông thường (tới ~999 triệu tỷ).
_VI_SCALE = ["", " nghìn", " triệu", " tỷ", " nghìn tỷ", " triệu tỷ", " tỷ tỷ"]


def _vi_read_group(n, full):
    """Đọc một nhóm 3 chữ số (0..999). full=True = nhóm KHÔNG phải nhóm cao nhất
    (có bậc nghìn/triệu phía trước) → vẫn chèn 'lẻ' khi hàng trăm=0, hàng chục=0 (vd
    2001→'hai nghìn lẻ một'). KHÔNG đọc 'không trăm' (nghe lủng củng, model hay líu):
    2024→'hai nghìn hai mươi bốn', 2010→'hai nghìn mười'."""
    tram, rem = divmod(n, 100)
    chuc, donvi = divmod(rem, 10)
    parts = []
    if tram:                                   # bỏ 'không trăm' khi hàng trăm = 0
        parts.append(_VI_ONES[tram] + " trăm")
    if chuc == 0:
        if donvi:
            if tram or full:                   # có bậc trước → 'lẻ' (vd ...nghìn lẻ một)
                parts.append("lẻ")
            parts.append(_VI_ONES[donvi])
    elif chuc == 1:
        parts.append("mười")
        if donvi == 5:
            parts.append("lăm")
        elif donvi:
            parts.append(_VI_ONES[donvi])
    else:
        parts.append(_VI_ONES[chuc] + " mươi")
        if donvi == 1:
            parts.append("mốt")
        elif donvi == 5:
            parts.append("lăm")
        elif donvi:
            parts.append(_VI_ONES[donvi])
    return " ".join(parts)


def _vi_read_int(num):
    """Đọc số nguyên không âm thành chữ tiếng Việt."""
    if num == 0:
        return "không"
    groups = []
    while num > 0:
        num, g = divmod(num, 1000)
        groups.append(g)
    out = []
    for i in range(len(groups) - 1, -1, -1):
        if groups[i] == 0:
            continue
        scale = _VI_SCALE[i] if i < len(_VI_SCALE) else ""
        out.append(_vi_read_group(groups[i], full=(i != len(groups) - 1)) + scale)
    return " ".join(out)


def read_numbers_vi(text):
    """Đổi các cụm chữ SỐ thành chữ tiếng Việt (vd '1975'→'một nghìn chín trăm bảy
    mươi lăm', '1.000.000'→'một triệu', '3,14'→'ba phẩy một bốn'). Dùng khi không có
    sea_g2p để VoxCPM khỏi đọc ríu/sai chữ số. '.' = ngăn hàng nghìn, ',' = thập phân."""
    def repl(m):
        tok = m.group(0)
        intp, _, decp = tok.partition(",")
        intp = intp.replace(".", "")
        if not intp.isdigit():
            return tok
        words = _vi_read_int(int(intp))
        decp = re.sub(r"\D", "", decp)
        if decp:
            words += " phẩy " + " ".join(_VI_ONES[int(c)] for c in decp)
        return words

    return re.sub(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?", repl, text)


def normalize_vi(text):
    """Đọc số, ngày giờ, ký hiệu thành chữ; trả về chữ thường (cho VoxCPM).
    Ưu tiên sea_g2p; nếu thiếu thì vẫn đọc được SỐ bằng bộ đọc số nội bộ."""
    global _NORM, _NORM_RETRY_AT
    if _NORM is False and time.time() >= _NORM_RETRY_AT:
        _NORM = None   # app có thể vừa cài bổ sung sea-g2p (xem ensureSeaG2P bên Go) → thử lại
    if _NORM is None:
        try:
            from sea_g2p import Normalizer
            _NORM = Normalizer(lang="vi")
        except Exception as e:
            log("thiếu sea_g2p, chỉ đọc số bằng bộ nội bộ:", e)
            _NORM = False
            _NORM_RETRY_AT = time.time() + 60
    out = text
    if _NORM:
        try:
            out = re.sub(r"</?en>", "", _NORM.normalize(text))
        except Exception as e:
            log("không chuẩn hóa được văn bản:", e)
            out = text
    out = read_numbers_vi(out).lower()   # đọc số còn sót (vd khi thiếu sea_g2p)
    return re.sub(r"\s+", " ", out).strip()


# ------------------------------------------------------------- mô hình -----

def needs_fp32():
    """Card GTX 16xx / đời cũ hay lỗi khi chạy fp16/bf16 → dùng fp32 cho chắc."""
    if os.environ.get("GIONGAI_FP32"):
        return True
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        return "GTX 16" in name or (major, minor) < (7, 0) or "MX" in name
    except Exception:
        return False


def pick_torch_device():
    import torch
    if torch.cuda.is_available():
        return "cuda", "GPU " + torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "Apple GPU"
    return "cpu", "CPU"


class FakeModel:
    """Mô hình giả để kiểm thử (GIONGAI_FAKE_ENGINE=1): sinh sóng sin."""
    sample_rate = 48000

    def list_preset_voices(self):
        return [(n, n) for n in META]

    def infer(self, text, voice=None, **kw):
        if isinstance(voice, str) and voice not in META:
            raise ValueError(f"Voice '{voice}' not found")
        n = int(self.sample_rate * max(0.3, len(text) * 0.06))
        t = np.arange(n) / self.sample_rate
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def encode_reference(self, path, denoise=True):
        import soundfile as sf
        wav, sr = sf.read(str(path))
        if len(wav) < sr:
            raise ValueError("clip quá ngắn")
        rng = np.random.default_rng(len(wav))
        return rng.standard_normal(192).astype(np.float32), rng.integers(0, 1000, size=(8, 50))


class VieNeuModel:
    def __init__(self, inner):
        self.m = inner
        self.sample_rate = inner.sample_rate

    def synth(self, text, voice):
        return self.m.infer(text, voice=voice)


class FakeCloneModel:
    """Giả lập VoxCPM để kiểm thử (interface synth giống VoxCPMModel)."""
    sample_rate = 24000

    def synth(self, text, voice_wav, mode="reference", prompt_wav=None, prompt_text=None, speed=1.0):
        import soundfile as sf
        sf.info(prompt_wav if mode == "continuation" else voice_wav)  # kiểm tra file đọc được
        n = int(self.sample_rate * max(0.3, len(text) * 0.06) / max(speed, 0.1))
        t = np.arange(n) / self.sample_rate
        return (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)


def download_model_file(repo, filename, **options):
    """Tải file mô hình, báo tiến độ byte thật (kể cả resume) qua /health.

    Mạng ở VN hay nghẽn giữa chừng khi tải file lớn từ huggingface.co, khiến tiến
    trình đứng im vô hạn. Hàm này làm cho việc tải không bao giờ treo:
    - Timeout đọc socket (Go đặt HF_HUB_DOWNLOAD_TIMEOUT) biến tình trạng nghẽn
      thành lỗi thay vì treo; hàm bắt lỗi đó và thử lại, tiếp tục từ chỗ dở.
    - Nếu máy chủ chính vẫn nghẽn, tự chuyển sang mirror HuggingFace để tải nốt.
    - Nếu phần đã tải phình vượt dung lượng thật (resume hỏng, server gửi lại từ
      đầu), xoá file .incomplete và tải lại sạch thay vì phình mãi tới vài chục GB.
    - Hết lượt thử thì ném lỗi rõ ràng để UI hiện nút "Thử lại" (tải tiếp từ chỗ dở).
    """
    import inspect
    import os
    import time
    import huggingface_hub
    from huggingface_hub import file_download, hf_hub_download, try_to_load_from_cache
    from tqdm.auto import tqdm

    _log = globals().get("log") or (lambda *a, **k: None)

    label = "/".join(filter(None, [options.get("subfolder"), filename]))
    if not options.get("force_download"):
        cached = try_to_load_from_cache(repo, label, cache_dir=options.get("cache_dir"),
                                        revision=options.get("revision"), repo_type=options.get("repo_type"))
        if isinstance(cached, str) and Path(cached).is_file():
            STATE.pop("download", None)
            STATE["detail"] = "Đang nạp file đã lưu trên máy: " + label
            return cached
    STATE["download"] = {"repo": repo, "file": label, "done": 0, "total": 0, "status": "downloading"}

    class _TooBig(Exception):
        """Đã nhận nhiều hơn dung lượng thật -> file .incomplete hỏng, cần tải lại sạch."""

    class DownloadProgress(tqdm):
        def __init__(self, *a, **kw):
            kw.pop("name", None)  # HF's tqdm adds this argument.
            kw["disable"] = False
            super().__init__(*a, **kw)
            self.publish()

        def display(self, *a, **kw):
            pass

        def publish(self):
            STATE["download"] = {
                "repo": repo, "file": label, "done": int(self.n),
                "total": int(self.total or 0), "status": "downloading"
            }

        def update(self, n=1):
            result = super().update(n)
            # Server bỏ qua Range và gửi lại từ đầu -> file dở sẽ phình mãi. Cắt sớm.
            if self.total and self.n > self.total * 1.05:
                raise _TooBig()
            self.publish()
            return result

    def fatal_errors():
        # Những lỗi không phải do mạng: thử lại cũng vô ích, phải ném ngay để nơi
        # gọi xử lý (ví dụ VieNeu bỏ qua metadata thiếu nhờ EntryNotFoundError).
        names = ("EntryNotFoundError", "RepositoryNotFoundError",
                 "RevisionNotFoundError", "GatedRepoError")
        out = []
        for modname in ("huggingface_hub.errors", "huggingface_hub.utils"):
            try:
                mod = __import__(modname, fromlist=["x"])
            except Exception:
                continue
            for n in names:
                cls = getattr(mod, n, None)
                if isinstance(cls, type) and cls not in out:
                    out.append(cls)
        return tuple(out)

    def set_endpoint(url):
        saved = [("env", os.environ.get("HF_ENDPOINT"))]
        try:
            os.environ["HF_ENDPOINT"] = url
        except Exception:
            pass
        for mod in (huggingface_hub, file_download, getattr(huggingface_hub, "constants", None)):
            try:
                if mod is not None and hasattr(mod, "ENDPOINT"):
                    saved.append((mod, mod.ENDPOINT))
                    mod.ENDPOINT = url
            except Exception:
                pass
        return saved

    def restore_endpoint(saved):
        for target, val in saved:
            try:
                if target == "env":
                    if val is None:
                        os.environ.pop("HF_ENDPOINT", None)
                    else:
                        os.environ["HF_ENDPOINT"] = val
                else:
                    target.ENDPOINT = val
            except Exception:
                pass

    def clear_incomplete():
        try:
            import glob
            from huggingface_hub.constants import HF_HUB_CACHE
            cache = options.get("cache_dir") or HF_HUB_CACHE
            try:
                from huggingface_hub.file_download import repo_folder_name
                folder = repo_folder_name(repo_id=repo, repo_type=options.get("repo_type") or "model")
            except Exception:
                folder = "models--" + repo.replace("/", "--")
            for p in glob.glob(os.path.join(cache, folder, "blobs", "*.incomplete")):
                try:
                    os.remove(p)
                except OSError:
                    pass
        except Exception:
            pass

    sig = inspect.signature(hf_hub_download)
    use_tqdm = "tqdm_class" in sig.parameters
    supports_endpoint = "endpoint" in sig.parameters

    def attempt(endpoint):
        kw = dict(options)
        patched = None
        if endpoint:
            if supports_endpoint:
                kw["endpoint"] = endpoint
            else:
                patched = set_endpoint(endpoint)
        try:
            if use_tqdm:
                return hf_hub_download(repo, filename, tqdm_class=DownloadProgress, **kw)
            # huggingface_hub <1.0 không có tham số tqdm_class.
            original = file_download.tqdm
            file_download.tqdm = DownloadProgress
            try:
                return hf_hub_download(repo, filename, **kw)
            finally:
                file_download.tqdm = original
        finally:
            if patched is not None:
                restore_endpoint(patched)

    # Thử CDN chính thức trước (ít lần để chuyển mirror sớm khi nghẽn), rồi mirror.
    mirror = os.environ.get("GIONGAI_HF_MIRROR", "https://hf-mirror.com").strip()
    plan = [(None, "máy chủ chính", 2)]
    if mirror and mirror != "-":
        plan.append((mirror, "mirror " + mirror, 4))

    fatal = fatal_errors()
    last = None
    for endpoint, where, tries in plan:
        for i in range(tries):
            try:
                path = attempt(endpoint)
                size = Path(path).stat().st_size
                STATE["download"] = {"repo": repo, "file": label, "done": size,
                                     "total": size, "status": "complete"}
                return path
            except fatal:
                STATE.pop("download", None)
                raise
            except _TooBig:
                _log("Tải", label, "bị gửi lặp lại ở", where, "- xoá file dở, tải lại sạch")
                clear_incomplete()
                last = RuntimeError("tải lại từ đầu vì file dở bị hỏng")
            except Exception as e:
                last = e
                _log("Tải", label, "lỗi ở", where, "-", type(e).__name__,
                     (str(e) or "")[:200], "- thử lại")
                time.sleep(min(20, 3 * (i + 1)))
            d = STATE.get("download") or {}
            STATE["download"] = {"repo": repo, "file": label,
                                 "done": int(d.get("done", 0)), "total": int(d.get("total", 0)),
                                 "status": "downloading"}

    STATE.pop("download", None)
    if isinstance(last, BaseException):
        raise last
    raise RuntimeError("Không tải được " + label)


def materialize_model_file(source):
    """Keep ONNX graphs and external data together as real files, not HF symlinks."""
    import hashlib
    import shutil
    import tempfile

    source = Path(source)
    # The snapshot parent identifies both repository revision and subfolder.
    key = hashlib.sha256(str(source.parent).encode()).hexdigest()[:16]
    directory = Path(ARGS.data) / "models" / "vieneu" / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.name
    if target.is_file() and not target.is_symlink() and os.path.samefile(source, target):
        return target
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".model-")
    os.close(fd)
    try:
        os.unlink(temporary)
        try:
            os.link(source.resolve(), temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def fetch_onnx_artifacts(repo, files, subfolder):
    """Used by VieNeu for both its backbone and audio codec artifacts."""
    from huggingface_hub.errors import EntryNotFoundError

    directory = None
    for filename in files:
        STATE["detail"] = "Đang tải mô hình VieNeu: " + filename
        try:
            source = download_model_file(repo, filename, subfolder=subfolder or None)
        except EntryNotFoundError:
            if filename.endswith(".json") and filename != "config.json":
                continue  # Only optional metadata may be absent.
            raise
        target = materialize_model_file(source)
        if directory is not None and target.parent != directory:
            raise RuntimeError("Phiên bản mô hình thay đổi trong lúc tải. Hãy bấm Thử lại.")
        directory = target.parent
    STATE["detail"] = "Đã tải xong file mô hình. Đang nạp VieNeu…"
    return directory


def create_vieneu_model(options):
    from vieneu import Vieneu
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

    original = OnnxV3LiteEngine._fetch
    OnnxV3LiteEngine._fetch = staticmethod(fetch_onnx_artifacts)
    try:
        return Vieneu(**options)
    finally:
        OnnxV3LiteEngine._fetch = staticmethod(original)


class _TooBigDirect(Exception):
    """Tải trực tiếp nhận quá dung lượng thật -> file dở bị hỏng, phải tải lại sạch."""


def _cleanup_hf_cache(repo):
    """Dọn cache HuggingFace cũ của repo (file .incomplete phình tới vài chục GB)."""
    import glob
    import shutil
    try:
        home = os.environ.get("HF_HOME")
        if not home:
            return
        folder = "models--" + repo.replace("/", "--")
        for base in (os.path.join(home, "hub"), home):
            path = os.path.join(base, folder)
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


def hf_download_direct(repo, filename, dest, label=None, optional=False):
    """Tải thẳng file lớn từ HuggingFace, tự chủ hoàn toàn để KHÔNG BAO GIỜ treo.

    hf_hub_download của HuggingFace có vòng thử-lại nội bộ: mạng ở VN hay nghẽn khi
    tải file lớn, và khi máy chủ trả NGUYÊN file (HTTP 200) thay vì phần còn thiếu
    (206) thì nó GHI NỐI vào file dở -> file phình mãi (đã thấy 24-33 GB cho model
    chỉ ~5,4 GB) rồi đứng im. Mình không chỉnh được vòng đó, nên tải thẳng bằng
    urllib: timeout đọc (nghẽn -> lỗi thay vì treo), resume ĐÚNG (ghi đè khi server
    trả 200), chặn phình theo dung lượng thật, thử lại có giới hạn, tự chuyển mirror.
    """
    import time
    import urllib.error
    import urllib.request

    label = label or filename
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    _log = globals().get("log") or (lambda *a, **k: None)

    mirror = os.environ.get("GIONGAI_HF_MIRROR", "https://hf-mirror.com").strip()
    bases = ["https://huggingface.co"]
    if mirror and mirror != "-" and mirror not in bases:
        bases.append(mirror)
    urls = [(b, b.rstrip("/") + "/" + repo + "/resolve/main/" + filename) for b in bases]

    def open_url(url, start):
        req = urllib.request.Request(url, headers={
            "User-Agent": "GiongAI", "Accept-Encoding": "identity"})
        if start:
            req.add_header("Range", "bytes=%d-" % start)
        return urllib.request.urlopen(req, timeout=30)

    def publish(done, total, status="downloading"):
        STATE["download"] = {"repo": repo, "file": label, "done": int(done),
                             "total": int(total or 0), "status": status}

    def probe_size():
        for _b, url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "GiongAI"})
                req.add_header("Range", "bytes=0-0")
                with urllib.request.urlopen(req, timeout=20) as r:
                    cr = r.getheader("Content-Range")
                    if cr and "/" in cr:
                        tail = cr.rsplit("/", 1)[1].strip()
                        if tail.isdigit():
                            return int(tail)
                    cl = r.getheader("Content-Length")
                    if cl and cl.isdigit() and getattr(r, "status", 200) == 200:
                        return int(cl)
            except Exception:
                continue
        return 0

    expected = probe_size()
    if dest.is_file() and expected and dest.stat().st_size == expected:
        publish(expected, expected, "complete")
        return str(dest)
    # Dọn cache HuggingFace cũ (file .incomplete phình) để lấy lại dung lượng trước khi tải.
    _cleanup_hf_cache(repo)
    publish(part.stat().st_size if part.exists() else 0, expected)

    last = None
    for base, url in urls:
        official = base.startswith("https://huggingface.co")
        where = "máy chủ chính" if official else "mirror " + base
        for attempt in range(2 if official else 5):
            try:
                have = part.stat().st_size if part.exists() else 0
                if expected and have > expected:  # file dở hỏng -> làm lại sạch
                    part.unlink()
                    have = 0
                if expected and have == expected:
                    os.replace(part, dest)
                    publish(expected, expected, "complete")
                    _cleanup_hf_cache(repo)
                    return str(dest)
                with open_url(url, have) as r:
                    resumed = getattr(r, "status", 200) == 206 and have > 0
                    start = have if resumed else 0
                    total = expected
                    cr = r.getheader("Content-Range")
                    if cr and "/" in cr and cr.rsplit("/", 1)[1].strip().isdigit():
                        total = int(cr.rsplit("/", 1)[1].strip())
                    elif not total:
                        cl = r.getheader("Content-Length")
                        if cl and cl.isdigit():
                            total = start + int(cl)
                    done = start
                    with open(part, "r+b" if (resumed and part.exists()) else "wb") as f:
                        f.seek(start)
                        publish(done, total)
                        while True:
                            buf = r.read(1 << 20)
                            if not buf:
                                break
                            f.write(buf)
                            done += len(buf)
                            publish(done, total)
                            cap = total or expected
                            if cap and done > cap * 1.02:  # server gửi quá -> cắt
                                raise _TooBigDirect()
                size = part.stat().st_size
                if expected and size < expected:
                    raise IOError("tải thiếu %d/%d byte" % (size, expected))
                os.replace(part, dest)
                publish(size, size, "complete")
                _cleanup_hf_cache(repo)
                return str(dest)
            except urllib.error.HTTPError as e:
                # 404 = file không có trong kho: thử lại hay đổi mirror đều vô ích.
                if e.code == 404:
                    STATE.pop("download", None)
                    if optional:
                        return None
                    raise FileNotFoundError(label + " không có trên kho (404)")
                last = e
                _log("Tải", label, "lỗi ở", where, "-", type(e).__name__,
                     (str(e) or "")[:200], "- thử lại")
                time.sleep(min(20, 3 * (attempt + 1)))
            except _TooBigDirect:
                _log("Tải", label, "bị gửi lặp lại ở", where, "- xoá file dở, tải lại sạch")
                try:
                    part.unlink()
                except OSError:
                    pass
                last = RuntimeError("tải lại từ đầu vì file dở bị hỏng")
            except Exception as e:
                last = e
                _log("Tải", label, "lỗi ở", where, "-", type(e).__name__,
                     (str(e) or "")[:200], "- thử lại")
                time.sleep(min(20, 3 * (attempt + 1)))

    STATE.pop("download", None)
    if isinstance(last, BaseException):
        raise last
    raise RuntimeError("Không tải được " + label)


VOXCPM_FILES = ["config.json", "model.safetensors", "audiovae.pth", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json", "tokenization_voxcpm2.py"]


def voxcpm_snapshot(repo):
    """Tải VoxCPM2 (~5 GB) vào MỘT thư mục phẳng (file thật, không symlink/cache).

    from_pretrained mặc định gọi snapshot_download của HF: (1) KHÔNG chống-treo,
    mạng VN hay đứng im khi tải file 4,5 GB; (2) trên Windows không bật chế độ nhà
    phát triển, symlink trong cache hỏng khiến file lắp ráp sai -> đọc nhầm sang
    model V1 (tìm pytorch_model.bin). Ở đây tải thẳng từng file có timeout + thử
    lại vào local_dir (file thật), kiểm tra đúng VoxCPM2, rồi nạp từ thư mục đó."""
    from huggingface_hub import hf_hub_download, list_repo_files, file_download
    import inspect
    from tqdm.auto import tqdm as _tqdm
    dest = Path(ARGS.data) / "models" / "voxcpm"
    dest.mkdir(parents=True, exist_ok=True)
    # Tải nhanh hơn: bật hf_transfer (tải đa luồng của HF) nếu đã cài. Chỉ bật khi
    # import được, vì bật env mà thiếu gói thì huggingface_hub sẽ báo lỗi.
    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    except Exception:
        pass
    # Chỉ tải những file CẦN để gen (config/tokenizer/model/vae/code); bỏ ảnh, audio
    # mẫu, demo... trong repo -> lần đầu tải nhẹ và nhanh hơn.
    def _needed(name):
        base = name.rsplit("/", 1)[-1].lower()
        if base in {".gitattributes", "readme.md"}:
            return False
        if base.endswith((".json", ".txt", ".py", ".model", ".pth", ".safetensors")):
            return True
        return any(k in base for k in ("tokeniz", "audiovae", "config", "vocab", "merges", "special"))
    try:
        files = [f for f in list_repo_files(repo) if _needed(f)]
        if not files:
            files = list(VOXCPM_FILES)
    except Exception as e:
        log("VoxCPM: không liệt kê được file repo, dùng danh sách mặc định:", e)
        files = list(VOXCPM_FILES)
    # Báo tiến độ BYTE thật ra popup (qua STATE["download"] -> /health) để người
    # dùng thấy đang tải đến đâu/xong chưa, thay vì popup đứng im ở file 5GB.
    # (Giống VieNeu; hf_transfer vẫn gọi lại .update() vào tqdm này.)
    cur = {"file": "", "i": 0}
    total_files = 0

    class _VoxDL(_tqdm):
        def __init__(self, *a, **kw):
            kw.pop("name", None)
            kw["disable"] = False
            super().__init__(*a, **kw)
            self._pub()

        def display(self, *a, **kw):
            pass

        def _pub(self):
            STATE["download"] = {"repo": repo, "file": cur["file"],
                                 "index": cur["i"], "count": total_files,
                                 "done": int(self.n), "total": int(self.total or 0),
                                 "status": "downloading"}

        def update(self, n=1):
            r = super().update(n)
            self._pub()
            return r

    use_tqdm = "tqdm_class" in inspect.signature(hf_hub_download).parameters
    # CDN chính trước; nghẽn thì chuyển mirror (mạng VN thường nhanh hơn qua mirror).
    mirror = os.environ.get("GIONGAI_HF_MIRROR", "https://hf-mirror.com").strip()
    total_files = len(files)
    for i, name in enumerate(files):
        cur["file"], cur["i"] = name, i + 1
        STATE["detail"] = f"Đang tải model VoxCPM2 ({i + 1}/{len(files)} file, chỉ lần đầu)…"
        last = None
        for attempt in range(6):
            try:
                if attempt >= 2 and mirror and mirror != "-":
                    os.environ["HF_ENDPOINT"] = mirror  # đổi sang mirror khi CDN chính nghẽn
                if use_tqdm:
                    hf_hub_download(repo_id=repo, filename=name, local_dir=str(dest), tqdm_class=_VoxDL)
                else:  # huggingface_hub <1.0: không có tham số tqdm_class
                    original = file_download.tqdm
                    file_download.tqdm = _VoxDL
                    try:
                        hf_hub_download(repo_id=repo, filename=name, local_dir=str(dest))
                    finally:
                        file_download.tqdm = original
                last = None
                break
            except Exception as e:  # timeout/nghẽn mạng -> thử lại, tiếp tục từ chỗ dở
                last = e
                log(f"VoxCPM: tải {name} lỗi (thử lại {attempt + 1}/6):", e)
                time.sleep(3 * (attempt + 1))
        if last is not None:
            os.environ.pop("HF_ENDPOINT", None)
            STATE.pop("download", None)
            raise RuntimeError(f"Không tải được {name}: {last}")
    os.environ.pop("HF_ENDPOINT", None)  # trả CDN chính cho các lần tải sau
    STATE.pop("download", None)
    # Kiểm tra snapshot đúng VoxCPM2 (tránh đọc nhầm sang model V1).
    try:
        arch = json.loads((dest / "config.json").read_text(encoding="utf-8")).get("architecture")
    except Exception as e:
        raise RuntimeError(f"config.json của VoxCPM2 lỗi, hãy bấm Cài lại: {e}")
    if arch != "voxcpm2" or not (dest / "model.safetensors").exists():
        raise RuntimeError("Tải VoxCPM2 chưa đủ/đúng (thiếu model.safetensors hoặc config sai). Hãy bấm Cài lại.")
    STATE["detail"] = "Đang nạp VoxCPM2 vào bộ nhớ…"
    return str(dest)


class VoxCPMModel:
    """VoxCPM2 (OpenBMB, Apache-2.0) — clone giọng đa ngữ. Hỗ trợ 3 chế độ
    (xem VOXCPM_MODES): reference / continuation / ref_continuation.

    Lưu ý runtime: tên tham số generate() và cách chuyển thiết bị lấy theo
    README VoxCPM; có thể cần chỉnh nhẹ theo phiên bản gói cài thực tế (chỉ test
    được trên máy có GPU)."""
    REPO = "openbmb/VoxCPM2"

    def __init__(self):
        from voxcpm import VoxCPM
        try:
            import importlib.metadata as _md
            ver = _md.version("voxcpm")
            log("VoxCPM package version:", ver)
            if not ver.startswith("2."):
                raise RuntimeError(f"Cài nhầm voxcpm {ver} (cần 2.x cho VoxCPM2). Hãy bấm Cài lại VoxCPM2.")
        except RuntimeError:
            raise
        except Exception:
            pass
        self.device, self.device_name = pick_torch_device()
        # VoxCPM2 chỉ hỗ trợ GPU (NVIDIA CUDA, hoặc GPU Apple trên máy Mac).
        # Chạy CPU quá chậm nên chặn hẳn, báo rõ để người dùng chuyển sang VieNeu.
        if self.device not in ("cuda", "mps"):
            raise RuntimeError("VoxCPM2 cần GPU NVIDIA (CUDA) nhưng không thấy GPU khả dụng. "
                               "Hãy cập nhật driver NVIDIA (bản 570 trở lên) rồi mở lại tool, "
                               "hoặc dùng mô hình Tiêu chuẩn (VieNeu).")
        STATE["detail"] = "Đang tải VoxCPM2 (model ~5 GB, chỉ lần đầu)…"
        local = voxcpm_snapshot(self.REPO)  # tải chống-treo rồi nạp từ thư mục local
        # device truyền thẳng; optimize (torch.compile) chỉ chạy được trên CUDA
        # (trên MPS/CPU nó tự bỏ qua kèm cảnh báo) nên chỉ bật khi có CUDA.
        # load_denoiser=False: bỏ qua ZipEnhancer (ModelScope) vì không dùng khử ồn.
        try:
            self.m = VoxCPM.from_pretrained(local, load_denoiser=False,
                                            device=self.device, optimize=(self.device == "cuda"))
        except TypeError:
            self.m = VoxCPM.from_pretrained(local, load_denoiser=False)
        inner = getattr(self.m, "tts_model", self.m)
        self.sample_rate = int(getattr(inner, "sample_rate", 16000))

    def synth(self, text, voice_wav, mode="reference", prompt_wav=None, prompt_text=None, speed=1.0):
        # speed bỏ qua ở đây: VoxCPM không nhận tham số tốc độ; tốc độ do lớp
        # synthesize() xử lý bằng librosa time-stretch sau khi ghép.
        # normalize=False: text đã được normalize_vi ở lớp trên, không chuẩn hoá lại.
        kwargs = dict(text=text, cfg_value=VOXCPM_CFG, inference_timesteps=VOXCPM_TIMESTEPS,
                      normalize=False, denoise=False)
        if mode == "continuation":            # đọc nối tiếp từ audio đoạn trước (không có giọng mẫu riêng)
            kwargs.update(prompt_wav_path=prompt_wav, prompt_text=prompt_text)
        else:                                 # reference / ref_continuation: luôn có giọng mẫu
            kwargs["reference_wav_path"] = voice_wav
            # Kèm audio+lời mẫu (prompt) nếu được cấp → bám giọng gốc sát hơn. Dùng cho:
            #  - reference + lời mẫu tin cậy (BÁM GIỌNG GỐC), và
            #  - ref_continuation (nối tiếp từ audio đoạn trước).
            if prompt_wav and prompt_text:
                kwargs.update(prompt_wav_path=prompt_wav, prompt_text=prompt_text)
        import torch
        with torch.inference_mode():   # tắt autograd: không tích luỹ graph/bộ nhớ qua nhiều lần gen
            wav = self.m.generate(**kwargs)
        return np.asarray(wav, dtype=np.float32).reshape(-1)


def load_meta():
    try:
        import vieneu
        p = Path(vieneu.__file__).parent / "assets" / "voices_v3_turbo.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        for name, v in data.get("presets", {}).items():
            META[name] = {
                "description": v.get("description", ""),
                "gender": v.get("gender", ""),
                "region": v.get("region", ""),
                "style": v.get("style", ""),
                "featured": v.get("featured"),
            }
    except Exception as e:
        log("không đọc được metadata giọng:", e)


def load_vieneu():
    load_meta()
    if FAKE:
        return VieNeuModel(FakeModel()), "fake", "CPU"
    STATE["detail"] = "Đang tải mô hình (lần đầu sẽ tải khoảng vài trăm MB, có thể mất vài phút)…"
    gpu_kw = {"dtype": "float32"} if needs_fp32() else {}
    attempts = [] if ARGS.force_cpu else [gpu_kw]
    attempts.append({"backend": "onnx"})
    last = None
    for kw in attempts:
        try:
            m = create_vieneu_model(kw)
            backend = getattr(m, "backend", "onnx")
            device = "CPU"
            if backend == "pytorch":
                try:
                    device = pick_torch_device()[1]
                except Exception:
                    device = "GPU"
            return VieNeuModel(m), backend, device
        except Exception as e:
            last = e
            log("load failed:", e)
            traceback.print_exc()
    raise RuntimeError(f"Không tải hoặc nạp được mô hình: {last}")


def load_model():
    global MODEL
    try:
        if ARGS.model == "vieneu":
            MODEL, backend, device = load_vieneu()
        elif FAKE:
            MODEL, backend, device = FakeCloneModel(), "fake", "CPU"
        elif ARGS.model == "voxcpm":
            m = VoxCPMModel()
            MODEL, backend, device = m, "voxcpm", m.device_name
            if VOXCPM_ASR == "1" or (VOXCPM_ASR == "auto" and m.device == "cuda"):
                asr_load(m.device)
        else:
            raise ValueError("mô hình không hợp lệ: " + ARGS.model)
        STATE.update(state="ready", backend=backend, device=device, detail="", error="")
        STATE.pop("download", None)
        log("model ready:", ARGS.model, backend, device)
    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        if "out of memory" in msg.lower():
            msg = "Card màn hình không đủ bộ nhớ (VRAM) cho mô hình này. " + msg
        STATE.update(state="error", error=msg, detail="")
        STATE.pop("download", None)


# ---------------------------------------------------------- giọng cá nhân ---

def voices_dir():
    d = Path(getattr(ARGS, "voices_dir", None) or (Path(ARGS.data) / "voices"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def check_id(vid):
    if not re.fullmatch(r"[a-f0-9]{8,32}", vid or ""):
        raise ValueError("mã giọng không hợp lệ")
    return vid


def list_custom():
    out = []
    for p in sorted(voices_dir().glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": p.stem, "name": d.get("name", p.stem), "gender": d.get("gender", ""),
                        "created": d.get("created", 0), "seconds": d.get("seconds", 0),
                        "ref_text": d.get("ref_text", ""),
                        "ref_text_auto": d.get("ref_text_auto", False),
                        "emotion_samples": d.get("emotion_samples", {}),
                        "ref_text_legacy": d.get("ref_text", "").strip() == LEGACY_REF_TEXT and not d.get("ref_text_verified")})
        except Exception:
            pass
    out.sort(key=lambda x: -x["created"])
    return out


def load_custom_vieneu(vid):
    d = json.loads((voices_dir() / f"{check_id(vid)}.json").read_text(encoding="utf-8"))
    if not d.get("speaker_emb"):
        raise ValueError("Giọng này chưa được phân tích cho VieNeu")
    codes = d.get("codes")
    return {
        "speaker_emb": np.asarray(d["speaker_emb"], dtype=np.float32),
        "codes": None if codes is None else np.asarray(codes, dtype=np.int64),
    }


# --------------------------------------------------------------- synth -----

def split_groups(text, limit=700):
    text = re.sub(r"[ \t]+", " ", text.replace("\r", "")).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    groups = []
    for p in paras:
        sents = re.split(r"(?<=[.!?…;:])\s+", p)
        cur = ""
        for s in sents:
            if cur and len(cur) + len(s) + 1 > limit:
                groups.append((cur, False))
                cur = s
            else:
                cur = (cur + " " + s).strip()
        if cur:
            groups.append((cur, True))  # True = kết thúc đoạn văn
    return groups


def coarse_groups(text, limit=700):
    """Cắt THÔ theo đoạn văn (dòng trống) và giới hạn ≤limit ký tự — KHÔNG tách
    theo từng câu. Giữ nguyên đoạn để model (VoxCPM) tự xử lý nhịp, chỉ chèn
    khoảng lặng GAP ở ranh giới đoạn/câu dài. Trả (cụm, loại nghỉ: "para"/"sent")."""
    return [(part, "para" if end else "sent") for part, end in split_groups(text, limit)]


def space_after_punct(text):
    """Thêm dấu cách sau dấu câu nếu đang dính liền chữ phía sau (vd 'a;b'→'a; b',
    'Câu một.Câu hai'→'Câu một. Câu hai'), để VoxCPM nhận rõ ranh giới câu/cụm và
    nghỉ đều hơn. Chừa dấu . , nằm GIỮA hai chữ số (1.000, 3,14) để không tách nhầm số."""
    text = re.sub(r"([;:!?…])(?=\S)", r"\1 ", text)

    def sp(m):
        s, i = m.string, m.start(1)
        before = s[i - 1] if i > 0 else ""
        after = s[i + 1] if i + 1 < len(s) else ""
        return m.group(1) if (before.isdigit() and after.isdigit()) else m.group(1) + " "

    return re.sub(r"([.,])(?=\S)", sp, text)


def trim_trailing_silence(wav, sr):
    """Cắt phần ĐUÔI năng lượng thấp của một đoạn VoxCPM sinh ra.

    Dòng model này phải sinh đủ 'duration' đã ước lượng; khi ước lượng dài hơn lời
    thực, model lấp phần thừa ở cuối bằng hơi thở/âm lí nhí → nghe thừa ở ranh giới
    câu (chỗ dấu chấm). Cắt bớt đuôi im lặng/âm nhỏ giúp giảm hiện tượng này; sau đó
    lớp synthesize vẫn chèn khoảng lặng GAP như bình thường. Chỉ đụng ĐUÔI, không
    đụng đầu; không chắc thì trả nguyên bản (an toàn hơn cắt nhầm lời thật)."""
    n = int(np.asarray(wav).shape[0])
    win = max(1, int(sr * 0.02))               # cửa sổ RMS 20ms
    if n < 4 * win:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    thr = max(0.01, peak * 0.08)               # ngưỡng "còn có tiếng"
    frames = wav[: (n // win) * win].reshape(-1, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = np.nonzero(rms > thr)[0]
    if loud.size == 0:                         # cả đoạn đều yên lặng → không đụng
        return wav
    cut = min(n, int((loud[-1] + 1) * win) + int(sr * 0.04))  # chừa 40ms đuôi tự nhiên
    return wav[:cut] if cut < n else wav


def crossfade_join(segs, sr, fade=0.03):
    """Nối các đoạn tiếng LIỀN mạch bằng crossfade ngắn (KHÔNG chèn khoảng lặng
    giữa các đoạn) → nghe không đứt quãng. Đuôi đoạn trước (đã cắt lặng) hoà dần
    vào đầu đoạn sau trong ~fade giây."""
    segs = [np.asarray(s, dtype=np.float32).reshape(-1) for s in segs if s is not None and np.asarray(s).size]
    if not segs:
        return np.zeros(1, dtype=np.float32)
    out = segs[0].copy()
    n = max(1, int(sr * fade))
    for seg in segs[1:]:
        m = min(n, len(out), len(seg))
        if m > 1:
            out[-m:] = out[-m:] * np.linspace(1.0, 0.0, m, dtype=np.float32) + seg[:m] * np.linspace(0.0, 1.0, m, dtype=np.float32)
            out = np.concatenate([out, seg[m:]])
        else:
            out = np.concatenate([out, seg])
    return out


def join_voxcpm(segs, kinds, sr, fade=0.03):
    """Nối các đoạn tiếng của VoxCPM. Ở ranh giới ĐOẠN VĂN (kinds[i]=="para") chèn
    khoảng NGHỈ VOXCPM_PARA_GAP giây, NHƯNG vẫn fade-out đuôi đoạn trước và fade-in
    đầu đoạn sau y như crossfade cũ (để âm lạ/đuôi rác ở mối nối bị làm mờ, không
    phát nguyên thành tiếng linh tinh giữa hai đoạn). Các ranh giới còn lại nối LIỀN
    mạch bằng crossfade — GIỐNG HỆT bản cũ. Đặt VOXCPM_PARA_GAP=0 → y hệt crossfade
    cũ. kinds[i] là loại nghỉ SAU đoạn i (dùng để nối i→i+1)."""
    clean = [(np.asarray(s, dtype=np.float32).reshape(-1), k)
             for s, k in zip(segs, kinds) if s is not None and np.asarray(s).size]
    if not clean:
        return np.zeros(1, dtype=np.float32)
    out = clean[0][0].copy()
    n = max(1, int(sr * fade))
    for idx in range(1, len(clean)):
        seg = clean[idx][0]
        prev_kind = clean[idx - 1][1]
        if prev_kind == "para" and VOXCPM_PARA_GAP > 0:   # hết đoạn → chèn nghỉ
            a = min(n, len(out))
            if a > 1:                                     # fade-out đuôi (như crossfade)
                out[-a:] = out[-a:] * np.linspace(1.0, 0.0, a, dtype=np.float32)
            b = min(n, len(seg))
            if b > 1:                                     # fade-in đầu đoạn sau
                seg = seg.copy()
                seg[:b] = seg[:b] * np.linspace(0.0, 1.0, b, dtype=np.float32)
            gap = np.zeros(int(sr * VOXCPM_PARA_GAP), dtype=np.float32)
            out = np.concatenate([out, gap, seg])
            continue
        m = min(n, len(out), len(seg))                    # cùng đoạn → crossfade liền
        if m > 1:
            out[-m:] = out[-m:] * np.linspace(1.0, 0.0, m, dtype=np.float32) + seg[:m] * np.linspace(0.0, 1.0, m, dtype=np.float32)
            out = np.concatenate([out, seg[m:]])
        else:
            out = np.concatenate([out, seg])
    return out


def cap_internal_silence(wav, sr, maxgap=None, keep=None):
    """Rút ngắn các khoảng LẶNG DÀI nằm GIỮA đoạn tiếng xuống còn VOXCPM_GAP_KEEP
    giây, để câu dài KHÔNG dấu đọc liền mạch (model hay tự chèn nhịp nghỉ giữa câu
    dài). Chỉ đụng khoảng lặng dài hơn VOXCPM_MAXGAP; giữ nguyên lặng đầu/đuôi
    (trim/pad lo) và các ngắt ngắn giữa âm tiết. Lớp synthesize chỉ gọi hàm này cho
    cụm KHÔNG có dấu câu, nên nhịp nghỉ ở dấu phẩy/chấm của văn bản thường vẫn giữ."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = wav.shape[0]
    win = max(1, int(sr * 0.02))                   # khung 20ms
    maxgap = VOXCPM_MAXGAP if maxgap is None else maxgap
    keep = VOXCPM_GAP_KEEP if keep is None else keep
    if maxgap <= 0 or n < 4 * win:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    thr = max(0.01, peak * 0.08)
    nf = n // win
    frames = wav[: nf * win].reshape(nf, win)
    loud = np.sqrt(np.mean(frames * frames, axis=1)) > thr
    idx = np.nonzero(loud)[0]
    if idx.size == 0:
        return wav
    first, last = int(idx[0]), int(idx[-1])
    gap_fr = max(1, int(maxgap / 0.02))            # ngưỡng "lặng dài" (số khung)
    keep_fr = max(1, int(keep / 0.02))
    out = [wav[: first * win]]                      # giữ nguyên lặng đầu
    i = first
    while i <= last:
        if loud[i]:
            out.append(frames[i])
            i += 1
            continue
        j = i
        while j <= last and not loud[j]:
            j += 1
        run = frames[i:j]
        out.append(run[:keep_fr].reshape(-1) if (j - i) > gap_fr else run.reshape(-1))
        i = j
    out.append(wav[(last + 1) * win:])              # giữ lặng đuôi + phần dư < 1 khung
    return np.concatenate(out)


def encode(wav, sr, fmt="mp3"):
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
    if fmt == "mp3":
        try:
            import lameenc
            enc = lameenc.Encoder()
            enc.set_bit_rate(128)
            enc.set_in_sample_rate(int(sr))
            enc.set_channels(1)
            enc.set_quality(2)
            return bytes(enc.encode(pcm.tobytes()) + enc.flush()), "mp3"
        except Exception as e:
            log("không mã hóa được MP3, dùng WAV:", e)
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, pcm, int(sr), format="WAV", subtype="PCM_16")
    return buf.getvalue(), "wav"


def resolve_ref(req):
    """Trả đường dẫn wav của giọng mẫu (giọng cá nhân theo custom_id, hoặc preset
    do VieNeu dựng sẵn ở ref_wav). VoxCPM lấy chất giọng từ file này; lời thoại
    của mẫu KHÔNG cần (reference mode không dùng; continuation dùng lời của audio
    đoạn trước)."""
    vid = req.get("custom_id")
    ref_wav = str(voices_dir() / f"{check_id(vid)}.wav") if vid else (req.get("ref_wav") or "")
    if not ref_wav or not os.path.exists(ref_wav):
        raise ValueError("Không tìm thấy giọng mẫu")
    return ref_wav


def resolve_ref_text(req):
    """Lời thoại TIN CẬY của giọng mẫu, để bật prompt mode (bám giọng gốc). Preset:
    câu chuẩn cố định do Go gửi qua 'ref_text'. Giọng cá nhân: ref_text trong hồ sơ,
    CHỈ khi đã xác nhận (ref_text_verified) và không phải văn bản cũ mặc định — tránh
    dùng transcript sai làm hỏng kết quả. Không có thì trả '' (dùng reference thuần)."""
    vid = req.get("custom_id")
    if not vid:
        return (req.get("ref_text") or "").strip()   # preset: câu chuẩn
    try:
        d = json.loads((voices_dir() / f"{check_id(vid)}.json").read_text(encoding="utf-8"))
    except Exception:
        return ""
    txt = (d.get("ref_text") or "").strip()
    if not txt or not d.get("ref_text_verified"):
        return ""
    return txt


def desc_spans(text, global_desc):
    """Tách text theo marker mô tả {…}: trả [(cụm, loại nghỉ, mô tả)].
    Mỗi {…} áp mô tả cho phần SAU nó đến {…} kế tiếp; phần trước marker đầu dùng
    global_desc (ô "Mô tả cách đọc"). {} rỗng = về mặc định (global_desc). Marker
    không lọt vào text đọc. Mỗi span được cắt thô (nguyên đoạn)."""
    base = (global_desc or "").strip()
    desc = base
    position = 0
    groups = []
    for match in re.finditer(r"\{([^{}]*)\}", text):
        groups.extend((part, kind, desc) for part, kind in coarse_groups(text[position:match.start()]))
        inner = match.group(1).strip()
        desc = base if inner == "" else inner
        position = match.end()
    groups.extend((part, kind, desc) for part, kind in coarse_groups(text[position:]))
    if not groups:
        raise ValueError("Hãy nhập lời cần đọc.")
    return groups


def voxcpm_prompt(req, mode, tmp_files):
    """Chuẩn bị prompt nối tiếp cho VoxCPM: (prompt_wav_path, prompt_text).
    reference → (None, None). continuation/ref_continuation → cần cả audio đoạn
    trước (base64) lẫn lời thoại của nó; ghi ra file tạm (dọn qua tmp_files)."""
    if mode not in ("continuation", "ref_continuation"):
        return None, None
    prompt_text = prompt_join(normalize_vi((req.get("prompt_text") or "").strip()))
    if not prompt_text:
        raise ValueError("Chế độ nối tiếp cần nhập lời thoại của audio đoạn trước.")
    raw = base64.b64decode(req.get("prompt_b64") or "")
    if len(raw) < 1000:
        raise ValueError("Chế độ nối tiếp cần chọn một audio đoạn trước.")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(raw)
    tmp.close()
    tmp_files.append(tmp.name)
    return tmp.name, prompt_text


# Lặng (giây) đệm hai đầu giọng mẫu VoxCPM. Đuôi mẫu (hơi thở/ồn) hay rò vào phần
# sinh ra -> "từ/âm lạ" ở đầu đoạn; cắt đuôi rồi đệm lặng sạch giúp giảm (xem
# OpenBMB/VoxCPM #272, #244). Chỉnh qua GIONGAI_VOXCPM_REFPAD nếu muốn thử khác.
VOXCPM_REFPAD = max(0.0, float(os.environ.get("GIONGAI_VOXCPM_REFPAD") or 0.5))
# BÁM GIỌNG GỐC: khi có lời thoại TIN CẬY của giọng mẫu (preset: câu chuẩn cố định;
# giọng cá nhân: ref_text đã xác nhận), chế độ reference sẽ KÈM thêm audio+lời mẫu
# (prompt_wav + prompt_text) bên cạnh reference_wav_path — VoxCPM2 cho phép kết hợp
# (xem docstring generate) và bám timbre/nhịp điệu của giọng gốc sát hơn reference
# đơn thuần. Nếu trên máy GPU thấy lỗi thừa/sai ở ĐẦU đoạn, đặt
# GIONGAI_VOXCPM_REFPROMPT=0 để quay về reference thuần (hành vi cũ).
VOXCPM_REFPROMPT = (os.environ.get("GIONGAI_VOXCPM_REFPROMPT") or "1") != "0"
# Chuẩn hoá âm lượng giọng mẫu về mức RMS mục tiêu (dBFS) khi dọn — mẫu to/nhỏ khác
# nhau cho ra chất giọng ổn định hơn. Đặt GIONGAI_VOXCPM_REF_DBFS=0 để tắt.
VOXCPM_REF_DBFS = float(os.environ.get("GIONGAI_VOXCPM_REF_DBFS") or -20.0)


# Lặng (giây) giữ ở CUỐI audio prompt khi bám giọng gốc (reference + prompt). Model
# đọc TIẾP từ cuối prompt; cắt sát âm cuối (40 ms) khiến chữ đầu tiên của văn bản dính
# vào âm cuối của mẫu → hụt/méo chữ đầu cụm. Chỉnh qua GIONGAI_VOXCPM_PROMPT_TAIL.
VOXCPM_PROMPT_TAIL = max(0.0, float(os.environ.get("GIONGAI_VOXCPM_PROMPT_TAIL") or 0.2))

_TERMINAL = ".!?…"


def prompt_join(text):
    """Lời thoại prompt sẵn sàng để model ghép thẳng với văn bản mới (gói voxcpm làm
    `prompt_text + target_text`, không chèn gì ở giữa): kết thúc bằng dấu câu và MỘT
    dấu cách. Thiếu bước này '…hấp dẫn'+'xin chào' bị tokenizer dính thành token 'nx'
    → chữ đầu mỗi cụm đọc sai. Chuỗi rỗng giữ nguyên rỗng."""
    t = (text or "").strip()
    if not t:
        return ""
    if t[-1] not in _TERMINAL:
        t = t.rstrip(",;:") + "."
    return t + " "


def close_lines(text):
    """Dòng không có dấu kết câu (thường là tiêu đề, vd '4, Khổng Tử, người thầy…')
    được thêm dấu chấm: mỗi dòng là một cụm riêng (split_groups), thiếu dấu kết thì
    model không có tín hiệu hạ giọng kết thúc. Bỏ qua dòng kết thúc bằng marker {…}
    hoặc đã có dấu câu (kể cả nằm trước dấu ngoặc/ngoặc kép đóng)."""
    out = []
    for line in text.split("\n"):
        core = line.rstrip()
        bare = core.rstrip(")]\"'”’»")
        if bare and not bare.endswith("}") and bare[-1] not in _TERMINAL + ",;:":
            line = core + "."
        out.append(line)
    return "\n".join(out)


def lead_silence(wav, sr, rel=0.03):
    """Số giây lặng ở ĐẦU một cụm thô: khung 10 ms, RMS làm mượt 20 ms, ngưỡng 3% RMS
    lớn nhất (ngưỡng theo đỉnh mẫu cao hơn, coi nhầm âm đầu nhỏ tiếng là lặng)."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    win = max(1, int(sr * 0.01))
    n = wav.shape[0] // win
    if n == 0:
        return 0.0
    rms = np.sqrt(np.convolve(np.mean(wav[: n * win].reshape(-1, win) ** 2, axis=1), [0.5, 0.5], "same"))
    loud = np.nonzero(rms > max(0.003, float(rms.max()) * rel))[0]
    return float(loud[0] if loud.size else n) * win / sr


def trim_tail_soft(wav, sr, keep=None, fade=0.03):
    """Cắt đuôi một cụm VoxCPM: hết tiếng rõ (8% đỉnh) rồi giữ tiếp phần âm tắt dần
    (trên 3% đỉnh) nhưng không quá `keep` giây, fade-out cuối. Không chắc → nguyên bản."""
    keep = VOXCPM_TAIL_KEEP if keep is None else keep
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    win = max(1, int(sr * 0.01))
    n = wav.shape[0] // win
    if n < 8:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    rms = np.sqrt(np.mean(wav[: n * win].reshape(-1, win) ** 2, axis=1))
    loud = np.nonzero(rms > max(0.01, peak * 0.08))[0]
    if loud.size == 0:
        return wav
    end = int(loud[-1]) + 1
    limit = min(n, end + int(round(keep / 0.01)))
    while end < limit and rms[end] > max(0.003, peak * 0.03):
        end += 1
    cut = min(wav.shape[0], end * win + int(sr * 0.02))
    out = wav[:cut].copy()
    k = min(int(sr * fade), out.shape[0])
    if k > 1:
        out[-k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
    return out


def trim_lead_silence_soft(wav, sr, keep=None, rel=0.03):
    """Rút lặng ĐẦU một cụm sinh ra về tối đa `keep` giây (mặc định VOXCPM_LEAD_KEEP).
    Ngưỡng thấp (3% đỉnh, khác trim_leading_silence 8%) và chỉ bỏ phần lặng DƯ, nên
    âm đầu nhỏ tiếng không bị cắt; không chắc thì trả nguyên bản."""
    keep = VOXCPM_LEAD_KEEP if keep is None else keep
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    win = max(1, int(sr * 0.01))
    n = wav.shape[0]
    if n < 8 * win:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    frames = wav[: (n // win) * win].reshape(-1, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = np.nonzero(rms > max(0.003, peak * rel))[0]
    if loud.size == 0:
        return wav
    start = int(loud[0] * win) - int(sr * keep)
    return wav[start:] if start > 0 else wav


def trim_leading_silence(wav, sr):
    """Cắt phần ĐẦU năng lượng thấp (im lặng/ồn nền trước khi vào tiếng). Dùng cùng
    ngưỡng RMS như trim_trailing_silence; chừa 40ms trước điểm vào tiếng. Không chắc
    thì trả nguyên bản."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = wav.shape[0]
    win = max(1, int(sr * 0.02))
    if n < 4 * win:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    thr = max(0.01, peak * 0.08)
    frames = wav[: (n // win) * win].reshape(-1, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    loud = np.nonzero(rms > thr)[0]
    if loud.size == 0:
        return wav
    start = max(0, int(loud[0] * win) - int(sr * 0.04))
    return wav[start:] if start > 0 else wav


def normalize_loudness(wav, dbfs):
    """Chuẩn hoá âm lượng về mức RMS mục tiêu (dBFS), kèm chặn đỉnh ≤0.97 để không
    méo. dbfs=0 → bỏ qua. Mẫu gần như im lặng thì giữ nguyên."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if not dbfs or wav.size == 0:
        return wav
    rms = float(np.sqrt(np.mean(wav * wav)))
    if rms < 1e-4:
        return wav
    gain = (10.0 ** (dbfs / 20.0)) / rms
    peak = float(np.max(np.abs(wav)))
    if peak * gain > 0.97:                 # không để vượt đỉnh gây méo
        gain = 0.97 / peak
    return (wav * gain).astype(np.float32)


def prep_voxcpm_ref(path, tmp_files, pad=True, tail=0.0):
    """Dọn giọng mẫu trước khi đưa vào VoxCPM: đưa về mono + tần số lấy mẫu của model,
    cắt lặng hai đầu, chuẩn hoá âm lượng (VOXCPM_REF_DBFS), rồi tuỳ chọn đệm lặng sạch
    hai đầu (VOXCPM_REFPAD — chỉ hữu ích cho reference THUẦN, giảm "âm lạ" đầu đoạn;
    với chế độ kèm prompt thì pad=False để không thêm khoảng nghỉ). Ghi file tạm (dọn
    qua tmp_files); lỗi -> dùng mẫu gốc."""
    try:
        import soundfile as sf
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if getattr(wav, "ndim", 1) > 1:    # stereo -> mono
            wav = wav.mean(axis=1)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        target_sr = int(getattr(MODEL, "sample_rate", 0) or sr)
        if target_sr and sr != target_sr:  # về đúng SR của model (tránh resample nội bộ)
            try:
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
                sr = target_sr
            except Exception as e:
                log("không resample được giọng mẫu VoxCPM, giữ SR gốc:", e)
        wav = trim_leading_silence(trim_trailing_silence(wav, sr), sr)
        if wav.size < int(sr * 0.3):       # mẫu quá ngắn/cắt hụt -> giữ nguyên bản
            return path
        wav = normalize_loudness(wav, VOXCPM_REF_DBFS)
        if pad and VOXCPM_REFPAD > 0:
            silence = np.zeros(int(sr * VOXCPM_REFPAD), dtype=np.float32)
            wav = np.concatenate([silence, wav, silence])
        elif tail > 0:                     # prompt mode: chừa lặng ngắn ở cuối để model nối chữ đầu sạch
            wav = np.concatenate([wav, np.zeros(int(sr * tail), dtype=np.float32)])
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        sf.write(tmp.name, wav, sr)
        tmp_files.append(tmp.name)
        return tmp.name
    except Exception as e:
        log("không dọn được giọng mẫu VoxCPM, dùng nguyên bản:", e)
        return path


# ------------------------------------------------ nghe lại bằng ASR (Phase 3) ---

ASR_REPO = "vinai/PhoWhisper-small"
ASR_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
             "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
             "added_tokens.json", "special_tokens_map.json", "pytorch_model.bin"]
ASR = {"pipe": None, "error": ""}
# Âm tiết tiếng Việt (phụ âm đầu? + nguyên âm + phụ âm cuối?). Chữ không khớp (tên ngoại,
# chữ viết tắt "g p s") thì model đọc kiểu nào cũng có thể đúng → không tính lỗi ở đó.
_VI_SYL = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|th|tr|qu|[bcdđghklmnpqrstvx])?"
                     r"[aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ]{1,3}"
                     r"(ch|ng|nh|[cmnpt])?$")


def asr_load(device):
    """Tải (lần đầu) và nạp PhoWhisper-small. Lỗi thì chỉ tắt bước nghe lại, không chặn engine."""
    try:
        dest = Path(ARGS.data) / "models" / "phowhisper-small"
        for i, name in enumerate(ASR_FILES):
            STATE["detail"] = f"Đang tải bộ nghe lại PhoWhisper ({i + 1}/{len(ASR_FILES)} file, ~1 GB, chỉ lần đầu)…"
            hf_download_direct(ASR_REPO, name, dest / name, optional=name == "added_tokens.json")
        STATE.pop("download", None)
        STATE["detail"] = "Đang nạp bộ nghe lại PhoWhisper…"
        import torch
        from transformers import pipeline
        dtype = torch.float16 if device == "cuda" else torch.float32
        ASR["pipe"] = pipeline("automatic-speech-recognition", model=str(dest), device=device, torch_dtype=dtype)
        STATE["asr"] = "ready"
        log("PhoWhisper-small sẵn sàng trên", device)
    except Exception as e:
        STATE.pop("download", None)
        STATE["asr"] = "error: " + str(e)[:200]
        ASR.update(pipe=None, error=str(e))
        log("không dùng được PhoWhisper, bỏ qua bước nghe lại:", e)


def _syllables(text):
    return re.findall(r"\w+", re.sub(r"\([^)]*\)", " ", (text or "").lower()))


def _align(ref, hyp):
    """Levenshtein theo âm tiết → [(op, ref_idx, hyp_idx)], op ∈ ok/sub/del/ins."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return ops[::-1]


def asr_words(wav, sr, n_ref=None):
    """PhoWhisper nghe một cụm → [(âm tiết, bắt đầu, kết thúc)] theo giây. n_ref (số âm
    tiết mong đợi) giới hạn số token sinh ra: Whisper lặp vô tận trên cụm ngắn thì chậm
    gấp chục lần (cụm 2.5 s mất 2 phút)."""
    import librosa
    w16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    dur = len(w16) / 16000
    # Đệm lặng hai đầu: audio dừng sát chữ cuối làm Whisper bịa "unk"/lặp câu ở đuôi; cụm vào
    # tiếng ngay khung đầu thì Whisper hay nghe sai chữ đầu (bench v1.8.7: báo nhầm "đầu sai"
    # 3 lần liền trên cụm medium nghe đúng).
    pre = 0.3
    padded = np.concatenate([np.zeros(int(16000 * pre), dtype=np.float32), w16,
                             np.zeros(8000, dtype=np.float32)]).astype(np.float32)
    kw = {"chunk_length_s": 30} if dur > 28 else {}
    gk = {"language": "vi", "task": "transcribe"}
    if n_ref and not kw:
        gk["max_new_tokens"] = min(440, 4 * n_ref + 24)
    res = ASR["pipe"]({"raw": padded, "sampling_rate": 16000}, return_timestamps="word",
                      generate_kwargs=gk, **kw)
    out = []
    for w in res.get("chunks") or []:
        t = (w.get("text") or "").strip()
        s0, e0 = (w.get("timestamp") or (None, None))[:2]
        if not t or s0 is None or s0 - pre >= dur or t.strip(" .").lower() == "unk":
            continue
        s0 = max(0.0, s0 - pre)
        e0 = max(s0, e0 - pre) if e0 is not None else s0 + 0.2
        ss = _syllables(normalize_vi(t))
        step = (e0 - s0) / max(1, len(ss))
        out += [(x, s0 + k * step, s0 + (k + 1) * step) for k, x in enumerate(ss)]
    return out


def asr_judge(ref, hyp):
    """So âm tiết mong đợi với âm tiết nghe được. Lỗi dính tới chữ không phải tiếng Việt
    bỏ qua. Trả: head (sai/thừa ở chữ đầu), lost_tail (mất chữ cuối), run (chuỗi chữ lạ
    chen giữa dài nhất), body (lỗi lẻ khác), tail_cut (giây nên cắt nếu thừa chữ sau chữ
    cuối, hoặc None), cost (để chọn bản tốt nhất)."""
    ops = _align(ref, [h[0] for h in hyp])
    vi = [bool(_VI_SYL.match(r)) for r in ref]
    n = len(ref)
    r = {"head": 0, "lost_tail": 0, "run": 0, "body": 0, "tail_cut": None, "extra": 0}
    prev, run, last_end = -1, 0, None
    for op, ri, hi in ops:
        if ri is not None:
            prev = ri
            run = 0
        if op in ("ok", "sub") and ri == n - 1:
            last_end = hyp[hi][2]
        if op == "ok":
            continue
        near = [k for k in (prev, prev + 1) if 0 <= k < n] if ri is None else [ri]
        if not all(vi[k] for k in near):
            continue                                   # tên ngoại/viết tắt: không tính
        if op == "ins" and prev == n - 1:
            r["extra"] += 1                            # thừa sau chữ cuối
        elif ri == 0 or (op == "ins" and prev < 0):
            r["head"] += 1
        elif op == "del" and ri >= n - 2:
            r["lost_tail"] += 1
        elif op == "ins":
            run += 1
            r["run"] = max(r["run"], run)
        else:
            r["body"] += 1
    if r["extra"] and last_end is not None:
        r["tail_cut"] = last_end
    r["cost"] = 3 * r["head"] + 3 * r["lost_tail"] + 2 * r["run"] + r["body"] + (r["extra"] if r["tail_cut"] is None else 0)
    nvi = max(1, sum(vi))
    r["bad"] = bool(r["head"] or r["lost_tail"] or r["run"] >= 2 or r["body"] >= max(3, 0.08 * nvi)
                    or (r["extra"] and r["tail_cut"] is None))
    return r


def cut_after(wav, sr, t):
    """Cắt bỏ phần sau thời điểm t (cuối chữ cuối theo ASR): tìm quãng lặng ≥ 60 ms
    đầu tiên trong 0.6 s quanh đó để không xén chữ; không có thì cắt ở t + 0.15 s."""
    win = max(1, int(sr * 0.01))
    n = wav.shape[0] // win
    rms = np.sqrt(np.mean(wav[: n * win].reshape(-1, win) ** 2, axis=1))
    thr = max(0.003, float(rms.max()) * 0.03)
    k0, k1 = max(0, int((t - 0.05) / 0.01)), min(n, int((t + 0.6) / 0.01))
    quiet = 0
    for k in range(k0, k1):
        quiet = quiet + 1 if rms[k] < thr else 0
        if quiet >= 6:
            return wav[: (k - quiet + 4) * win]
    return wav[: min(wav.shape[0], int((t + 0.15) * sr))]


def asr_checked(gen, wav, text, sr, job, idx, info=None):
    """Nghe lại cụm vừa sinh; cắt chữ thừa ở đuôi; sai thì sinh lại (gen()), giữ bản ít lỗi nhất.
    info (dict) nhận lại chữ nghe được + phán xử của bản được giữ (để nối ngữ cảnh)."""
    ref = _syllables(text)
    best = None
    for attempt in range(VOXCPM_ASR_RETRY + 1):
        if attempt:
            if job.get("cancel"):
                break
            with MODEL_LOCK:
                wav = gen()
        with MODEL_LOCK:
            hyp = asr_words(wav, sr, len(ref))
        j = asr_judge(ref, hyp)
        if j["tail_cut"] is not None:
            wav = cut_after(wav, sr, j["tail_cut"])
        heard = [h[0] for h in hyp]
        job.setdefault("asr", []).append({"chunk": idx, "try": attempt, **{k: v for k, v in j.items() if k != "tail_cut"},
                                         "cut": j["tail_cut"] is not None,
                                         "heard": " ".join(heard[:5] + ["…"] + heard[-5:]) if len(heard) > 10 else " ".join(heard)})
        if j["tail_cut"] is not None or j["bad"]:
            log(f"cụm {idx + 1} lần {attempt + 1}: đầu {j['head']}, mất cuối {j['lost_tail']}, chuỗi lạ {j['run']}, "
                f"lẻ {j['body']}, thừa cuối {j['extra']}{' (đã cắt)' if j['tail_cut'] is not None else ''}")
        if best is None or j["cost"] < best[0]:
            best = (j["cost"], wav, hyp, j["bad"])
        if not j["bad"]:
            break
    if info is not None:
        info.update(hyp=best[2], bad=best[3])
    return best[1]


def chain_tail(wav, sr, text, hyp, max_sec=None, min_sec=1.5):
    """Chọn đoạn cuối cụm vừa sinh làm prompt cho cụm sau: bắt đầu ở đầu một chữ mà ASR
    nghe khớp (ưu tiên ngay sau dấu câu), dài ≤ max_sec. Trả (mẫu bắt đầu, lời thoại của
    đoạn đó) hoặc None nếu không có chỗ cắt tin cậy."""
    max_sec = VOXCPM_CHAIN_SEC if max_sec is None else max_sec
    words = text.split()
    owner = [k for k, w in enumerate(words) for _ in _syllables(w)]
    ref = _syllables(text)
    if not ref or len(owner) != len(ref):
        return None
    heard_at = {ri: hyp[hi][1] for op, ri, hi in _align(ref, [h[0] for h in hyp]) if op == "ok"}
    first = {}
    for si, k in enumerate(owner):
        first.setdefault(k, si)
    dur = len(wav) / sr
    best = None
    for k, si in first.items():
        t = 0.0 if k == 0 else heard_at.get(si)
        if t is None or not (min_sec <= dur - t <= max_sec):
            continue
        clause = k == 0 or words[k - 1][-1] in ".,;:!?…"
        key = (clause and dur - t >= 3.0, clause, dur - t)
        if best is None or key > best[0]:
            best = (key, k, t)
    if best is None:
        return None
    _, k, t = best
    cut = 0
    if k:   # mốc ASR lệch ±0.2 s: cắt ở khung 10 ms nhỏ tiếng nhất ngay trước chữ
        win = max(1, int(sr * 0.01))
        a, b = max(0, int((t - 0.25) * sr)), min(len(wav), int((t + 0.03) * sr))
        n = (b - a) // win
        if n:
            rms = np.sqrt(np.mean(wav[a: a + n * win].reshape(-1, win) ** 2, axis=1))
            cut = a + int(np.argmin(rms)) * win
        else:
            cut = int(t * sr)
    return cut, " ".join(words[k:])


VOICE_ASR = {}   # (file giọng mẫu, mtime) → chữ PhoWhisper nghe được trên mẫu đã dọn


def voice_prompt(ref_raw, ref, tmp_files):
    """Prompt cho cụm đầu bài (và cụm sau một cụm lỗi): đoạn cuối giọng mẫu + lời PhoWhisper
    nghe được, để cụm đầu cũng "đọc tiếp" thay vì vào lạnh (bench 6.4: lỗi chữ đầu còn lại
    đều ở cụm đầu bài). Mẫu nghe không ra tiếng Việt rõ ràng → None (giữ reference thuần)."""
    import soundfile as sf
    wav, sr = sf.read(ref, dtype="float32", always_2d=False)
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    key = (ref_raw, os.path.getmtime(ref_raw))
    if key not in VOICE_ASR:
        with MODEL_LOCK:
            VOICE_ASR[key] = asr_words(wav, sr, int(len(wav) / sr * 6) + 8)
    hyp = VOICE_ASR[key]
    words = [h[0] for h in hyp]
    if len(words) < 4 or sum(bool(_VI_SYL.match(w)) for w in words) < 0.8 * len(words):
        return None
    return chain_prompt(wav, sr, " ".join(words), hyp, tmp_files)


def segment_prompt(path, text, tmp_files):
    """Web tạo theo từng đoạn: audio đã tạo của đoạn ngay trước (+ lời của nó) làm prompt cho
    đoạn này. Đoạn trước ngắn (≤ VOXCPM_CHAIN_SEC + 2 s) → dùng cả đoạn, không cần ASR; dài hơn →
    cần ASR để cắt đúng chữ (chain_tail), không có ASR thì bỏ (None)."""
    import soundfile as sf
    sr = MODEL.sample_rate
    try:
        wav, sr0 = sf.read(path, dtype="float32", always_2d=False)
    except Exception:                      # mp3 với libsndfile cũ → librosa
        import librosa
        wav, sr0 = librosa.load(path, sr=None, mono=True)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr0 != sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr0, target_sr=sr)
    text = re.sub(r"\{[^{}]*\}|\[[^\]]*\]", " ", text or "")   # bỏ thẻ mô tả / cảm xúc
    text = normalize_vi(close_lines(space_after_punct(text))).strip()
    wav = trim_lead_silence_soft(wav, sr)
    if not text or wav.size < sr:
        return None
    if len(wav) / sr <= VOXCPM_CHAIN_SEC + 2:
        tail = np.concatenate([trim_tail_soft(wav, sr), np.zeros(int(sr * VOXCPM_PROMPT_TAIL), dtype=np.float32)])
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        sf.write(tmp.name, tail, sr)
        tmp_files.append(tmp.name)
        return tmp.name, prompt_join(text), round(len(tail) / sr, 2)
    if ASR["pipe"] is None:
        return None
    with MODEL_LOCK:
        hyp = asr_words(wav, sr, len(_syllables(text)))
    return chain_prompt(wav, sr, text, hyp, tmp_files)


def chain_prompt(wav, sr, text, hyp, tmp_files):
    """Ghi đoạn cuối cụm (chain_tail) ra file tạm làm prompt: (đường dẫn, lời thoại, giây) hoặc None."""
    picked = chain_tail(wav, sr, text, hyp)
    if picked is None:
        return None
    cut, words = picked
    tail = trim_tail_soft(np.asarray(wav[cut:], dtype=np.float32), sr)
    tail = np.concatenate([tail, np.zeros(int(sr * VOXCPM_PROMPT_TAIL), dtype=np.float32)])
    import soundfile as sf
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    sf.write(tmp.name, tail, sr)
    tmp_files.append(tmp.name)
    return tmp.name, prompt_join(words), round(len(tail) / sr, 2)


def synthesize(req, job):
    text = (req.get("text") or "").strip()
    if not text:
        raise ValueError("Văn bản trống")
    groups = [(part, "para" if end else "sent", "macdinh") for part, end in split_groups(text)]
    speed_pct = int(req.get("speed") or 0)
    tmp_files = []
    try:
        if ARGS.model == "vieneu":
            voice = load_custom_vieneu(req.get("voice")) if req.get("custom") else (req.get("voice") or None)
            run = lambda g: MODEL.synth(g, voice)
        else:  # voxcpm (model clone nâng cao duy nhất) — luôn để nguyên đoạn
            text = close_lines(space_after_punct(text))   # dấu cách sau dấu câu; dòng tiêu đề có dấu kết
            ref_raw = resolve_ref(req)   # một giọng mẫu được chọn (preset hoặc cá nhân)
            mode = (req.get("vox_mode") or "reference").strip()
            if mode not in VOXCPM_MODES:
                mode = "reference"
            prompt_wav, prompt_text = voxcpm_prompt(req, mode, tmp_files)   # audio đoạn trước (nếu nối tiếp)
            ref_text = resolve_ref_text(req)   # lời thoại tin cậy của giọng mẫu (nếu có)
            # BÁM GIỌNG GỐC: ở reference, nếu có lời mẫu tin cậy thì kèm audio+lời mẫu
            # (prompt) cạnh reference — không đệm lặng (pad=False) để prompt không thêm
            # khoảng nghỉ. Không có lời mẫu → reference thuần (đệm lặng như cũ).
            seg = None   # audio đoạn trước do web gửi (tạo theo từng đoạn) → nối giọng
            if mode == "reference" and req.get("chain_wav") and os.path.exists(req["chain_wav"]):
                try:
                    seg = segment_prompt(req["chain_wav"], req.get("chain_text") or "", tmp_files)
                except Exception as e:
                    log("không đọc được audio đoạn trước, đọc như đoạn đầu:", e)
            use_refprompt = (mode == "reference" and VOXCPM_REFPROMPT and bool(ref_text) and not prompt_wav
                             and not seg)
            ref = ref_raw
            if mode in ("reference", "ref_continuation"):  # dọn mẫu: mono/SR/âm lượng/cắt lặng
                ref = prep_voxcpm_ref(ref_raw, tmp_files, pad=not use_refprompt,
                                      tail=VOXCPM_PROMPT_TAIL if use_refprompt else 0.0)
            if seg:
                prompt_wav, prompt_text = seg[:2]
                job["head_prompt"] = {"sec": seg[2], "text": seg[1].strip(), "from": "prev"}
                log(f"nối giọng từ {seg[2]} s cuối đoạn trước: «{seg[1].strip()}»")
            elif use_refprompt:
                prompt_wav, prompt_text = ref, prompt_join(normalize_vi(ref_text))
            elif (mode == "reference" and VOXCPM_CHAIN and VOXCPM_HEADPROMPT and ASR["pipe"] is not None
                  and req.get("chain", True) and req.get("asr_check", True)):
                try:
                    head = voice_prompt(ref_raw, ref, tmp_files)
                except Exception as e:
                    head = None
                    log("không nghe được lời giọng mẫu, cụm đầu dùng reference thuần:", e)
                if head:
                    prompt_wav, prompt_text = head[:2]
                    job["head_prompt"] = {"sec": head[2], "text": head[1].strip()}
                    log(f"cụm đầu: nối tiếp từ {head[2]} s cuối giọng mẫu: «{head[1].strip()}»")
            global_desc = (req.get("desc") or "").strip()
            if mode == "reference":
                # Cảm xúc = MÔ TẢ bằng lời: {mô tả} trong text cắt theo từng đoạn,
                # cộng ô "Mô tả cách đọc" làm mặc định. Ghép "(mô tả)" vào ĐẦU mỗi
                # cụm theo cú pháp control của VoxCPM2 (mô tả không phát thành tiếng).
                groups = desc_spans(text, global_desc)
            else:
                # Nối tiếp: VoxCPM cấm ghép mô tả; bỏ marker {…} khỏi text.
                clean = re.sub(r"\{[^{}]*\}", " ", text)
                groups = [(part, kind, "") for part, kind in coarse_groups(clean)]
            def vox_text(g, desc):
                t = normalize_vi(g)   # chuẩn hoá số/ký hiệu→chữ
                return f"({desc}){t}" if desc else t
            # pw/pt: prompt nối ngữ cảnh từ cụm trước (Phase 2), thay prompt mặc định.
            run = lambda g, desc, pw=None, pt=None: MODEL.synth(
                vox_text(g, desc), ref, mode, pw or prompt_wav, pt if pw else prompt_text)

        chaining = (ARGS.model != "vieneu" and mode == "reference" and VOXCPM_CHAIN and ASR["pipe"] is not None
                    and req.get("chain", True) and req.get("asr_check", True))
        chain = None   # (file, lời, giây) — đoạn cuối cụm trước, đã nghe lại là sạch
        job["total"] = len(groups)
        parts = []   # VieNeu: xen khoảng lặng GAP
        segs = []    # model clone: các đoạn tiếng, nối liền bằng crossfade
        seg_kinds = []   # loại nghỉ SAU mỗi đoạn clone ("para"/"sent")
        for i, (g, kind, tag) in enumerate(groups):
            if job.get("cancel"):
                raise InterruptedError("đã hủy")
            cp = chain[:2] if chain and not tag else ()   # mô tả cảm xúc "(…)" không đi cùng nối tiếp
            gen = (lambda: run(g)) if ARGS.model == "vieneu" else (lambda: run(g, tag, *cp))
            with MODEL_LOCK:
                wav = gen()
            sr = MODEL.sample_rate
            # Cụm nối tiếp đọc tiếp ngay sau quãng lặng của prompt → vào tiếng sớm là bình thường.
            if ARGS.model != "vieneu" and VOXCPM_ONSET_RETRY and not cp and not prompt_wav:
                # Vào tiếng ngay khung đầu → hay méo chữ đầu cụm: sinh lại, giữ bản lặng đầu dài nhất.
                best, best_lead = wav, lead_silence(wav, sr)
                for _ in range(VOXCPM_ONSET_RETRY):
                    if best_lead >= VOXCPM_ONSET_MIN or job.get("cancel"):
                        break
                    log(f"cụm {i + 1}: vào tiếng ngay đầu ({best_lead * 1000:.0f} ms) → sinh lại")
                    with MODEL_LOCK:
                        wav = gen()
                    lead = lead_silence(wav, sr)
                    if lead > best_lead:
                        best, best_lead = wav, lead
                wav = best
            if ARGS.model != "vieneu" and ASR["pipe"] is not None and req.get("asr_check", True):
                info = {}
                wav = asr_checked(gen, np.asarray(wav, dtype=np.float32).reshape(-1),
                                  normalize_vi(g), sr, job, i, info)
                chain = None
                if chaining and info.get("bad") is False and i < len(groups) - 1:
                    chain = chain_prompt(wav, sr, normalize_vi(g), info["hyp"], tmp_files)
                    if chain:
                        log(f"cụm {i + 2}: nối tiếp từ {chain[2]} s cuối cụm {i + 1}: «{chain[1].strip()}»")
                    job.setdefault("chain", []).append({"from": i, "sec": chain[2] if chain else 0,
                                                        "text": chain[1].strip() if chain else ""})
            seg = np.asarray(wav, dtype=np.float32).reshape(-1)
            if ARGS.model == "vieneu":
                parts.append(seg)
                if i < len(groups) - 1:
                    parts.append(np.zeros(int(sr * GAP.get(kind, 0.2)), dtype=np.float32))
            else:                                  # model clone: dọn lặng rồi nối liền
                if not re.search(r"[.,;:!?…]", g):  # câu dài không dấu → đọc liền mạch
                    seg = cap_internal_silence(seg, sr)
                else:                                # có dấu câu: chỉ rút quãng lặng bất thường
                    seg = cap_internal_silence(seg, sr, VOXCPM_MAXPAUSE, VOXCPM_PAUSE_KEEP)
                seg = trim_lead_silence_soft(seg, sr)
                segs.append(trim_tail_soft(seg, sr))
                seg_kinds.append(kind)             # "para" → nghỉ giữa đoạn khi nối
            job["done"] = i + 1
        sr = MODEL.sample_rate
        if ARGS.model == "vieneu":
            wav = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
        else:
            wav = join_voxcpm(segs, seg_kinds, sr)   # liền trong đoạn, nghỉ giữa các đoạn

        if speed_pct:
            try:
                import librosa
                wav = librosa.effects.time_stretch(wav, rate=max(0.5, 1 + speed_pct / 100.0))
            except Exception as e:
                log("không đổi được tốc độ:", e)
        vol = int(req.get("volume") or 0)
        if vol:
            wav = wav * (1 + vol / 100.0)
        peak = float(np.max(np.abs(wav))) if wav.size else 0
        if peak > 0.99:
            wav = wav * (0.99 / peak)
        return encode(wav, sr, req.get("format") or "mp3")
    finally:
        for f in tmp_files:
            try:
                os.unlink(f)
            except OSError:
                pass
        # Dọn bộ nhớ sau mỗi lần gen: tránh phình RAM/VRAM tích luỹ qua nhiều lần
        # (thiếu việc này khiến VoxCPM gen vài lần là trôi chất lượng/tốc độ).
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def clone(req):
    """Lưu giọng cá nhân. VieNeu còn phân tích sẵn đặc trưng giọng."""
    name = (req.get("name") or "").strip()[:60]
    if not name:
        raise ValueError("Hãy đặt tên cho giọng")
    raw = base64.b64decode(req.get("wav_b64") or "")
    if len(raw) < 1000:
        raise ValueError("File ghi âm trống hoặc quá ngắn")
    import soundfile as sf
    vid = uuid.uuid4().hex[:16]
    wav_path = voices_dir() / f"{vid}.wav"
    wav_path.write_bytes(raw)
    try:
        data, sr = sf.read(str(wav_path))
        seconds = len(data) / sr
        if seconds < 2.5:
            raise ValueError(f"Đoạn ghi âm chỉ {seconds:.1f} giây, cần ít nhất 3 giây")
        rec = {"name": name, "gender": req.get("gender", ""), "created": int(time.time()),
               "seconds": round(seconds, 1), "ref_text": (req.get("ref_text") or "").strip()[:500]}
        rec["ref_text_verified"] = bool(rec["ref_text"])
        if ARGS.model == "vieneu":
            with MODEL_LOCK:
                emb, codes = MODEL.m.encode_reference(str(wav_path), denoise=bool(req.get("denoise", True)))
            rec["speaker_emb"] = [round(float(x), 6) for x in np.asarray(emb).reshape(-1)]
            rec["codes"] = None if codes is None else np.asarray(codes, dtype=int).tolist()
        (voices_dir() / f"{vid}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        return {"id": vid, "name": name}
    except Exception:
        wav_path.unlink(missing_ok=True)
        raise


def update_voice(req):
    vid = check_id(req.get("id"))
    p = voices_dir() / f"{vid}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    if "ref_text" in req:
        d["ref_text"] = (req.get("ref_text") or "").strip()[:500]
        d.pop("ref_text_auto", None)
        d["ref_text_verified"] = bool(d["ref_text"])
    if req.get("name"):
        d["name"] = req["name"].strip()[:60]
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return {"ok": True}


# ----------------------------------------------------------------- http ----

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        if self.headers.get("X-Token") != ARGS.token:
            self._send(403, {"error": "forbidden"})
            return False
        return True

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/health":
            return self._send(200, {**STATE, "model": ARGS.model})
        if u.path == "/voices":
            presets = []
            if MODEL is not None and ARGS.model == "vieneu":
                for _, name in MODEL.m.list_preset_voices():
                    presets.append({"id": name, **META.get(name, {})})
                presets.sort(key=lambda v: (REGION_ORDER.get(v.get("region"), 9),
                                            v.get("featured") is None, v.get("featured") or 0))
            return self._send(200, {"presets": presets, "custom": list_custom()})
        if u.path == "/progress":
            j = JOBS.get((q.get("job") or [""])[0])
            return self._send(200, {"done": j["done"], "total": j["total"]} if j else {})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/cancel":
                j = JOBS.get((q.get("job") or [""])[0])
                if j:
                    j["cancel"] = True
                return self._send(200, {"ok": True})
            if u.path == "/voice-update":
                return self._send(200, update_voice(self._body()))
            if STATE["state"] != "ready":
                return self._send(503, {"error": STATE.get("error") or "Mô hình chưa sẵn sàng"})
            if u.path == "/tts":
                req = self._body()
                jid = req.get("job") or uuid.uuid4().hex
                job = JOBS[jid] = {"done": 0, "total": 0, "cancel": False}
                try:
                    data, ext = synthesize(req, job)
                finally:
                    threading.Timer(600, lambda: JOBS.pop(jid, None)).start()
                return self._send(200, data, "audio/mpeg" if ext == "mp3" else "audio/wav", {"X-Ext": ext})
            if u.path == "/clone":
                return self._send(200, clone(self._body()))
            self._send(404, {"error": "not found"})
        except InterruptedError:
            self._send(499, {"error": "canceled"})
        except Exception as e:
            traceback.print_exc()
            msg = str(e)
            if "out of memory" in msg.lower():
                msg = "Card màn hình hết bộ nhớ (VRAM). Hãy thử văn bản ngắn hơn hoặc dùng mô hình nhẹ hơn. " + msg
            self._send(500, {"error": msg})


def watch_parent():
    if os.name == "nt" and watch_parent_pipe_windows():
        os._exit(0)
    try:
        while sys.stdin.read(1):
            pass
    except Exception:
        pass
    os._exit(0)


def watch_parent_pipe_windows():
    """Chờ app đóng stdin mà KHÔNG đọc chặn trên pipe.

    Trên Windows, một lệnh đọc đồng bộ đang chờ trên pipe stdin làm treo mọi
    lệnh GetFileType(stdin) khác. Một số DLL (vd. OpenBLAS của scipy) gọi hàm
    đó khi khởi tạo runtime C trong lúc đang giữ loader lock -> import treo vĩnh
    viễn, kéo theo cả luồng HTTP (không tạo được luồng mới). Hỏi pipe định kỳ
    bằng PeekNamedPipe thì không có lệnh đọc nào chờ. Trả False nếu stdin không
    phải pipe để dùng cách cũ.
    """
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetFileType.argtypes = [wintypes.HANDLE]
        k32.GetFileType.restype = wintypes.DWORD
        k32.PeekNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                      ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k32.PeekNamedPipe.restype = wintypes.BOOL
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        if k32.GetFileType(handle) != 3:  # FILE_TYPE_PIPE
            return False
    except Exception:
        return False
    avail = wintypes.DWORD()
    while k32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
        time.sleep(0.5)
    return True  # pipe bị đóng (app tắt engine hoặc app đã thoát)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--voices-dir")
    ap.add_argument("--model", default="vieneu", choices=["vieneu", "voxcpm"])
    ap.add_argument("--force-cpu", action="store_true")
    ap.add_argument("--no-watch", action="store_true")
    ARGS = ap.parse_args()
    if not ARGS.no_watch:
        threading.Thread(target=watch_parent, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    threading.Thread(target=load_model, daemon=True).start()
    log("listening on", ARGS.port, "model", ARGS.model)
    srv.serve_forever()


if __name__ == "__main__":
    main()
