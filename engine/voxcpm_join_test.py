"""Chuẩn bị văn bản / audio cho VoxCPM: prompt ghép sạch với văn bản mới, dòng tiêu đề
có dấu kết, lặng đầu cụm và quãng lặng bất thường được rút ngắn (VOXCPM-QUALITY.md)."""
import ast
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # chạy được phần văn bản kể cả khi thiếu numpy
    np = None

TREE = ast.parse(Path(__file__).with_name("engine_server.py").read_text(encoding="utf-8"))
NAMES = {"prompt_join", "close_lines", "trim_lead_silence_soft", "cap_internal_silence",
         "lead_silence", "trim_tail_soft"}


def load():
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    scope = {"np": np, "_TERMINAL": ".!?…", "VOXCPM_LEAD_KEEP": 0.12,
             "VOXCPM_MAXGAP": 0.30, "VOXCPM_GAP_KEEP": 0.10, "VOXCPM_TAIL_KEEP": 0.15}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "engine_server", "exec"), scope)
    return scope


class PromptJoinTest(unittest.TestCase):
    def setUp(self):
        self.f = load()

    def test_adds_terminal_punctuation_and_space(self):
        # Gói voxcpm ghép prompt_text + target_text thẳng; thiếu ngăn cách thì 'dẫn'+'xin' dính token.
        self.assertEqual(self.f["prompt_join"]("video hấp dẫn"), "video hấp dẫn. ")
        self.assertEqual(self.f["prompt_join"]("xin chào."), "xin chào. ")
        self.assertEqual(self.f["prompt_join"]("đúng vậy,"), "đúng vậy. ")
        self.assertEqual(self.f["prompt_join"]("  "), "")

    def test_title_line_gets_period(self):
        text = '4, Khổng Tử, người thầy bị từ chối\n\nĐoạn đã có dấu.\nÔng nói: "Xin chào"\n{vui}'
        self.assertEqual(self.f["close_lines"](text),
                         '4, Khổng Tử, người thầy bị từ chối.\n\nĐoạn đã có dấu.\nÔng nói: "Xin chào".\n{vui}')


@unittest.skipIf(np is None, "cần numpy")
class SilenceTest(unittest.TestCase):
    SR = 16000

    def setUp(self):
        self.f = load()
        t = np.arange(self.SR) / self.SR
        self.tone = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)

    def silence(self, seconds):
        return np.zeros(int(self.SR * seconds), dtype=np.float32)

    def test_lead_silence_is_shortened_but_quiet_onset_kept(self):
        quiet = self.tone[: self.SR // 4] * 0.05      # âm đầu nhỏ tiếng (như /b/ của "bốn")
        wav = np.concatenate([self.silence(1.0), quiet, self.tone])
        out = self.f["trim_lead_silence_soft"](wav, self.SR)
        self.assertAlmostEqual(len(out) / self.SR, 0.12 + 0.25 + 1.0, delta=0.02)

    def test_long_pause_between_sentences_is_capped(self):
        wav = np.concatenate([self.tone, self.silence(1.5), self.tone, self.silence(0.3), self.tone])
        out = self.f["cap_internal_silence"](wav, self.SR, 0.7, 0.45)
        # 1.5 s → 0.45 s; quãng 0.3 s (ngắt dấu phẩy) giữ nguyên.
        self.assertAlmostEqual(len(out) / self.SR, 3.0 + 0.45 + 0.3, delta=0.05)

    def test_lead_silence_detects_instant_onset(self):
        # Bench: cụm vào tiếng ngay khung đầu hay sai chữ đầu → engine sinh lại.
        self.assertLess(self.f["lead_silence"](self.tone, self.SR), 0.015)
        wav = np.concatenate([self.silence(0.08), self.tone])
        self.assertAlmostEqual(self.f["lead_silence"](wav, self.SR), 0.08, delta=0.015)

    def test_tail_keeps_decay_but_drops_long_mumble(self):
        decay = self.tone[: self.SR // 10] * 0.05       # âm tắt dần chữ cuối (5% đỉnh), 0.1 s
        mumble = self.tone * 0.05                      # lí nhí kéo dài 1 s
        out = self.f["trim_tail_soft"](np.concatenate([self.tone, decay, self.silence(0.5)]), self.SR)
        self.assertAlmostEqual(len(out) / self.SR, 1.0 + 0.1 + 0.02, delta=0.02)
        self.assertEqual(float(out[-1]), 0.0)          # fade-out, không cắt cụt
        out = self.f["trim_tail_soft"](np.concatenate([self.tone, mumble]), self.SR)
        self.assertLessEqual(len(out) / self.SR, 1.0 + 0.15 + 0.03)


if __name__ == "__main__":
    unittest.main()
