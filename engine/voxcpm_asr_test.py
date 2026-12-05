"""Phân xử kết quả nghe lại (PhoWhisper) của một cụm VoxCPM: lỗi nào sinh lại, lỗi nào
cắt, lỗi nào bỏ qua (VOXCPM-QUALITY.md 6.2)."""
import ast
import re
import unittest
from pathlib import Path

import numpy as np

TREE = ast.parse(Path(__file__).with_name("engine_server.py").read_text(encoding="utf-8"))
NAMES = {"_syllables", "_align", "asr_judge", "cut_after", "chain_tail"}


def load():
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    nodes += [n for n in TREE.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_VI_SYL"]
    scope = {"np": np, "re": re, "VOXCPM_CHAIN_SEC": 6.0}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "engine_server", "exec"), scope)
    return scope


def heard(text, step=0.25):
    return [(w, k * step, (k + 1) * step) for k, w in enumerate(text.split())]


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.f = load()
        self.ref = self.f["_syllables"]("bốn, khổng tử, người thầy bị từ chối khắp thiên hạ.")

    def judge(self, hyp):
        return self.f["asr_judge"](self.ref, heard(hyp))

    def test_clean(self):
        j = self.judge("bốn khổng tử người thầy bị từ chối khắp thiên hạ")
        self.assertFalse(j["bad"])
        self.assertIsNone(j["tail_cut"])

    def test_wrong_or_extra_first_word_regenerates(self):
        self.assertTrue(self.judge("vốn khổng tử người thầy bị từ chối khắp thiên hạ")["bad"])
        self.assertTrue(self.judge("cao năm khổng tử người thầy bị từ chối khắp thiên hạ")["bad"])
        self.assertTrue(self.judge("khổng tử người thầy bị từ chối khắp thiên hạ")["bad"])

    def test_babble_after_last_word_is_cut_not_regenerated(self):
        j = self.judge("bốn khổng tử người thầy bị từ chối khắp thiên hạ với khách cho đại")
        self.assertFalse(j["bad"])
        self.assertAlmostEqual(j["tail_cut"], 11 * 0.25)

    def test_babble_inside_regenerates(self):
        self.assertTrue(self.judge("bốn khổng tử người thầy hát ma bị từ chối khắp thiên hạ")["bad"])

    def test_single_misheard_word_is_tolerated(self):
        self.assertFalse(self.judge("bốn khổng tử người thầy bị từ chối khắp thiên hạ")["bad"])
        self.assertFalse(self.judge("bốn khổng tư người thầy bị từ chối khắp thiên hạ")["bad"])

    def test_lost_last_word_regenerates(self):
        self.assertTrue(self.judge("bốn khổng tử người thầy bị từ chối khắp thiên")["bad"])

    def test_foreign_names_are_ignored(self):
        ref = self.f["_syllables"]("thuyết của einstein được xác nhận, ngày nay g p s dùng nó.")
        hyp = heard("thuyết của anh tai được xác nhận ngày nay gờ pê ét dùng nó")
        self.assertFalse(self.f["asr_judge"](ref, hyp)["bad"])


class CutTest(unittest.TestCase):
    def test_cut_at_silence_after_last_word(self):
        f, sr = load(), 16000
        tone = (0.5 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)).astype(np.float32)
        wav = np.concatenate([tone, np.zeros(sr // 5, np.float32), tone])   # lời | lặng | lí nhí
        out = f["cut_after"](wav, sr, 0.98)
        self.assertGreater(len(out) / sr, 1.0)
        self.assertLess(len(out) / sr, 1.1)


class ChainTest(unittest.TestCase):
    """Phase 2: đoạn cuối cụm trước làm prompt cho cụm sau."""
    SR = 16000

    def setUp(self):
        self.f = load()
        # 20 âm tiết, mỗi âm 0.4 s → 8 s; dấu phẩy sau âm thứ 10 (giây 4.0), chấm sau âm 15 (giây 6.0)
        self.text = "một hai ba bốn năm sáu bảy tám chín mười, một hai ba bốn năm. sáu bảy tám chín mười"
        self.wav = np.full(int(self.SR * 8.0), 0.3, np.float32)
        self.wav[int(self.SR * 5.9):int(self.SR * 6.0)] = 0.0   # lặng ngắn sau dấu chấm

    def test_starts_after_punctuation_within_limit(self):
        hyp = heard(" ".join(self.f["_syllables"](self.text)), step=0.4)
        cut, words = self.f["chain_tail"](self.wav, self.SR, self.text, hyp)
        self.assertEqual(words, "một hai ba bốn năm. sáu bảy tám chín mười")   # 4 s ≤ 6 s, sau dấu phẩy
        self.assertAlmostEqual(cut / self.SR, 4.0, delta=0.26)

    def test_prefers_quiet_frame_and_short_limit(self):
        hyp = heard(" ".join(self.f["_syllables"](self.text)), step=0.4)
        cut, words = self.f["chain_tail"](self.wav, self.SR, self.text, hyp, max_sec=3.0)
        self.assertEqual(words, "sáu bảy tám chín mười")
        self.assertTrue(5.9 <= cut / self.SR < 6.0)       # cắt đúng quãng lặng

    def test_whole_short_chunk_and_unreliable_cases(self):
        short = np.full(self.SR * 3, 0.3, np.float32)
        cut, words = self.f["chain_tail"](short, self.SR, "khổng tử, người thầy.", heard("khổng tử người thầy", 0.7))
        self.assertEqual((cut, words), (0, "khổng tử, người thầy."))
        # ASR nghe sai hết → không có chỗ cắt tin cậy
        self.assertIsNone(self.f["chain_tail"](self.wav, self.SR, self.text, heard("a b c d e", 1.6)))


if __name__ == "__main__":
    unittest.main()
