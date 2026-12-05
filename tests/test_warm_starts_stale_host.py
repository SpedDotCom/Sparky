"""Host tests (no GPU) for TF_WARM_STALE_DAYS: a recorded block that no real request used for that long stops being a
member of the pinned family, so an old block (a client's previous tool list) no longer pins the base or sets the
shared head; and a startup replay is not a use.

Example scenario: the file held active agent blocks (15,669-15,683 tokens, sharing
15,137+) and an older 17,136-token block (retired tool list) that shares only 6,125 tokens with them. The
old block was the most used one (63 uses, about 60 of them startup replays), so it was the base and the setter: shared
head 6,125, checkpoint 4,096, and a new session's first request prefilled 11.6K tokens (5.8 s) instead of 1.3K."""

import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from tensorfold.families.qwen4_exp.cuda import warm_starts as ws  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pin_base_host import Recorder, block  # noqa: E402

DAY = 86400.0


class Stale(Recorder):
    def _old_family(self, w):
        old = block(9, shared=6125, tail=11000)      # the old tool list: diverges at 6,125
        for _ in range(60):
            w.note(old)
        return old

    def test_a_stale_member_stops_setting_the_head(self):
        t0 = time.time()
        with mock.patch.dict(os.environ, {ws.STALE_ENV: "3"}):
            w = self.make()
            with mock.patch.object(ws.time, "time", return_value=t0):
                old = self._old_family(w)
                w.note(block(1, shared=15137))
                w.note(block(2, shared=15137))
                self.assertEqual(w.shared_head(), 6125)              # today's behaviour: the old block sets it
            with mock.patch.object(ws.time, "time", return_value=t0 + 4 * DAY):
                w.note(block(1, shared=15137))                       # active sessions keep coming
                w.note(block(2, shared=15137))
                self.assertEqual(w.shared_head(), 15137)
                self.assertNotEqual(w.family_members()[0]["key"], ws._key(old))
                for seed in range(10, 14):                           # the old block may now leave the file
                    w.note(block(seed, shared=15137))
                self.assertNotIn(ws._key(old), [e["key"] for e in w.entries])

    def test_zero_turns_the_rule_off(self):
        t0 = time.time()
        with mock.patch.dict(os.environ, {ws.STALE_ENV: "0"}):
            w = self.make()
            with mock.patch.object(ws.time, "time", return_value=t0):
                self._old_family(w)
                w.note(block(1, shared=15137))
            with mock.patch.object(ws.time, "time", return_value=t0 + 30 * DAY):
                w.note(block(2, shared=15137))
                self.assertEqual(w.shared_head(), 6125)

    def test_bad_value_is_refused(self):
        with mock.patch.dict(os.environ, {ws.STALE_ENV: "soon"}):
            with self.assertRaises(ValueError):
                ws.stale_seconds()


if __name__ == "__main__":
    unittest.main()
