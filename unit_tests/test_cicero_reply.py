#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
import pathlib
import unittest

from fairdiplomacy import pydipcc
from fairdiplomacy.typedefs import Timestamp
from parlai_diplomacy.scripts.cicero_reply import add_messages, check_plan, load_game, parse_plan

GAME = pathlib.Path(__file__).parent.parent / "data" / "example_fullpress_game.json"
PLAN = [
    "S1901M ENGLAND: A LVP - YOR, F LON - ENG, F EDI - NTH",
    "S1901M FRANCE: A PAR - BUR, A MAR - SPA, F BRE - MAO",
    "F1901M ENGLAND: A YOR - BEL VIA, F ENG - BRE, F NTH C A YOR - BEL",
    "F1901M FRANCE: A BUR - BEL, A SPA - POR, F MAO H",
]


class TestCiceroReply(unittest.TestCase):
    def check(self, items, game=None):
        check_plan(parse_plan(items), game or pydipcc.Game(), "ENGLAND", "FRANCE")

    def test_parse(self):
        plan = parse_plan(["s1901m england: a lvp -  yor,F LON - ENG", "W1901A FRANCE:"])
        self.assertEqual(
            plan, {"S1901M": {"ENGLAND": ("A LVP - YOR", "F LON - ENG")}, "W1901A": {"FRANCE": ()}}
        )
        for bad in ("ENGLAND: A LVP H", "S1901M PRUSSIA: A LVP H", "S1901M ENGLAND: LVP YOR"):
            with self.assertRaises(ValueError):
                parse_plan([bad])
        with self.assertRaises(ValueError):
            parse_plan([PLAN[0], PLAN[0]])

    def test_valid_plan(self):
        self.check(PLAN)

    def test_invalid_plans(self):
        self.assertRaisesRegex(ValueError, "must start with", self.check, PLAN[2:])
        self.assertRaisesRegex(ValueError, "next movement phase", self.check, PLAN[:2])
        self.assertRaisesRegex(ValueError, "ENGLAND and FRANCE", self.check, PLAN[:3])
        bad = [PLAN[0].replace("F LON - ENG", "F LON - BRE")] + PLAN[1:]
        self.assertRaisesRegex(ValueError, "cannot order 'F LON - BRE'", self.check, bad)
        bad = [PLAN[0].replace(", F EDI - NTH", "")] + PLAN[1:]
        self.assertRaisesRegex(ValueError, "one order for each unit", self.check, bad)

    def test_load_game(self):
        game = load_game(str(GAME), "S1902M")
        self.assertEqual(game.current_short_phase, "S1902M")
        self.assertRaisesRegex(ValueError, "No phase", load_game, str(GAME), "S1950M")
        self.assertRaisesRegex(ValueError, "requires --game", load_game, None, "S1902M")

    def test_add_messages(self):
        game = load_game(str(GAME), "F1901M")
        last = max(t for phase in game.message_history.values() for t in phase)
        last = max([last, *game.messages])
        reply_time = add_messages(game, "FRANCE", "ENGLAND", ["One", "Two"])
        added = [m["message"] for t, m in sorted(game.messages.items()) if t > last]
        self.assertEqual(added, ["One", "Two"])
        self.assertGreater(reply_time, max(game.messages))
        self.assertIsInstance(reply_time, Timestamp)
