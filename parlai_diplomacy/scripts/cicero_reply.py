#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
"""
Ask Cicero's dialogue model to write a message, given a position and a plan.

This runs the dialogue model alone, without Cicero's planning and message
filters, so that it fits on a GPU with 8 GB of memory. The plan, which Cicero
would normally compute, is given by hand. Example:

    python -m parlai_diplomacy.scripts.cicero_reply --power ENGLAND --to FRANCE \\
        --message "Shall we agree to keep the English Channel empty?" \\
        --plan "S1901M ENGLAND: A LVP - YOR, F LON - ENG, F EDI - NTH" \\
        --plan "S1901M FRANCE: A PAR - BUR, A MAR - SPA, F BRE - MAO" \\
        --plan "F1901M ENGLAND: A YOR - BEL VIA, F ENG - BRE, F NTH C A YOR - BEL" \\
        --plan "F1901M FRANCE: A BUR - BEL, A SPA - POR, F MAO H"
"""
import argparse
import contextlib
import logging
import pathlib
import re
from typing import Dict, List, Tuple

from fairdiplomacy import pydipcc
from fairdiplomacy.game import sort_phase_key
from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.typedefs import Timestamp
from fairdiplomacy.utils.game import game_from_view_of

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PHASE_RE = re.compile(r"^[SFW]\d{4}[MRA]$")
ORDER_RE = re.compile(r"^[AF] [A-Z]{3}(/[NSE]C)?( .+)?$")

# Delays, in seconds, between the messages that are added to the game
MESSAGE_DELAY = 20
REPLY_DELAY = 15

Plan = Dict[str, Dict[str, Tuple[str, ...]]]


def parse_plan(items: List[str]) -> Plan:
    """Parse items such as "S1901M ENGLAND: A LVP - YOR, F LON - ENG" to {phase: {power: orders}}"""
    plan: Plan = {}
    for item in items:
        head, colon, tail = item.partition(":")
        head_parts = head.upper().split()
        if not colon or len(head_parts) != 2:
            raise ValueError(f"Expected 'PHASE POWER: ORDER, ORDER, ...' but got: {item!r}")
        phase, power = head_parts
        if not PHASE_RE.match(phase):
            raise ValueError(f"Not a phase name such as S1901M: {phase!r}")
        if power not in POWERS:
            raise ValueError(f"Unknown power {power!r}, expected one of {', '.join(POWERS)}")
        if power in plan.get(phase, {}):
            raise ValueError(f"The plan has two entries for {phase} {power}")
        orders = tuple(" ".join(o.upper().split()) for o in tail.split(",") if o.strip())
        for order in orders:
            if not ORDER_RE.match(order):
                raise ValueError(f"Not an order such as 'A LVP - YOR': {order!r}")
        plan.setdefault(phase, {})[power] = orders
    return plan


def check_plan(plan: Plan, game: pydipcc.Game, power: str, other: str) -> None:
    """Check that the plan has the phases, powers and orders that the dialogue model expects.

    Only the orders of the current phase can be compared to the position.
    """
    current = game.current_short_phase
    phases = sorted(plan, key=sort_phase_key)
    if not phases or phases[0] != current:
        raise ValueError(f"The plan must start with the current phase, {current}")
    n_movement = sum(p.endswith("M") for p in phases)
    n_expected = 2 if current.endswith("M") else 1
    if n_movement != n_expected or not phases[-1].endswith("M"):
        raise ValueError(
            f"The plan must go from {current} to the next movement phase, but has: {phases}"
        )
    for phase in phases:
        if set(plan[phase]) != {power, other}:
            raise ValueError(f"The plan for {phase} must have orders for {power} and {other} only")

    possible = game.get_all_possible_orders()
    units = game.get_units()
    for p, orders in plan[current].items():
        own = {order for loc in game.get_orderable_locations()[p] for order in possible[loc]}
        for order in orders:
            if order not in own:
                raise ValueError(f"{p} cannot order {order!r} in {current}")
        if current.endswith("M"):
            missing = {u for u in units[p]} - {" ".join(o.split()[:2]) for o in orders}
            if missing or len(orders) != len(units[p]):
                raise ValueError(
                    f"The plan for {current} must have one order for each unit of {p}: "
                    + ", ".join(units[p])
                )


def load_game(path: str = None, phase: str = None) -> pydipcc.Game:
    """Load a game json, optionally going back to the end of a phase, or start a new game"""
    if path is None:
        if phase not in (None, "S1901M"):
            raise ValueError("--phase requires --game")
        return pydipcc.Game()
    game = pydipcc.Game.from_json(pathlib.Path(path).read_text())
    if phase is not None:
        if phase not in game.get_all_phase_names():
            raise ValueError(f"No phase {phase} in {path}: {game.get_all_phase_names()}")
        game = game.rolled_back_to_phase_end(phase)
    if game.current_short_phase == "COMPLETED":
        raise ValueError("This game is completed. Choose a phase with --phase")
    return game


def add_messages(
    game: pydipcc.Game, sender: str, recipient: str, messages: List[str]
) -> Timestamp:
    """Add messages after the last one in the game. Returns the time of the reply."""
    past = [t for phase in game.message_history.values() for t in phase]
    now = max([*past, *game.messages], default=Timestamp.from_seconds(0))
    for message in messages:
        now = now + Timestamp.from_seconds(MESSAGE_DELAY)
        game.add_message(sender, recipient, message, now)
    return now + Timestamp.from_seconds(REPLY_DELAY)


@contextlib.contextmanager
def build_on_gpu():
    """Make ParlAI build BART models directly on the GPU in half precision.

    By default they are built in RAM in full precision, which takes 10 GB for this model.
    """
    import torch
    from parlai.agents.bart.bart import BartAgent

    original = BartAgent.build_model

    def build_model(self):
        torch.set_default_tensor_type(torch.cuda.HalfTensor)
        try:
            return original(self)
        finally:
            torch.set_default_tensor_type(torch.FloatTensor)

    BartAgent.build_model = build_model
    try:
        yield
    finally:
        BartAgent.build_model = original


def load_model(model_path: str, top_p: float):
    from conf import agents_pb2
    from parlai_diplomacy.wrappers.factory import load_dialogue_wrapper

    # Same settings as in conf/common/agents/dialogue/20220729_*.prototxt, used by Cicero
    cfg = agents_pb2.ParlaiModel(model_path=model_path)
    cfg.overrides.inference = "nucleus"
    cfg.overrides.topp = top_p
    cfg.overrides.beam_size = 1
    cfg.overrides.set_player_rating = 5
    with build_on_gpu():
        model = load_dialogue_wrapper(cfg.to_frozen())
    model.set_block_redacted_tokens()
    return model


def parse_args(argv=None) -> argparse.Namespace:
    power = str.upper
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--power", type=power, choices=POWERS, required=True, help="Cicero's power"
    )
    parser.add_argument(
        "--to", type=power, choices=POWERS, required=True, help="power that Cicero writes to"
    )
    parser.add_argument(
        "--message",
        action="append",
        default=[],
        help="message from --to that Cicero replies to. Can be repeated. Without it, Cicero "
        "continues the conversation in --game, or starts one.",
    )
    parser.add_argument(
        "--plan",
        action="append",
        default=[],
        metavar="'PHASE POWER: ORDER, ORDER, ...'",
        help="orders that Cicero plans for itself, or expects from --to. Must be given for both "
        "powers, for each phase from the current one to the next movement phase.",
    )
    parser.add_argument("--game", help="game json. Default: start of a new game")
    parser.add_argument(
        "--phase", type=str.upper, help="phase of --game to go back to. Default: the last one"
    )
    parser.add_argument("-n", type=int, default=1, help="number of alternative replies")
    parser.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling parameter")
    parser.add_argument("--seed", type=int, help="random seed, to get the same replies again")
    parser.add_argument("--model", default=str(ROOT / "models" / "dialogue"))
    parser.add_argument("-v", "--verbose", action="store_true", help="show the logs")
    args = parser.parse_args(argv)
    if args.power == args.to:
        parser.error("--power and --to must be different")
    try:
        args.game_obj = load_game(args.game, args.phase)
        args.plan = parse_plan(args.plan)
        check_plan(args.plan, args.game_obj, args.power, args.to)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    return args


def main():
    args = parse_args()
    if not args.verbose:
        logging.disable(logging.WARNING)

    import torch
    from fairdiplomacy.pseudo_orders import PseudoOrders

    if not pathlib.Path(args.model).exists():
        raise SystemExit(f"{args.model} not found. See 'Downloading model files' in README.md")
    if not torch.cuda.is_available():
        raise SystemExit("This requires a GPU and the CUDA build of PyTorch")

    game = args.game_obj
    if not game.get_metadata("phase_minutes"):
        game.set_metadata("phase_minutes", "5")  # Cicero played games with 5-minute turns
    reply_time = add_messages(game, args.to, args.power, args.message)
    game = game_from_view_of(game, args.power)

    model = load_model(args.model, args.top_p)
    model.update_pseudo_orders(game.current_short_phase, args.power, PseudoOrders(args.plan))
    if args.seed is not None:
        torch.manual_seed(args.seed)
    for _ in range(args.n):
        for msg in model.produce_messages(game, args.power, reply_time, recipient=args.to):
            # The model writes line breaks as ~N~
            text = msg["message"].replace(" ~N~ ", "\n").replace("~N~", "\n")
            print(f"{msg['sender']} -> {msg['recipient']}: {text}", flush=True)


if __name__ == "__main__":
    main()
