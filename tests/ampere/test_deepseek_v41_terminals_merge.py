# Regression test for fork commit 006fdf9a3e9
# ("parser: drop duplicate terminals kwarg in deepseek_v41 variant merge").
#
# Before the fix, ParserEngineConfig replace() received terminals= twice:
# the fork's superset dict and a plain {config.terminals, terminal_overrides}
# merge. Python <=3.13 compiled it last-wins, silently discarding the tolerant
# DSML spellings the fork landed; Python 3.14 turned it into a SyntaxError
# that broke every lazy reasoning-parser import at boot.
#
# Importing the module IS the 3.14 crash regression; the assertions below pin
# that the superset merge (not the plain one) wins, i.e. the variants are
# present exactly as the fix intends.
import pytest

from vllm.parser import deepseek_v41 as v41
from vllm.parser.deepseek_v4 import (
    DSML_TOOL_START as V4_TOOL_START,
    DSML_TOOL_START_VARIANTS as V4_TOOL_START_VARIANTS,
)


@pytest.mark.parametrize("thinking", [False, True])
def test_v41_config_builds_and_keeps_tolerant_terminals(thinking):
    config = v41.deepseek_v41_config(thinking=thinking)

    assert config.name == "deepseek_v41"
    assert config.turn_boundary_tokens == v41.DEEPSEEK_TURN_BOUNDARY_TOKENS

    terminals = config.terminals
    # Canonical spelling stays first (terminal_literal reports it).
    tool_start = tuple(terminals["TOOL_START"])
    assert tool_start[0] == v41.DSML_TOOL_START
    # The fork's tolerant spellings survived the merge — the pre-fix
    # last-wins duplicate dropped exactly these.
    for variant in v41.DSML_TOOL_START_VARIANTS:
        assert variant in tool_start, f"tolerant TOOL_START spelling lost: {variant}"
    # Including the unspaced and V4 spellings the variant list is built from.
    assert "<｜DSML｜calls>" in tool_start
    assert V4_TOOL_START in tool_start
    assert V4_TOOL_START_VARIANTS[0] in tool_start

    # Every other overridden terminal carries its tolerated variants too.
    for name, variants in v41._TOLERATED_VARIANTS.items():
        values = tuple(terminals[name])
        assert values[0] == v41._CANONICAL_TERMINALS[name]
        for variant in variants:
            assert variant in values, f"{name} lost tolerated spelling {variant}"

    # Token-id matching keeps the canonical spelling only (no variants).
    token_id = config.token_id_terminals.get("TOOL_START")
    if token_id is not None:
        spellings = token_id if isinstance(token_id, tuple) else (token_id,)
        assert v41.DSML_TOOL_START in spellings
        assert v41.DSML_TOOL_START_VARIANTS[0] not in spellings


def test_v41_terminals_superset_not_plain_merge():
    # The plain (buggy winner) merge would be {**v4.terminals, overrides}
    # with a single-spelling TOOL_START; the superset must have MORE
    # accepted spellings than the V4 base config for TOOL_START.
    from vllm.parser.deepseek_v4 import deepseek_v4_config

    base = deepseek_v4_config(thinking=False)
    fixed = v41.deepseek_v41_config(thinking=False)
    assert len(tuple(fixed.terminals["TOOL_START"])) > len(
        tuple(base.terminals["TOOL_START"])
    )
