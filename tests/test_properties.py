"""Property-based tests (Hypothesis): invariants that must hold for every input, not just examples.

Runs are derandomised and keep no example database, so the suite is reproducible and leaves no files.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.common import ALLOWED_CONFIG_KEYS, CheckpointError, validate_config, wilson
from agent.model import NEG, gate_logq
from dashboard import data
from live.obs_builder import CARD_IDS, CARD_META, COST_TOLERANCE, KING_ID, G, build_mask, build_obs, sanitize_state
from sim.env import COLS, N_ACTIONS, OBS_DIM, ROWS, SLOTS, TILES, decode_action, encode_action

PROP = settings(max_examples=80, deadline=None, database=None, derandomize=True)
MODEL_PROP = settings(max_examples=25, deadline=None, database=None, derandomize=True)

scalars = st.none() | st.booleans() | st.integers(-(10**6), 10**6) | st.floats(allow_nan=True) | st.text(max_size=8)
junk = st.recursive(
    scalars, lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=6), inner, max_size=4)
)
cards = st.sampled_from(CARD_IDS)
unit = st.fixed_dictionaries(
    {"card": cards | junk, "side": st.sampled_from(["my", "enemy", "?"]), "x": scalars, "y": scalars, "hp": scalars}
)
perceived = st.fixed_dictionaries(
    {},
    optional={
        "elixir": scalars,
        "time": scalars,
        "hand": st.lists(cards | junk, max_size=6) | junk,
        "next_card": cards | junk,
        "towers": st.fixed_dictionaries({}, optional={"my": junk, "enemy": st.lists(scalars, max_size=4)}) | junk,
        "units": st.lists(unit | junk, max_size=80) | junk,
    },
)
hp3 = st.lists(st.floats(0, 1), min_size=3, max_size=3)
game_state = st.fixed_dictionaries(
    {
        "elixir": st.floats(0, 10),
        "time": st.floats(0, 300),
        "hand": st.lists(st.none() | cards, min_size=4, max_size=4),
        "towers": st.fixed_dictionaries({"my": hp3, "enemy": hp3}),
    }
)


def test_every_action_index_round_trips_through_slot_column_row():
    assert decode_action(0) is None
    seen = set()
    for action in range(1, N_ACTIONS):
        slot, col, row = decode_action(action)
        assert 0 <= slot < SLOTS
        assert 0 <= col < COLS
        assert 0 <= row < ROWS
        assert encode_action(slot, col, row) == action
        seen.add((slot, col, row))
    assert len(seen) == SLOTS * TILES == N_ACTIONS - 1


@PROP
@given(st.integers(0, SLOTS - 1), st.integers(0, COLS - 1), st.integers(0, ROWS - 1), st.integers(max_value=0))
def test_encode_then_decode_is_the_identity_and_non_positive_indices_mean_wait(slot, col, row, non_positive):
    assert decode_action(encode_action(slot, col, row)) == (slot, col, row)
    assert decode_action(non_positive) is None


@PROP
@given(perceived | junk)
def test_observation_is_fixed_length_finite_and_in_range_for_any_perception(p):
    obs = build_obs(p)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    ents = obs[:G].reshape(-1, 6)
    assert ((ents[:, 0] >= 0) & (ents[:, 0] <= KING_ID) & (ents[:, 0] == np.round(ents[:, 0]))).all()
    assert np.isin(ents[:, [1, 5]], (0.0, 1.0)).all()
    assert ((ents[:, 2:5] >= 0) & (ents[:, 2:5] <= 1)).all()
    assert (ents[ents[:, 5] == 0] == 0).all()  # padding rows are all zero
    assert ((obs[G : G + 10] >= 0) & (obs[G : G + 10] <= 1)).all()
    assert np.isin(obs[G + 10 :], np.arange(len(CARD_IDS) + 1)).all()
    clean = sanitize_state(p)
    assert sanitize_state(clean) == clean
    assert np.array_equal(build_obs(clean), obs)


@PROP
@given(game_state)
def test_mask_never_offers_a_card_that_costs_more_elixir_than_available(state):
    obs = build_obs(state)
    mask = build_mask(obs)
    elixir = float(obs[G]) * 10
    assert mask.shape == (N_ACTIONS,)
    assert mask[0]
    for slot, card in enumerate(state["hand"]):
        tiles = mask[1 + slot * TILES : 1 + (slot + 1) * TILES].reshape(ROWS, COLS)
        if card is None or CARD_META[card]["cost"] > elixir + COST_TOLERANCE:
            assert not tiles.any()
        elif CARD_META[card]["kind"] == "spell":
            assert tiles.all()
        else:
            assert tiles[17:].all()  # my half is always open
            assert not tiles[15:17].any()  # never in the river
            assert tiles[:15].any() == bool((obs[G + 7 : G + 9] <= 0).any())  # enemy side needs a fallen tower


@PROP
@given(st.integers(0, 10**6).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))), st.floats(0.1, 5))
def test_wilson_interval_is_ordered_inside_the_unit_interval_and_contains_the_rate(wins_n, z):
    wins, n = wins_n
    lo, hi = wilson(wins, n, z)
    if n == 0:
        assert (lo, hi) == (0.0, 0.0)
        return
    eps = 1e-12
    assert -eps <= lo <= wins / n + eps
    assert wins / n - eps <= hi <= 1 + eps
    wider = wilson(wins, n, z * 2)
    assert wider[1] - wider[0] >= hi - lo - eps


@settings(max_examples=120, deadline=None, database=None, derandomize=True)
@given(junk | st.dictionaries(st.sampled_from(sorted(ALLOWED_CONFIG_KEYS)) | st.text(max_size=5), scalars, max_size=5))
def test_config_validation_either_accepts_or_raises_its_declared_error(config):
    try:
        accepted = validate_config(config)
    except CheckpointError:
        return  # the declared error; anything else propagates and fails the test
    assert accepted == config
    assert set(accepted) <= ALLOWED_CONFIG_KEYS
    assert accepted.get("d", 128) % accepted.get("heads", 4) == 0


@PROP
@given(
    st.lists(st.floats(-20, 20), min_size=5, max_size=5),
    st.lists(st.booleans(), min_size=4, max_size=4),
    st.sampled_from([0.1, 0.3, 1.0, 3.0]),
)
def test_decision_log_probabilities_are_a_distribution_over_the_legal_choices(logits, legal, temp):
    gate = torch.tensor([logits])
    gate[0, 1:][~torch.tensor(legal)] = NEG
    probs = gate_logq(gate, wait_temp=temp, card_temp=temp).exp()[0]
    assert math.isclose(float(probs.sum()), 1.0, abs_tol=1e-4)
    assert (probs >= 0).all()
    assert (probs[1:][~torch.tensor(legal)] == 0).all()
    if not any(legal):
        assert probs[0] == 1.0


@MODEL_PROP
@given(st.integers(0, 2**32 - 1), st.booleans())
def test_policy_only_ever_chooses_a_legal_action(policy, seed, greedy):
    rng = np.random.default_rng(seed)
    mask = np.zeros((4, N_ACTIONS), bool)
    mask[:, 0] = True
    for row in mask:
        for slot in np.flatnonzero(rng.random(SLOTS) < 0.5):
            row[1 + slot * TILES + rng.choice(TILES, size=rng.integers(1, 40), replace=False)] = True
    obs = torch.from_numpy(rng.random((4, OBS_DIM), dtype=np.float32))
    obs[:, G + 10 :] = torch.from_numpy(rng.integers(0, len(CARD_IDS) + 1, (4, 5))).float()
    obs[:, 0:G:6] = obs[:, G + 10 : G + 11]  # entity type ids must be integers the embedding knows
    torch.manual_seed(seed)
    actions, probs, conf = policy.act(obs, torch.from_numpy(mask), greedy=greedy)
    assert mask[np.arange(4), actions.numpy()].all()
    assert torch.allclose(probs.sum(1), torch.ones(4), atol=1e-4)
    assert ((conf >= 0) & (conf <= 1)).all()


@PROP
@given(junk | st.dictionaries(st.sampled_from(["ts", "action", "hand", "probs", "tile", "stream", "elixir"]), junk))
def test_live_state_sanitiser_never_raises_and_is_idempotent(state):
    clean = data.sanitize_live_state(state)
    if clean is None:
        return
    assert math.isfinite(clean["ts"])
    assert data.sanitize_live_state(clean) == clean
    json.dumps(clean)
    if "action" in clean:
        assert 0 <= clean["action"] < N_ACTIONS


@PROP
@given(st.text(max_size=40) | st.from_regex(r"https?://(127\.0\.0\.1|localhost|evil\.example)(:\d{1,6})?(/\S*)?"))
def test_stream_urls_are_rebuilt_from_local_parts_or_dropped(url):
    safe = data.safe_stream_url(url)
    assert safe is None or re.fullmatch(r"https?://(127\.0\.0\.1|localhost)(:\d{1,5})?", safe)
