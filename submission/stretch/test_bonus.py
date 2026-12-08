import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.json_verifier import verify_quantity
from submission.stretch.objective import dr_grpo_loss


@pytest.mark.parametrize("text,expected", [
    ('{"net_quantity": 0}', 0),
    (' \n{"net_quantity": -17}\t', -17),
    ('{"net_quantity": 22}', 22),
])
def test_accept_integer(text, expected):
    assert verify_quantity(text, expected) == 1.0


@pytest.mark.parametrize("text,expected", [
    ('{"net_quantity": 2, "net_quantity": 7}', 7),
    (r'{"net_quantity": 7, "net_\u0071uantity": 7}', 7),
    ('{"net_quantity": true}', 1),
    ('{"net_quantity": false}', 0),
    ('{"net_quantity": 7}', -7),
    ('{"net_quantity": 7.0}', 7),
    ('{"net_quantity": "7"}', 7),
    ('{"net_quantity": 7, "other": 1}', 7),
    ('{}', 7),
    ('[{"net_quantity": 7}]', 7),
    ('{"net_quantity": 7} trailing', 7),
    ('{"net_quantity": NaN}', 0),
])
def test_reject_invalid_answer(text, expected):
    assert verify_quantity(text, expected) == 0.0


def test_three_normalizations_by_hand():
    losses = [[-1, 99, 99], [1, 1, 1]]
    mask = [[1, 0, 0], [1, 1, 1]]
    assert aggregate_loss(losses, mask, "grpo") == 0
    assert aggregate_loss(losses, mask, "dapo") == 1 / 2
    assert dr_grpo_loss(losses, mask, 4) == 1 / 4
    assert dr_grpo_loss(losses, mask, 8) == 1 / 8


def test_empty_or_masked_sequences():
    assert dr_grpo_loss([], [], 4) == 0
    assert dr_grpo_loss([[5], []], [[0], []], 4) == 0
    assert dr_grpo_loss([[4], []], [[1], []], 4) == 0.5


@pytest.mark.parametrize("losses,mask,limit", [
    ([[1, 2]], [[1, 1]], 1), ([[1]], [[1]], 0), ([[1]], [[1]], True),
    ([[1]], [[2]], 2), ([[1]], [[]], 2),
])
def test_invalid_objective_inputs(losses, mask, limit):
    with pytest.raises(ValueError):
        dr_grpo_loss(losses, mask, limit)
