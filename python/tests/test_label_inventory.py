"""Private planning diagnostics: these tests confer no native root-proof vote."""
import itertools

import discopt.modeling as dm
import pytest
from discopt._source_capture import operation


def model(groups=3, edges=((0, 1, -2), (1, 2, 3)), kind="integer"):
    m = dm.Model()
    x = [getattr(m, kind)(f"x{j}", **({} if kind == "binary" else {"lb": 0, "ub": 1})) for j in range(3 * groups)]
    for i in range(groups):
        m.subject_to(x[3*i] + x[3*i+1] + x[3*i+2] == 1)
    objective = 0 * x[0]
    for a, b, weight in edges:
        for colour in range(3):
            objective = objective + weight * x[3*a+colour] * x[3*b+colour]
    m.minimize(objective)
    return m, x


def partitions(width):
    # Independent quotient cardinality: enumerate all tiny labelled assignments,
    # grouping them by their pairwise equality relations.
    return len({tuple(a[i] == a[j] for i in range(width) for j in range(i))
                for a in itertools.product(range(3), repeat=width)})


@pytest.mark.parametrize("kind", ["integer", "binary"])
@pytest.mark.parametrize("edges", [((0, 1, -2), (1, 2, 3)), (), ((0, 2, -1),)])
def test_original_source_groups_and_complete_state_counts(kind, edges):
    m, _ = model(kind=kind, edges=edges)
    with operation(m, 20) as op:
        assert op.repr.exact_diagonal() is None or not edges
        inventory = op.repr._label_inventory()
        assert inventory["groups"] == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        assert inventory["edges"] == len(edges)
        assert sorted(inventory["order"]) == list(range(3))
        for separator, states in zip(inventory["separators"], inventory["states"]):
            assert separator == sorted(set(separator))
            assert states == partitions(len(separator))
        assert inventory["numeric_table_allocated"] is False
        assert inventory["proof_authority"] is False


@pytest.mark.parametrize("change", ["continuous", "bound", "row", "extra", "unary", "offset", "colour", "square"])
def test_declines_without_root_or_numeric_authority(change):
    m, x = model()
    if change == "continuous":
        x[0].var_type = dm.VarType.CONTINUOUS
    elif change == "bound":
        x[0].ub = 0
    elif change == "row":
        m._constraints[0].rhs = 2.0
    elif change == "extra":
        m.subject_to(x[0] <= 1)
    elif change == "unary":
        m.minimize(m._objective.expression + x[0])
    elif change == "offset":
        m.minimize(m._objective.expression + 1)
    elif change == "colour":
        m.minimize(m._objective.expression + x[0] * x[4])
    elif change == "square":
        m.minimize(0 * (x[0] * x[0]))
    with operation(m, 20) as op:
        assert op.repr._label_inventory() is None
        assert op.repr.exact_status()["refusal"] is None
    assert getattr(m, "_last_solve_result", None) is None


def test_native_inventory_does_not_bypass_final_source_check():
    from discopt._certified_views import SourceRefusal
    m, x = model()
    with pytest.raises(SourceRefusal, match="source changed"):
        with operation(m, 20) as op:
            assert op.repr._label_inventory() is not None
            x[0].ub = 0
    assert getattr(m, "_last_solve_result", None) is None


def test_native_inventory_cannot_renew_an_expired_owner():
    m, _ = model()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(m, 20) as op:
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.begin_exact(0)
            before = op.repr.exact_status()
            for _ in range(2):
                with pytest.raises(RuntimeError, match="Budget"):
                    op.repr._label_inventory()
                after = op.repr.exact_status()
                assert after["refusal"] == "Budget"
                assert {k: v for k, v in after.items() if k != "refusal"} == {k: v for k, v in before.items() if k != "refusal"}
