# --------------------------------------------------------------------------------------
# Copyright (c) 2025-2026, Ators contributors, see git history for details
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# --------------------------------------------------------------------------------------
"""Test observer behavior for ators object"""

import gc

import pytest

from ators import (
    UNSET,
    Ators,
    AtorsChange,
    disable_notifications,
    enable_notifications,
    freeze,
    is_notifications_enabled,
    member,
    observe,
    unobserve,
)


def test_observable_member_indexes_are_shifted():
    class A(Ators, observable=True):
        a = member()
        b = member()

    assert A.a.slot_index in {1, 2}
    assert A.b.slot_index in {1, 2}


def test_non_observable_member_indexes_are_not_shifted():
    class A(Ators):
        a = member()
        b = member()

    assert A.a.slot_index in {0, 1}
    assert A.b.slot_index in {0, 1}


def test_observe_and_unobserve():
    calls = []

    def callback(change):
        calls.append(change)

    class A(Ators, observable=True):
        a: int = member()

    a = A()
    observe(a, "a", callback)

    a.a = 1
    assert len(calls) == 1
    assert isinstance(calls[0], AtorsChange)
    assert calls[0].object is a
    assert calls[0].name == "a"
    assert calls[0].type == "create"
    assert calls[0].oldvalue is UNSET
    assert calls[0].value == 1
    assert calls[0]["object"] is a
    assert calls[0]["name"] == "a"
    assert calls[0]["type"] == "create"
    assert calls[0]["oldvalue"] is UNSET
    assert calls[0]["value"] == 1
    assert not hasattr(calls[0], "member_name")
    assert not hasattr(calls[0], "newvalue")
    with pytest.raises(KeyError):
        calls[0]["unknown"]

    a.a = 2
    assert len(calls) == 2
    assert calls[1].type == "update"
    assert calls[1].oldvalue == 1
    assert calls[1].value == 2

    unobserve(a, "a", callback)
    a.a = 3
    assert len(calls) == 2


def test_observer_notified_when_member_deleted():
    changes = []

    class A(Ators, observable=True):
        a: int = member()

    a = A()
    a.a = 1
    observe(a, "a", changes.append)

    del a.a

    assert len(changes) == 1
    assert changes[0].object is a
    assert changes[0].name == "a"
    assert changes[0].type == "delete"
    assert changes[0].oldvalue == 1
    assert changes[0].value is UNSET

    del a.a
    assert len(changes) == 1


def test_deleting_member_respects_frozen_and_notification_controls():
    changes = []

    class A(Ators, observable=True):
        a: int = member()

    a = A(a=1)
    observe(a, "a", changes.append)
    disable_notifications(a)
    del a.a
    assert changes == []

    a.a = 2
    assert changes == []
    enable_notifications(a)
    freeze(a)

    with pytest.raises(TypeError, match="Cannot modify"):
        del a.a


def test_none_value_is_distinct_from_unset():
    changes = []

    class A(Ators, observable=True):
        a: int | None = member()

    a = A()
    observe(a, "a", changes.append)

    a.a = None

    assert changes[0].oldvalue is UNSET
    assert changes[0].value is None
    assert changes[0].type == "create"


def test_observe_fails_for_non_observable():
    class A(Ators):
        a = member()

    a = A()
    with pytest.raises(TypeError):
        observe(a, "a", lambda c: None)


def test_notification_controls_and_invariant():
    class A(Ators):
        a = member()

    class B(Ators, observable=True):
        a = member()

    a = A()
    b = B()

    assert is_notifications_enabled(a) is False
    assert is_notifications_enabled(b) is True

    disable_notifications(b)
    assert is_notifications_enabled(b) is False

    enable_notifications(b)
    assert is_notifications_enabled(b) is True

    with pytest.raises(TypeError):
        enable_notifications(a)


def test_notifications_disabled_skip_callbacks():
    i = 0

    def callback(change):
        nonlocal i
        i += 1

    class A(Ators, observable=True):
        a = member()

    a = A()
    observe(a, "a", callback)

    disable_notifications(a)
    a.a = 1
    assert i == 0

    enable_notifications(a)
    a.a = 2
    assert i == 1


def test_observer_errors_grouped_after_all_callbacks():
    seen = []

    def fail_1(change):
        seen.append("fail_1")
        raise ValueError("a")

    def fail_2(change):
        seen.append("fail_2")
        raise RuntimeError("b")

    def ok(change):
        seen.append("ok")

    class A(Ators, observable=True):
        a = member()

    a = A()
    observe(a, "a", fail_1)
    observe(a, "a", ok)
    observe(a, "a", fail_2)

    with pytest.raises(ExceptionGroup) as err:
        a.a = 1

    assert seen == ["fail_1", "ok", "fail_2"]
    assert len(err.value.exceptions) == 2
    assert any(isinstance(e, ValueError) for e in err.value.exceptions)
    assert any(isinstance(e, RuntimeError) for e in err.value.exceptions)


def test_bound_method_uses_weakref_and_is_pruned_after_fire():
    calls = []

    def keep_alive(change):
        calls.append("alive")

    class Recorder:
        def cb(self, change):
            calls.append("dead")

    class A(Ators, observable=True):
        a = member()

    a = A()
    observe(a, "a", keep_alive)

    rec = Recorder()
    observe(a, "a", rec.cb)
    del rec
    gc.collect()

    a.a = 1
    assert calls == ["alive"]


def test_dead_bound_method_prunes_empty_observer_entry():
    class Recorder:
        def cb(self, change):
            raise AssertionError("dead observer callback was invoked")

    class A(Ators, observable=True):
        a = member()

    a = A()
    rec = Recorder()
    observe(a, "a", rec.cb)
    del rec
    gc.collect()

    a.a = 1
    a.a = 2


def test_live_bound_method_is_fired_and_can_be_unobserved():
    class Recorder:
        def __init__(self):
            self.calls = []

        def cb(self, change):
            self.calls.append(change.value)

    class A(Ators, observable=True):
        a = member()

    a = A()
    rec = Recorder()
    observe(a, "a", rec.cb)

    a.a = 1
    assert rec.calls == [1]

    unobserve(a, "a", rec.cb)
    a.a = 2
    assert rec.calls == [1]


def test_bound_method_observer_errors_are_grouped():
    class Recorder:
        def cb(self, change):
            raise RuntimeError("bound method failure")

    class A(Ators, observable=True):
        a = member()

    a = A()
    rec = Recorder()
    observe(a, "a", rec.cb)

    with pytest.raises(ExceptionGroup) as err:
        a.a = 1

    assert len(err.value.exceptions) == 1
    assert isinstance(err.value.exceptions[0], RuntimeError)


def test_observer_add_prunes_dead_bound_methods():
    class Recorder:
        def __init__(self):
            self.calls = []

        def cb(self, change):
            self.calls.append(change.value)

    class A(Ators, observable=True):
        a = member()

    a = A()
    dead = Recorder()
    observe(a, "a", dead.cb)
    del dead
    gc.collect()

    live = Recorder()
    observe(a, "a", live.cb)

    a.a = 1
    assert live.calls == [1]


def test_unobserve_dead_bound_method_prunes_it():
    class Recorder:
        def cb(self, change):
            raise AssertionError("dead observer callback was invoked")

    class A(Ators, observable=True):
        a = member()

    a = A()
    rec = Recorder()
    callback = rec.cb
    observe(a, "a", callback)
    del rec
    gc.collect()

    unobserve(a, "a", callback)
    a.a = 1


def test_unobserve_one_of_multiple_bound_methods():
    class Recorder:
        def __init__(self):
            self.calls = []

        def cb(self, change):
            self.calls.append(change.value)

    class A(Ators, observable=True):
        a = member()

    a = A()
    first = Recorder()
    second = Recorder()
    observe(a, "a", first.cb)
    observe(a, "a", second.cb)

    a.a = 1
    assert first.calls == [1]
    assert second.calls == [1]

    unobserve(a, "a", first.cb)
    a.a = 2
    assert first.calls == [1]
    assert second.calls == [1, 2]


def test_observable_is_inherited():
    class A(Ators, observable=True):
        a = member()

    class B(A):
        b = member()

    assert A.a.slot_index == 1
    assert B.a.slot_index >= 1
    assert B.b.slot_index >= 1

    b = B()
    hits = []
    observe(b, "a", lambda change: hits.append(change.value))
    b.a = 5
    assert hits == [5]


def test_observer_not_called_when_value_unchanged():
    calls = []

    def callback(change):
        calls.append(change)

    class A(Ators, observable=True):
        a: int = member()

    a = A()
    observe(a, "a", callback)

    # Setting to a new value triggers the observer
    a.a = 1
    assert len(calls) == 1

    # Setting the exact same object again should not trigger the observer
    val = 1
    a.a = val  # same object (Python caches small ints), no new call
    assert len(calls) == 1

    # Setting a different value triggers again
    a.a = 2
    assert len(calls) == 2


def test_observer_not_called_for_distinct_equal_values():
    calls = []

    class EqualValue:
        def __init__(self, value):
            self.value = value

        def __eq__(self, other):
            return isinstance(other, EqualValue) and self.value == other.value

    class A(Ators, observable=True):
        a = member()

    a = A()
    observe(a, "a", calls.append)

    old = EqualValue(1)
    a.a = old
    a.a = EqualValue(1)

    assert len(calls) == 1
    assert calls[0].oldvalue is UNSET
    assert calls[0].value is old

    a.a = EqualValue(2)
    assert len(calls) == 2
    assert calls[1].oldvalue.value == 1
    assert calls[1].value.value == 2


def test_ordinary_comparison_exception_does_not_interrupt_notification():
    calls = []

    class ComparisonBomb:
        def __eq__(self, other):
            raise ValueError("comparison bomb")

    class A(Ators, observable=True):
        a = member()

    a = A()
    a.a = ComparisonBomb()
    observe(a, "a", calls.append)

    a.a = ComparisonBomb()

    assert len(calls) == 1


@pytest.mark.parametrize(
    "exception_type",
    [KeyboardInterrupt, SystemExit, GeneratorExit],
)
def test_base_exception_comparison_is_propagated_without_notification(exception_type):
    calls = []

    class InterruptingComparison:
        def __eq__(self, other):
            raise exception_type("comparison interrupt")

    class A(Ators, observable=True):
        a = member()

    a = A()
    a.a = InterruptingComparison()
    observe(a, "a", calls.append)

    with pytest.raises(exception_type, match="comparison interrupt"):
        a.a = InterruptingComparison()

    assert calls == []


def test_mixed_base_exception_group_comparison_is_propagated():
    calls = []

    class InterruptingComparison:
        def __eq__(self, other):
            raise BaseExceptionGroup(
                "comparison interrupts",
                [KeyboardInterrupt("stop"), ValueError("also failed")],
            )

    class A(Ators, observable=True):
        a = member()

    a = A()
    a.a = InterruptingComparison()
    observe(a, "a", calls.append)

    with pytest.raises(BaseExceptionGroup, match="comparison interrupts"):
        a.a = InterruptingComparison()

    assert calls == []


def test_interrupt_from_comparison_result_bool_is_propagated():
    calls = []

    class InterruptingBool:
        def __bool__(self):
            raise KeyboardInterrupt("bool interrupt")

    class InterruptingComparison:
        def __eq__(self, other):
            return InterruptingBool()

    class A(Ators, observable=True):
        a = member()

    a = A()
    a.a = InterruptingComparison()
    observe(a, "a", calls.append)

    with pytest.raises(KeyboardInterrupt, match="bool interrupt"):
        a.a = InterruptingComparison()

    assert calls == []


def test_comparison_is_not_run_without_observers():
    comparisons = 0

    class CountingComparison:
        def __eq__(self, other):
            nonlocal comparisons
            comparisons += 1
            return True

    class A(Ators, observable=True):
        a = member()

    a = A()
    a.a = CountingComparison()
    a.a = CountingComparison()

    assert comparisons == 0

    b = A()
    b.a = CountingComparison()
    observe(b, "a", lambda change: None)
    disable_notifications(b)
    b.a = CountingComparison()

    assert comparisons == 0


def test_observer_exception_in_callback():
    """Test that observer exception is raised to caller."""

    def failing_callback(change):
        raise ValueError("callback error")

    class A(Ators, observable=True):
        a: int = member()

    a = A()
    observe(a, "a", failing_callback)

    # Setting value should propagate the callback exception
    with pytest.raises(ExceptionGroup) as exc:
        a.a = 42

    # Verify the exception group contains the callback error
    assert any(isinstance(e, ValueError) for e in exc.value.exceptions)


def test_multiple_observer_exceptions_grouped():
    """Test that multiple observer exceptions are grouped."""
    calls = []

    def failing_callback1(change):
        calls.append("callback1")
        raise ValueError("error1")

    def failing_callback2(change):
        calls.append("callback2")
        raise RuntimeError("error2")

    class A(Ators, observable=True):
        a: int = member()

    a = A()
    observe(a, "a", failing_callback1)
    observe(a, "a", failing_callback2)

    # Both callbacks should be called, and both exceptions grouped
    with pytest.raises(ExceptionGroup) as exc:
        a.a = 99

    assert len(calls) == 2
    assert len(exc.value.exceptions) == 2
    assert any(isinstance(e, ValueError) for e in exc.value.exceptions)
    assert any(isinstance(e, RuntimeError) for e in exc.value.exceptions)


def test_observer_with_type_validated_member():
    """Test observer notification on type-validated member."""
    calls = []

    def callback(change):
        calls.append(change)

    class A(Ators, observable=True):
        value: int = member()

    a = A()
    observe(a, "value", callback)

    # Valid value change
    a.value = 42
    assert len(calls) == 1
    assert calls[0].object is a
    assert calls[0].name == "value"

    # Invalid type should raise before observer is called
    with pytest.raises((TypeError, ValueError)):
        a.value = "invalid"

    # Observer should not be called for failed validation
    assert len(calls) == 1
