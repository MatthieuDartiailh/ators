# --------------------------------------------------------------------------------------
# Copyright (c) 2025-2026, Ators contributors, see git history for details
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# --------------------------------------------------------------------------------------
"""Tests for ordered NotifyingMap behavior."""

from typing import ForwardRef

import pytest

from ators import (
    Ators,
    ContainerChange,
    ContainerOperation,
    NotifyingMap,
    disable_notifications,
    enable_notifications,
    member,
    observe,
)


class _ObservableNotifyingMapOwner(Ators, observable=True):
    items: NotifyingMap[str, int] = member()


class _BareObservableNotifyingMapOwner(Ators, observable=True):
    items: NotifyingMap = member()


class _CoercedNotifyingMapOwner(Ators, observable=True):
    items: NotifyingMap[str, int] = member().coerce_init()


class _ForwardNotifyingMapOwner(Ators, observable=True):
    items: ForwardRef("NotifyingMap[str, int]") = member()


class _GenericNotifyingMapOwner[K, V](Ators, observable=True):
    items: NotifyingMap[K, V] = member()


def test_bare_notifying_map_annotation_in_valid_position():
    obj = _BareObservableNotifyingMapOwner(items={"a": 1, "b": "two"})

    assert list(obj.items.items()) == [("a", 1), ("b", "two")]
    obj.items.add("c", 3)
    assert list(obj.items.items()) == [("a", 1), ("b", "two"), ("c", 3)]


def test_notifying_map_public_views_repr_del_and_pop_paths():
    obj = _ObservableNotifyingMapOwner(items={"a": 1, "b": 2})

    assert obj.items.keys() == ["a", "b"]
    assert obj.items.values() == [1, 2]
    assert obj.items.items() == [("a", 1), ("b", 2)]
    assert repr(obj.items) == "NotifyingMap({'a': 1, 'b': 2})"
    assert obj.items.pop("missing", 99) == 99
    with pytest.raises(KeyError):
        obj.items.pop("missing")

    del obj.items["a"]
    assert list(obj.items) == ["b"]
    with pytest.raises(KeyError):
        del obj.items["missing"]


def test_notifying_map_update_setdefault_and_move_before_paths():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})

    obj.items.update({"b": 2})
    obj.items.update([("c", 3)])
    obj.items.update(d=4)
    assert list(obj.items) == ["a", "b", "c", "d"]

    assert obj.items.setdefault("a", 99) == 1
    assert obj.items.setdefault("e", 5) == 5
    assert list(obj.items) == ["a", "b", "c", "d", "e"]

    obj.items.move("a", "c")
    assert list(obj.items) == ["b", "a", "c", "d", "e"]
    obj.items.move("a", "a")
    assert list(obj.items) == ["b", "a", "c", "d", "e"]


def test_notifying_map_update_from_mapping_protocol():
    class MappingProtocol:
        def keys(self):
            return ["a", "b"]

        def __getitem__(self, key):
            return {"a": 1, "b": 2}[key]

    obj = _ObservableNotifyingMapOwner(items={})
    obj.items.update(MappingProtocol())
    assert list(obj.items.items()) == [("a", 1), ("b", 2)]


def test_forward_and_generic_notifying_map_annotations():
    forward = _ForwardNotifyingMapOwner(items={"a": 1})
    assert list(forward.items.items()) == [("a", 1)]
    forward.items["b"] = 2
    assert list(forward.items.items()) == [("a", 1), ("b", 2)]

    generic = _GenericNotifyingMapOwner[str, int](items={"a": 1})
    assert list(generic.items.items()) == [("a", 1)]
    generic.items["b"] = 2
    assert list(generic.items.items()) == [("a", 1), ("b", 2)]
    with pytest.raises(TypeError):
        generic.items["bad"] = "bad"


def test_coerced_notifying_map_member():
    obj = _CoercedNotifyingMapOwner(items={"a": "1", "b": "2"})

    assert list(obj.items.items()) == [("a", 1), ("b", 2)]
    with pytest.raises(TypeError):
        obj.items["c"] = "3"


def test_notifying_map_direct_batch_api_and_assignment_clone():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})
    changes = []
    observe(obj, "items", changes.append)

    obj.items.begin_batch_notifications()
    obj.items["b"] = 2
    obj.items.move("b", None)
    obj.items.end_batch()

    assert len(changes) == 1
    assert len(changes[0].operations) == 2

    other = _ObservableNotifyingMapOwner(items=obj.items)
    assert list(other.items.items()) == [("a", 1), ("b", 2)]
    assert other.items is not obj.items


def test_container_operation_reprs_and_payload_properties():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})
    changes = []
    observe(obj, "items", changes.append)

    obj.items["b"] = 2
    obj.items["a"] = 10
    obj.items.move("b", None)
    del obj.items["a"]

    operations = [operation for change in changes for operation in change.operations]
    assert repr(operations[0]).startswith("Added(index=")
    assert operations[0].index == 1
    assert operations[0].payload == ("b", 2)
    assert repr(operations[1]).startswith("Replaced(index=")
    assert operations[1].index == 0
    assert operations[1].old_value == ("a", 1)
    assert operations[1].new_value == ("a", 10)
    assert repr(operations[2]).startswith("Moved(from_index=")
    assert operations[2].from_index == 1
    assert operations[2].to_index == 1
    assert operations[2].payload == ("b", 2)
    assert repr(operations[3]).startswith("Removed(old_index=")
    assert operations[3].old_index == 0
    assert operations[3].payload == ("a", 10)


def test_notifying_map_add_move_remove_preserve_order():
    obj = _ObservableNotifyingMapOwner(items={})

    obj.items.add("a", 1)
    obj.items.add("b", 2)
    obj.items.add("c", 3, before="b")

    assert list(obj.items) == ["a", "c", "b"]
    assert list(obj.items.keys()) == ["a", "c", "b"]
    assert list(obj.items.values()) == [1, 3, 2]
    assert obj.items["b"] == 2

    obj.items.move("a", None)
    assert list(obj.items) == ["c", "b", "a"]

    assert obj.items.remove("c") == 3
    assert list(obj.items) == ["b", "a"]

    with pytest.raises(KeyError):
        obj.items.remove("missing")


def test_notifying_map_emits_change_events_and_batches():
    obj = _ObservableNotifyingMapOwner(items={})
    changes = []
    observe(obj, "items", changes.append)

    obj.items.add("a", 1)
    obj.items.add("b", 2)

    assert len(changes) == 2
    assert isinstance(changes[0], ContainerChange)
    assert changes[0].type == "container"
    assert changes[0]["type"] == "container"
    assert list(changes[0].value) == ["a"]
    assert isinstance(changes[0].operations[0], ContainerOperation.Added)
    assert changes[0].operations[0].payload == ("a", 1)
    assert list(changes[1].value) == ["a", "b"]

    with obj.items.batched_notifications():
        obj.items.move("a", None)
        obj.items.remove("b")

    assert len(changes) == 3
    assert isinstance(changes[-1], ContainerChange)
    assert list(changes[-1].value) == ["a"]


def test_notifying_map_setitem_existing_key_emits_replaced_operation():
    obj = _ObservableNotifyingMapOwner(items={"a": 1, "b": 2})
    changes = []

    observe(obj, "items", changes.append)
    obj.items["a"] = 10

    assert list(obj.items) == ["a", "b"]
    assert obj.items["a"] == 10
    assert len(changes) == 1
    assert type(changes[0]) is ContainerChange
    assert len(changes[0].operations) == 1
    operation = changes[0].operations[0]
    assert isinstance(operation, ContainerOperation.Replaced)
    assert operation.index == 0
    assert operation.old_value == ("a", 1)
    assert operation.new_value == ("a", 10)


def test_notifying_map_setitem_missing_key_appends_to_end():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})
    changes = []

    observe(obj, "items", changes.append)
    obj.items["b"] = 2

    assert list(obj.items) == ["a", "b"]
    assert obj.items["b"] == 2
    assert len(changes) == 1
    assert type(changes[0]) is ContainerChange
    assert len(changes[0].operations) == 1
    operation = changes[0].operations[0]
    assert isinstance(operation, ContainerOperation.Added)
    assert operation.index == 1
    assert operation.payload == ("b", 2)


def test_notifying_map_get_returns_default_for_missing_key():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})

    assert obj.items.get("missing", 99) == 99
    assert obj.items.get("a") == 1


def test_notifying_map_setdefault_appends_missing_key():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})
    changes = []

    observe(obj, "items", changes.append)

    assert obj.items.setdefault("b", 2) == 2
    assert list(obj.items) == ["a", "b"]
    assert len(changes) == 1
    assert isinstance(changes[0].operations[0], ContainerOperation.Added)
    assert changes[0].operations[0].payload == ("b", 2)


def test_notifying_map_update_appends_new_entries_in_order():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})
    changes = []

    observe(obj, "items", changes.append)

    obj.items.update({"b": 2}, c=3)

    assert list(obj.items) == ["a", "b", "c"]
    assert len(changes) == 2
    assert isinstance(changes[0].operations[0], ContainerOperation.Added)
    assert isinstance(changes[1].operations[0], ContainerOperation.Added)


def test_notifying_map_pop_removes_and_returns_value():
    obj = _ObservableNotifyingMapOwner(items={"a": 1, "b": 2})
    changes = []

    observe(obj, "items", changes.append)

    assert obj.items.pop("b") == 2
    assert list(obj.items) == ["a"]
    assert len(changes) == 1
    assert isinstance(changes[0].operations[0], ContainerOperation.Removed)
    assert changes[0].operations[0].payload == ("b", 2)


def test_notifying_map_membership_and_len_reflect_ordered_keys():
    obj = _ObservableNotifyingMapOwner(items={"a": 1, "b": 2})

    assert len(obj.items) == 2
    assert "a" in obj.items
    assert "b" in obj.items
    assert "c" not in obj.items


def test_notifying_map_getitem_missing_key_raises_keyerror():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})

    with pytest.raises(KeyError):
        _ = obj.items["missing"]


def test_notifying_map_add_duplicate_key_raises_keyerror():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})

    with pytest.raises(KeyError):
        obj.items.add("a", 2)


def test_notifying_map_add_before_missing_key_raises_keyerror():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})

    with pytest.raises(KeyError):
        obj.items.add("b", 2, before="missing")


def test_notifying_map_move_missing_or_same_key_behaves_as_contract():
    obj = _ObservableNotifyingMapOwner(items={"a": 1, "b": 2})

    with pytest.raises(KeyError):
        obj.items.move("missing", None)

    with pytest.raises(KeyError):
        obj.items.move("a", "missing")

    order_before = list(obj.items)
    obj.items.move("a", "a")
    assert list(obj.items) == order_before


def test_notifying_map_batch_buffer_is_shared_across_mutations():
    obj = _ObservableNotifyingMapOwner(items={})
    changes = []
    observe(obj, "items", changes.append)

    with obj.items.batched_notifications():
        obj.items.add("a", 1)
        obj.items.add("b", 2, before="a")
        obj.items.move("b", None)

    assert len(changes) == 1
    assert isinstance(changes[0], ContainerChange)
    assert list(changes[0].value) == ["a", "b"]
    assert len(changes[0].operations) == 3


def test_notifying_map_respects_parent_notification_controls():
    obj = _ObservableNotifyingMapOwner(items={"a": 1})
    changes = []
    observe(obj, "items", changes.append)

    disable_notifications(obj)
    with obj.items.batched_notifications():
        obj.items.add("b", 2)
        obj.items.add("c", 3)

    enable_notifications(obj)
    obj.items.add("d", 4)

    assert len(changes) == 1
    assert list(changes[0].value) == ["a", "b", "c", "d"]


def test_notifying_map_forbidden_in_non_observable_class():
    with pytest.raises(TypeError):

        class _NonObservable(Ators, observable=False):
            items: NotifyingMap[str, int] = member()


def test_notifying_map_rejects_nested_usage():
    with pytest.raises(TypeError):

        class _Nested(Ators, observable=True):
            items: list[NotifyingMap[str, int]] = member()


def test_bare_notifying_map_rejects_nested_usage():
    with pytest.raises(TypeError):

        class _Nested(Ators, observable=True):
            items: list[NotifyingMap] = member()
