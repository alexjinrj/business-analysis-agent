"""Where an imported order stands in its process: shared by the simulator and the operating
model, so both read the same data the same way."""

from __future__ import annotations

from domain.process.definitions import ProcessDefinition
from domain.process.order_status import step_done_statuses


def resume_step(definition: ProcessDefinition, current_node_id: str, status: str) -> str | None:
    """The step an order continues from, or None if it has nothing left to do.

    An order's current node is the step it reached. If its status says that step is finished
    (``approved``, ``shipped``, ``received``, ``invoiced``; see
    ``order_status.step_done_statuses``), its effects are in the data and the order continues
    with the next step. Otherwise the step is still to do (``open`` at receive_order,
    ``backlog`` at allocate_inventory).
    """

    current = current_node_id or definition.initial_activity_id
    if current not in {activity.id for activity in definition.activities}:
        current = definition.initial_activity_id
    activity = definition.activity(current)
    if status not in step_done_statuses(definition.primary_object_type):
        return current
    if not activity.next:
        return None  # terminal step done
    if len(activity.next) == 1 and not activity.next[0].conditions:
        return activity.next[0].target
    return current  # branching step: let the step decide where to go


def allocation_window(definition: ProcessDefinition) -> set[str]:
    """Steps after the stock gate up to the step that consumes the reservation."""

    ids = [activity.id for activity in definition.activities]
    gate = next(
        (i for i, a in enumerate(definition.activities)
         if any(op.wait_if_insufficient for op in a.operations)),
        None,
    )
    release = next(
        (i for i, a in enumerate(definition.activities)
         if any(op.operation == "decrease" and op.target.endswith(".quantity_reserved")
                for op in a.operations)),
        None,
    )
    if gate is None or release is None or release <= gate:
        return set()
    return set(ids[gate + 1 : release + 1])


def holds_reservation(definition: ProcessDefinition, current_node_id: str, status: str) -> bool:
    """True for an order past the stock gate whose stock has not left yet: it holds stock."""

    return resume_step(definition, current_node_id, status) in allocation_window(definition)
