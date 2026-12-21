"""Deterministic one-to-one assignment for segments and material pools."""

from collections.abc import Sequence


def maximum_weight_unique_assignment(
    weights: Sequence[Sequence[int]],
) -> tuple[int, ...]:
    """Return the globally optimal unique material column for each row."""
    rows = tuple(tuple(int(value) for value in row) for row in weights)
    if not rows:
        raise ValueError("weights must contain at least one row")
    column_count = len(rows[0])
    if column_count == 0 or any(len(row) != column_count for row in rows):
        raise ValueError("weights must be a non-empty rectangular matrix")
    row_count = len(rows)
    if column_count < row_count:
        raise ValueError("material columns must be at least segment rows")

    # Encode the final upload-order tie-break as a secondary objective.  The
    # scale makes any one-point primary-score improvement outweigh every tie
    # digit combined, while earlier segment rows receive higher tie priority.
    tie_base = column_count + 1
    primary_scale = tie_base**row_count
    composite = [
        [
            value * primary_scale
            + (column_count - column) * tie_base ** (row_count - row - 1)
            for column, value in enumerate(weight_row)
        ]
        for row, weight_row in enumerate(rows)
    ]
    maximum = max(max(row) for row in composite)
    costs = [[maximum - value for value in row] for row in composite]

    # Rectangular Hungarian algorithm for row_count <= column_count.
    u = [0] * (row_count + 1)
    v = [0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    previous_column = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        matched_row[0] = row
        current_column = 0
        minimum = [None] + [None] * column_count
        used = [False] * (column_count + 1)
        while True:
            used[current_column] = True
            current_row = matched_row[current_column]
            delta = None
            next_column = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                reduced = costs[current_row - 1][column - 1] - u[current_row] - v[column]
                if minimum[column] is None or reduced < minimum[column]:
                    minimum[column] = reduced
                    previous_column[column] = current_column
                if (
                    delta is None
                    or minimum[column] < delta
                    or (minimum[column] == delta and column < next_column)
                ):
                    delta = minimum[column]
                    next_column = column
            if delta is None:
                raise ValueError("assignment matrix has no feasible solution")
            for column in range(column_count + 1):
                if used[column]:
                    u[matched_row[column]] += delta
                    v[column] -= delta
                elif column:
                    minimum[column] -= delta
            current_column = next_column
            if matched_row[current_column] == 0:
                break

        while True:
            prior = previous_column[current_column]
            matched_row[current_column] = matched_row[prior]
            current_column = prior
            if current_column == 0:
                break

    assignment = [-1] * row_count
    for column in range(1, column_count + 1):
        row = matched_row[column]
        if row:
            assignment[row - 1] = column - 1
    if any(column < 0 for column in assignment):
        raise ValueError("assignment matrix has no feasible solution")
    return tuple(assignment)
