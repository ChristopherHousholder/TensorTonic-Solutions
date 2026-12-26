def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """

    liberties, groups = set(), set()

    def search(board, coords, groups, liberties):
        x, y = coords
        groups.add((x, y))

        for dx, dy in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
            x1, y1 = x + dx, y + dy

            if not (0 <= x1 < len(board) and
                    0 <= y1 < len(board[0])):
                continue

            if (x1, y1) in groups:
                continue

            if board[x1][y1] == 0:
                liberties.add((x1, y1))

            elif board[x][y] == board[x1][y1]:
                search(board, (x1, y1), groups, liberties)

    if board[row][col] == 0:
        return [], []

    search(board, (row, col), groups, liberties)

    return sorted(groups), sorted(liberties)