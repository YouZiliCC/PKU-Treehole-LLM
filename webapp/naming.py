"""
Authentic PKU Treehole anonymous speaker naming rules (verified against #6470462 《树洞黑话手册》).

Rules per thread (#pid):
- Original Poster (OP): always "洞主"
- Commenters in order of first appearance in that thread:
  1..26   : Alice, Bob, Carol, Dave, Eve, Francis, Grace, Hans, Isabella, Jason,
            Kate, Louis, Margaret, Nathan, Olivia, Paul, Queen, Richard, Susan,
            Thomas, Uma, Vivian, Winnie, Xander, Yasmine, Zach
  27..702 : AA, AB, ..., AZ, BA, ..., ZZ (676 two-letter names)
  703+    : you win 1, you win 2, ...
"""

FIRST_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Francis", "Grace", "Hans",
    "Isabella", "Jason", "Kate", "Louis", "Margaret", "Nathan", "Olivia",
    "Paul", "Queen", "Richard", "Susan", "Thomas", "Uma", "Vivian",
    "Winnie", "Xander", "Yasmine", "Zach",
]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def speaker_name_for_index(idx: int) -> str:
    """Return the exact PKU Treehole anonymous name for 0-based commenter index."""
    if idx < 0:
        return "洞主"
    if idx < 26:
        return FIRST_NAMES[idx]
    two_idx = idx - 26
    if two_idx < 26 * 26:
        first = LETTERS[two_idx // 26]
        second = LETTERS[two_idx % 26]
        return f"{first}{second}"
    win_num = two_idx - 26 * 26 + 1
    return f"you win {win_num}"
