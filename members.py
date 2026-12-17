"""Group members. Edit ONLY this file if a name must be corrected.

Every plot, table, console log, UI screen and report figure prints stamp(MEMBERS).
CMS IDs are passed to oel_instance.make_instance() (order does not matter: the
instructor script sorts them), so the instance depends only on these four IDs.
"""
from oel_instance import stamp as _stamp

# (full name, CMS ID, rank shown on the CMS roster)
ROSTER = [
    ("Muhammad Mohid Mughal", "486681", "ASC"),
    ("Ahmed Javed",           "466570", "NC"),
    ("Sabahat Ul Hasan",      "462050", "NC"),
    ("Danyal Munib",          "461284", "NC"),
]
MEMBERS = [(name, cms) for name, cms, _ in ROSTER]
CMS_IDS = [cms for _, cms in MEMBERS]
COURSE = "CS-370 Artificial Intelligence, Open Ended Lab, Fall 2026"


def stamp():
    """One-line stamp: full name and CMS ID of every member (instructor helper)."""
    return _stamp(MEMBERS)
