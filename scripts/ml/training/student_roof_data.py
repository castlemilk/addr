"""The student sees only source photographs, the current outline and exclusion geometry."""

from . import section_contact_data as prev

WORK = prev.WORK / "student"
DEST = prev.DEST / "student"
CHIPS = WORK / "photos"
G = 0.125
read, write, digest = prev.read, prev.write, prev.digest
