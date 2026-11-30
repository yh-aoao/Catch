"""Pure comparison bookkeeping checks; no environment, renderer, or policy."""
import unittest
from .paired_audit import compare_records

def row(i,success=False,hash='same',caught=True):
    return dict(episode=i,seed=100+i,stable_catch=caught,handoff=dict(paired_state_sha256=hash),release_anywhere=success)

class Checks(unittest.TestCase):
    def test_teacher_only(self):
        d=compare_records({'student':[row(0)],'teacher-auto':[row(0,True)],'teacher-throw':[row(0,True)]})
        self.assertEqual(d['matched_catches'],1)
        self.assertEqual(d['student_teacher_matrix'],{'teacher_only':1})
    def test_mismatch_excluded(self):
        d=compare_records({'student':[row(0)],'teacher-auto':[row(0,True,hash='different')]})
        self.assertEqual(d['matched_catches'],0);self.assertEqual(d['unmatched_state_episodes'],[0])
    def test_no_catch_not_failure_of_throwing(self):
        d=compare_records({'student':[row(0,caught=False)],'teacher-auto':[row(0,caught=False)]})
        self.assertEqual(d['episodes_without_catch_in_all_branches'],[0])
        self.assertIsNone(d['active_release_given_matched_catch']['student'])
    def test_missing_hash_excluded(self):
        d=compare_records({'student':[row(0,hash=None)],'teacher-auto':[row(0,hash=None)]})
        self.assertEqual(d['matched_catches'],0)

if __name__=='__main__':unittest.main()
