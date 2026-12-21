from pathlib import Path
import sys
import unittest
import tempfile
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exp130 import plan, terminal, read_split, measure, summarize


class Matched(unittest.TestCase):
    def test_schedule(self):
        for size in (16,20,24,32,55,80,112,384):
            for seed in range(50):
                blocks = plan(30,30+size,seed)
                self.assertEqual(blocks,plan(30,30+size,seed))
                for a,c,g in blocks:
                    self.assertLess(a+15,30+size)
                    self.assertGreaterEqual(a-g,30)
                    self.assertTrue(0<=c<=min(16,g)<=g<=96)
                    self.assertEqual(c==0,g==0)
                    if g<=16:
                        self.assertEqual(c,g)

    def test_intermediate_error(self):
        # Spending a second call can lose correct tokens from the first tail.
        self.assertEqual(terminal(100,lambda m,a,g:12 if not g else 1,4),[12]+[5]*7)
        self.assertEqual(terminal(100,lambda m,a,g:0,4),[0]*8)

    def test_full_tail(self):
        self.assertEqual(terminal(100,lambda *args:15,8),[15+8*j for j in range(8)])

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'prompts.json').write_text(json.dumps(dict(train=[[1]],test=[[1]])))
            with self.assertRaisesRegex(ValueError,'overlap'):
                read_split(root,'test')

    def test_matching_original(self):
        def score(key,a,g):
            return 7 if key=='orig' else 3
        self.assertEqual(terminal(100,score,4)[0],measure(100,score)['first'])


if __name__=='__main__':
    unittest.main()
