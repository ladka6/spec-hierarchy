import sys
import unittest
from pathlib import Path
import random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exp131 import oracle,decode,confidence_policy,study

class TestOracle(unittest.TestCase):
    def test_zero_retry(self):
        def probe(initial,pos,bans):
            return decode(([3,2,1], [1]*14,0),bans,[1]*15)
        self.assertEqual(oracle(probe,False,True,3)['matches'],[0,0,15])
        self.assertEqual(oracle(probe,False,False,3)['matches'],[0,0,0])

    def test_earlier(self):
        def probe(initial,pos,bans):
            return (4 if initial else 12 if pos==2 else 0),9,2
        self.assertEqual(oracle(probe,True,False,2)['matches'],[4,14])
        self.assertEqual(oracle(probe,False,False,2)['matches'],[4,4])

    def test_late(self):
        def probe(initial,pos,bans):
            self.assertTrue(initial)
            return 3,99,4
        self.assertEqual(confidence_policy(probe)['matches'],[3]*8)

    def test_clean(self):
        result=study(lambda *args:(15,None,15))
        for policy in result.values():
            self.assertEqual(policy['matches'],list(range(15,121,15)))

    def test_exhaustive(self):
        for seed in range(12):
            rng=random.Random(seed)
            truth=[rng.randrange(4) for _ in range(100)]
            def probe(initial,pos,bans):
                wrong=next(t for t in range(10) if t not in bans and t!=truth[pos])
                length=(seed+pos*3+len(bans)+int(initial))%5
                return length,wrong if not length else 99,2
            def brute(initial,pos,bans,left):
                e,w,_=probe(initial,pos,bans)
                best=pos+e
                if left>1:
                    for k in range(1,e):
                        best=max(best,brute(False,pos+k,(),left-1))
                    b=tuple(sorted((() if e else bans)+(w,)))
                    best=max(best,brute(False,pos+e,b,left-1))
                return best
            self.assertEqual(oracle(probe,True,True,5)['matches'],
                             [brute(True,0,(),i) for i in range(1,6)])

if __name__=='__main__':
    unittest.main()
