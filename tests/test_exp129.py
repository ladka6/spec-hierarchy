import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exp129_loop import starts,measure,SPAN,LAGS

class TestLoop(unittest.TestCase):
    def test_audit_edges(self):
        bad=[False]*(18+SPAN)
        self.assertEqual(starts(18,bad),[18])
        for j in (18,len(bad)-1):
            flags=bad.copy()
            flags[j]=True
            self.assertEqual(starts(18,flags),[])
        self.assertEqual(starts(18,bad[:-1]),[])

    def test_no_free_bonus(self):
        def perfect(model,a,g):
            self.assertGreaterEqual(a-g,20)
            self.assertLessEqual(a+15,20+SPAN)
            return 15
        row=measure(20,perfect)
        for arm in row['loops'].values():
            self.assertEqual([x['distance'] for x in arm],list(range(15,121,15)))
            self.assertFalse(any(x['supplied'] for x in arm))
        self.assertEqual(row['loops']['cap16'][-1]['lag'],16)
        self.assertEqual(row['free']['15'],[15]*8)

    def test_oracle_and_stop(self):
        r=measure(20,lambda m,a,g: 4 if a==20 else 1)
        self.assertEqual(r['free']['4'],[4,1])
        self.assertEqual(r['free']['8'],[4])
        self.assertEqual([v['distance'] for v in r['loops']['lag']],list(range(5,21,2)))
        self.assertTrue(all(v['lag']==0 for v in r['loops']['fresh']))

    def test_fixed_endpoint(self):
        r=measure(30,lambda m,a,g: int(a==126 and g>16))
        self.assertEqual(r['sweep']['lag'],[int(g>16) for g in LAGS])
        self.assertEqual(r['fixed']['orig'],[0]*7+[1])

if __name__=='__main__':
    unittest.main()
