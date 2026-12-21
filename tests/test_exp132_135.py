import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exp132_135 import cuts,replay,rank,variants,match


class Frozen(unittest.TestCase):
    def test_confidence(self):
        c=cuts([.99]*4+[.05]*11,[1]*15,[0]*15,list(range(15)))
        self.assertEqual(c,dict(conf=4,hazard=4,margin=15,entropy=15,repeat=15))

    def test_late_cut(self):
        def fetch(first,pos,bans):
            self.assertTrue(first)
            return dict(ids=[1]*3+[0]*12,cuts={'conf':6},p=[.1]*15)
        self.assertEqual(replay(fetch,[1]*130,'conf',.5)['matches'],[3]*8)

    def test_false_rejection(self):
        def fetch(first,pos,bans):
            if first:
                return dict(ids=[1]*15,cuts={'conf':3},p=[.1]*15)
            self.assertEqual((pos,bans),(3,(1,)))
            return dict(ids=[2]*15,cuts={'conf':15},p=[.9]*15)
        self.assertEqual(replay(fetch,[1]*130,'conf',.5)['matches'],[15]+[3]*7)

    def test_accumulate_rejections(self):
        def fetch(first,pos,bans):
            self.assertEqual(pos,0)
            self.assertEqual(bans,tuple(range(len(bans))))
            return dict(ids=[len(bans)]*15,cuts={'conf':0},p=[.05]*15)
        self.assertEqual(replay(fetch,[3]*130,'conf',.1,4)['matches'],[0,0,0,15])

    def test_control(self):
        v=variants([3,5,4],[9]*15,10)
        self.assertEqual(v['later'],[None,5,4])
        self.assertCountEqual(v['shuffled'],v['ordered'])
        self.assertEqual(v['other'],[9]*3)
        self.assertEqual(rank([3,4],5),33)
        self.assertEqual(match([1,2],[1,3]),1)


if __name__=='__main__':
    unittest.main()
