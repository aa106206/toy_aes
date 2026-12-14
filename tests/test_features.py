import unittest
import numpy as np
import pandas as pd
from src.features import Features, hand_features
from src.train import prediction_frame
from evaluate import score, TRAITS


class FeatureTests(unittest.TestCase):
    def test_target_columns_do_not_enter_features(self):
        row={'text':'물이 끓는 이유는 열 때문이다. 100도에서 끓는다.',
             'prompt':'물이 끓는 이유를 설명하세요.', 'keywords':['물','열'],
             'expression_2':1, 'content_2':1, 'id':'a', 'prompt_id':'P01'}
        before=hand_features(row, True)
        row.update(expression_2=5,content_2=5,id='other',prompt_id='P60',
                   expression_2_raters=[1,5],content_2_raters=[5,5])
        np.testing.assert_array_equal(before,hand_features(row,True))

    def test_vocabulary_fits_only_train(self):
        train=pd.DataFrame({'text':['가나다 가나다','나다라 나다라','가다라 가다라'],
                            'prompt':['가나다']*3,'keywords':[['가']]*3})
        val=pd.DataFrame({'text':['ΩΩΩ'], 'prompt':['Ω'], 'keywords':[['Ω']]})
        cfg={'analyzer':'char','ngram_min':1,'ngram_max':2,'min_df':1,
             'max_features':100,'svd':2,'surface':True,'relations':True}
        f=Features(cfg)
        f.fit_transform(train)
        old=dict(f.vec.vocabulary_)
        f.transform(val)
        self.assertEqual(old,f.vec.vocabulary_)
        self.assertFalse(any('Ω' in k for k in old))

    def test_official_scoring_alignment_and_half_up_rounding(self):
        df=pd.DataFrame({'id':['a','b','c'],'expression_2':[1.,3.,5.],
                         'content_2':[1.,3.,5.],
                         'expression_2_raters':[[1,1],[3,3],[5,5]],
                         'content_2_raters':[[1,1],[3,3],[5,5]]})
        pred=prediction_frame(df,np.array([[1.,1.],[2.5,2.5],[5.,5.]]))
        res=score(df,pred.iloc[::-1])
        for trait in TRAITS:
            self.assertEqual(res[trait]['qwk'],1.)
            self.assertAlmostEqual(res[trait]['mse'],.25/3)


if __name__=='__main__':
    unittest.main()
