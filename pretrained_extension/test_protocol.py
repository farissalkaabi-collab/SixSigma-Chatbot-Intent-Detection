import numpy as np
from run_pretrained import verify_splits, evaluate_rules, select_lambda, row_standardize

def main():
    assert len(verify_splits())==6
    y=np.array([0,1,2,0,1,2])
    s=np.eye(3)[y]*3
    t=np.eye(3)[(y+1)%3]*3
    lam,_=select_lambda(t,s,y)
    results,pred=evaluate_rules(*map(row_standardize,(t,t,s,s)),y,y,lam)
    assert len(results)==4 and lam>0
    assert np.array_equal(pred['validation_gate'][0],y)
    for _,prob in pred.values(): assert np.allclose(prob.sum(1),1)
    # Tie must retain the teacher.
    assert select_lambda(s,s,y)[0]==0
    print('PASS: six governed split hashes, acceptance of useful fixture, teacher fallback on ties, probability normalization. Fixture is not empirical evidence.')
if __name__=='__main__': main()
