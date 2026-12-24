"""Only run the extra 24 arms after the prespecified P0 gate."""
from e40_base import *
from e40_solve import setup,joint,native
from e40_seal import seal
from e40_eval import render,score_all

if __name__=='__main__':
    if read(D/'gates-p0.json')['trigger']:
        setup()
        joint()
        native('p1')
        seal('p1')
        render('p1')
        score_all('p1')
    else:
        print('No joint initialization study triggered',read(D/'gates-p0.json'))
