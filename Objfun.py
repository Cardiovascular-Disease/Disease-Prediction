import numpy as np
from Glob_Vars import Glob_Vars

from Model_SCAEnet_AM import Model_SCAEnet_AM


def Objfun(Soln):
    Data = Glob_Vars.Data
    Target = Glob_Vars.Target
    if Soln.ndim == 2:
        v = Soln.shape[0]
        Fitn = np.zeros((Soln.shape[0], 1))
    else:
        v = 1
        Fitn = np.zeros((1, 1))
    for i in range(v):
        soln = np.array(Soln)

        if soln.ndim == 2:
            sol = Soln[i]
        else:
            sol = Soln
        learnper = round(Data.shape[0] * 0.75)
        train_data = Data[learnper:, :]
        train_target = Target[learnper:, :]
        test_data = Data[:learnper, :]
        test_target = Target[:learnper, :]
        hidden = 128
        Eval = Model_SCAEnet_AM(train_data, train_target, test_data, test_target, hidden, sol.astype('int'))
        Fitn[i] = 1 / (Eval[7] + Eval[13]) + Eval[8]  # 1 / (Precision + MCC) + FPR
    return Fitn
