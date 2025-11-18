import numpy as np
from Glob_Vars import Glob_Vars
from Model_DARDDNet import Model_DARDDNet


def Objective_cls(Soln):
    Images = Glob_Vars.Images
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
        per = round(Images.shape[0] * 0.75)
        Train_Data = Images[:per, :]
        Train_Target = Target[:per, :]
        Test_Data = Images[per:, :]
        Test_Target = Target[per:, :]
        Eval = Model_DARDDNet(Train_Data, Train_Target, Test_Data, Test_Target, sol.astype('int'))
        Fitn[i] = (1 / Eval[16]) + Eval[14] + Eval[9] + Eval[8] + Eval[11]
    return Fitn
