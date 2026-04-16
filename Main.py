import numpy as np
import pandas as pd
from numpy import matlib
import Glob_Vars
from AOA import AOA
from EVO import EVO
from GTBO import GTBO
from Model_1DCNN import Model_1DCNN
from Model_Autoencoder import Model_Autoencoder
from Model_CNN import Model_CNN
from Model_SCAEnet_AM import Model_SCAEnet_AM
from Objfun import Objfun
from PROPOSED import PROPOSED
from Plot_Results import *
from RTHA import RTHA

# Read Dataset
an = 0
if an == 1:
    path = './Dataset/cardio_train.csv'
    data = pd.read_csv(path)
    Target = data.iloc[:, -1]
    Data = data.iloc[:, :-1]
    np.save('Data.npy', data)
    np.save('Target.npy', data)


#  Preprocessing
an = 0
if an == 1:
    Data = np.load('Data.npy', allow_pickle=True)
    # Data cleaning (remove duplicates + strip spaces)
    df = Data.drop_duplicates().apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    # NaN / Null handling
    data = df.fillna(df.mean(numeric_only=True)).fillna(df.mode().iloc[0])
    np.save('Preprocessed_data.npy', data)

# Optimization for Classification:
an = 0
if an == 1:
    Data = np.load('Preprocessed_data.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    Glob_Vars.Data = Data
    Glob_Vars.Target = Target
    Npop = 10
    Chlen = 3  # Hidden Neuron Count,  Learning Rate , Steps per epoch in YOLOv8
    xmin = matlib.repmat([5, 5, 5], Npop, 1)
    xmax = matlib.repmat([255, 255, 255], Npop, 1)
    fname = Objfun
    initsol = np.zeros((Npop, Chlen))
    for p1 in range(initsol.shape[0]):
        for p2 in range(initsol.shape[1]):
            initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
    Max_iter = 50

    print("AOA...")
    [bestfit1, fitness1, bestsol1, time1] = AOA(initsol, fname, xmin, xmax, Max_iter)

    print("EVO...")
    [bestfit2, fitness2, bestsol2, time2] = EVO(initsol, fname, xmin, xmax, Max_iter)

    print("GTBO...")
    [bestfit3, fitness3, bestsol3, time3] = GTBO(initsol, fname, xmin, xmax, Max_iter)

    print("RTHA...")
    [bestfit4, fitness4, bestsol4, time4] = RTHA(initsol, fname, xmin, xmax, Max_iter)

    print("PROPOSED...")
    [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)

    sol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
    fitness = [fitness1.ravel(), fitness2.ravel(), fitness3.ravel(), fitness4.ravel(), fitness5.ravel()]

    np.save('BestSol.npy', sol)
    np.save('Fitness.npy', fitness)

# Classification
an = 0
if an == 1:
    Data = np.load('Preprocessed_data.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    BestSol = np.load('BestSol.npy', allow_pickle=True)[4, :]
    EVAL = []
    Act = ['Linear', 'ReLU', 'TanH', 'Sigmoid', 'Softmax']
    for learn in range(len(Act)):
        learnperc = round(Data.shape[0] * 0.75)
        Train_Data = Data[:learnperc, :]
        Train_Target = Target[:learnperc, :]
        Test_Data = Data[learnperc:, :]
        Test_Target = Target[learnperc:, :]
        Eval = np.zeros((10, 15))
        for j in range(BestSol.shape[0]):
            print(learn, j)
            sol = np.round(BestSol[j, :]).astype(np.int16)
            Eval[j, :] = Model_SCAEnet_AM(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn], sol)
        Eval[5, :] = Model_1DCNN(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
        Eval[6, :] = Model_Autoencoder(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
        Eval[7, :] = Model_CNN(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
        Eval[8, :] = Model_SCAEnet_AM(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
        Eval[9, :] = EVAL[4, :]
        EVAL.append(Eval)
    np.save('Eval_all_Seg.npy', EVAL)  # Save the Eval_all


Plot_Conv()
Plot_ROC()
Plot_Results_Kfold()
Plot_table()