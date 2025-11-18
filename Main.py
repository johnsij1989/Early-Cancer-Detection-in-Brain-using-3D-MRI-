import os
import cv2
from numpy import matlib
import random as rn
from DASPP import Model_DASPP
from DBO import DBO
from DMO import DMO
from Glob_Vars import Glob_Vars
from Image_Results import Image_Results
from Model_CNN import Model_CNN
from Model_DARDDNet import Model_DARDDNet
from Model_DCNN import Model_DCNN
from Model_FCN import Model_FCN
from Objective_function import Objective_cls
from PROPOSED import PROPOSED
from SBOA import SBOA
from WSA import WSA
import nibabel as nib
from Plot_Results import *
from Plot_Results_seg import *


def Read_Dataset():
    DirectoryImage = './Dataset/Task01_BrainTumour/imagesTr/'
    DirectoryLabel = './Dataset/Task01_BrainTumour/labelsTr/'
    List_dir = os.listdir(DirectoryImage)
    List_lab = os.listdir(DirectoryLabel)
    Images = []
    Labels = []
    count = 0
    iter = 0
    while True:
        if count == 10:
            break
        else:
            filename = DirectoryImage + List_dir[iter]
            filename1 = DirectoryLabel + List_lab[iter]
            if List_dir[iter][0] == '.':
                pass
            else:
                img = nib.load(filename)
                lab = nib.load(filename1)
                Image = img.get_fdata()
                Label = lab.get_fdata()
                for j in range(img.shape[2]):
                    for k in range(img.shape[3]):
                        print(iter, j, k)
                        image = Image[:, :, j, k].astype(np.uint8)
                        label = (Label[:, :, j] * 255).astype(np.uint8)
                        Images.append(image)
                        Labels.append(label)
                count += 1
            iter += 1
    return Images, Labels


# Read Dataset
an = 0
if an == 1:
    Images, Labels = Read_Dataset()
    np.save('Images.npy', Images)
    np.save('Groundtruth.npy', Labels)

# Generate Target For Dataset
an = 0
if an == 1:
    Tar = []
    Ground_Truth = np.load('Groundtruth.npy', allow_pickle=True)
    for i in range(len(Ground_Truth)):
        image = Ground_Truth[i]
        if np.count_nonzero(image == 255) == 0:
            Tar.append(0)  # Normal
        elif np.count_nonzero(image == 255) <= 100:
            Tar.append(1)  # Early Stage
        elif (np.count_nonzero(image == 255) > 100) & (np.count_nonzero(image == 255) <= 1000):
            Tar.append(2)  # Early Severe Stage
        elif (np.count_nonzero(image == 255) > 1000) & (np.count_nonzero(image == 255) <= 1500):
            Tar.append(3)  # Mid Stage
        else:
            Tar.append(4)  # Severe Stage
    # unique code
    Target = np.asarray(Tar)
    uniq = np.unique(Target)
    target = np.zeros((Target.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Target == uniq[uni])
        target[index[0], uni] = 1
    np.save("Target.npy", target)

# Segmentation
an = 0
if an == 1:
    Image = np.load('Images.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    Seg_Image = Model_DASPP(Image, Target)
    np.save('Seg_Image.npy', Seg_Image)

# Optimization for Classification
an = 0
if an == 1:
    Images = np.load('Seg_Images.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    Glob_Vars.Images = Images
    Glob_Vars.Target = Target
    Npop = 10
    Chlen = 3
    xmin = matlib.repmat([5, 5, 1], Npop, 1)
    xmax = matlib.repmat([255, 50, 5], Npop, 1)
    fname = Objective_cls
    initsol = np.zeros((Npop, Chlen))
    for p1 in range(initsol.shape[0]):
        for p2 in range(initsol.shape[1]):
            initsol[p1, p2] = rn.uniform(xmin[p1, p2], xmax[p1, p2])
    Max_iter = 50

    print("DMO...")
    [bestfit1, fitness1, bestsol1, time] = DMO(initsol, fname, xmin, xmax, Max_iter)  # DMO

    print("SBOA...")
    [bestfit2, fitness2, bestsol2, time1] = SBOA(initsol, fname, xmin, xmax, Max_iter)  # SBOA

    print("DBO...")
    [bestfit3, fitness3, bestsol3, time2] = DBO(initsol, fname, xmin, xmax, Max_iter)  # DBO

    print("WSA...")
    [bestfit4, fitness4, bestsol4, time3] = WSA(initsol, fname, xmin, xmax, Max_iter)  # WSA

    print("PROPOSED...")
    [bestfit5, fitness5, bestsol5, time4] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)  # PROPOSED

    BestSol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
    fitness = ([fitness1.ravel(), fitness2.ravel(), fitness3.ravel(), fitness4.ravel(), fitness5.ravel()])

    np.save('BestSol_CLS.npy', BestSol)
    np.save('Fitness.npy', fitness)

# Classification
an = 0
if an == 1:
    Images = np.load('Seg_Images.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    BestSol = np.load('BestSol_CLS.npy', allow_pickle=True)[4, :]
    EVAL = []
    Batch = [4, 8, 16, 32, 48]
    for learn in range(len(Batch)):
        per = round(Images.shape[0] * 0.75)
        Train_Data = Images[:per, :]
        Train_Target = Target[:per, :]
        Test_Data = Images[per:, :]
        Test_Target = Target[per:, :]
        Eval = np.zeros((10, 25))
        for j in range(5): # For Algorithms
            print(learn, j)
            Eval[j, :] = Model_DARDDNet(Train_Data, Train_Target, Test_Data, Test_Target, BestSol.astype('int'))
        Eval[5, :] = Model_FCN(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[6, :] = Model_CNN(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[7, :] = Model_DCNN(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[8, :] = Model_DARDDNet(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[9, :] = EVAL[4, :]
        EVAL.append(Eval)
    np.save('Eval_ALL_Batch.npy', EVAL)  # Save the Eval_all

# Image_Results()
Plot_Confusion()
Plot_ROC()
plot_results_conv()
Plot_Results()
Plot_table()
Plot_Results_method()
plot_results_seg_table()
Plot_Results_Seg()
