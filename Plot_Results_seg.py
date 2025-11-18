import numpy as np
from matplotlib import pyplot as plt
from prettytable import PrettyTable

No_of_dataset = 1

def plot_results_seg_table():
    Eval_all = np.load('Eval_all_seg.npy', allow_pickle=True)
    Terms = ['Dice Coefficient', 'IOU', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV',
             'FDR', 'F1-Score', 'MCC']
    Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']

    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']

    Full = ['TERMS', 'Unet', 'Unet3+', 'ResUnet ', 'TransUnet++', '3D-Trans-DASPP']

    for n in range(Eval_all.shape[0]):
        value_all = Eval_all[n, :]
        stats = np.zeros((value_all[0].shape[1] - 4, value_all.shape[0] + 4, 5))
        for i in range(4, value_all[0].shape[1] - 9):
            for j in range(value_all.shape[0] + 4):
                if j < value_all.shape[0]:
                    stats[i, j, 0] = np.max(value_all[j][:, i])
                    stats[i, j, 1] = np.min(value_all[j][:, i])
                    stats[i, j, 2] = np.mean(value_all[j][:, i])
                    stats[i, j, 3] = np.median(value_all[j][:, i])
                    stats[i, j, 4] = np.std(value_all[j][:, i])

            Table = PrettyTable()
            Table.add_column(Full[0], Statistics)
            Table.add_column(Full[1], stats[i, 5, :])
            Table.add_column(Full[2], stats[i, 6, :])
            Table.add_column(Full[3], stats[i, 7, :])
            Table.add_column(Full[4], stats[i, 8, :])
            Table.add_column(Full[5], stats[i, 4, :])
            print('-------------------------------------------------- ', Terms[i - 4],
                  'Comparison for Segmentation --------------------------------------------------')
            print(Table)


def Plot_Results_Seg():
    Eval = np.load('Eval_Seg_epoch.npy', allow_pickle=True)
    Terms = ['Dice Coefficient', 'IOU', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV',
             'FDR', 'F1-Score', 'MCC']
    Graph_Term = [0, 1, 2]
    value = Eval[4, :, 4:]
    value[:, :-1] = value[:, :-1]
    Eval = np.load('Eval_Seg_epoch.npy', allow_pickle=True)
    BATCH = [1, 2, 3, 4, 5]
    for j in range(len(Graph_Term)):
        Graph = np.zeros((Eval.shape[0], Eval.shape[1]))
        for k in range(Eval.shape[0]):
            for l in range(Eval.shape[1]):
                if Graph_Term[j] == 9:
                    Graph[k, l] = Eval[k, l, Graph_Term[j] + 4]
                else:
                    Graph[k, l] = Eval[k, l, Graph_Term[j] + 4]
        fig = plt.figure()
        ax = fig.add_axes([0.15, 0.1, 0.7, 0.8])
        X = np.arange(5)
        ax.bar(X + 0.00, Graph[:, 5], color='deeppink', edgecolor='k', width=0.15, label="Unet")
        ax.bar(X + 0.15, Graph[:, 6], color='cyan', edgecolor='k', width=0.15, label="Unet3+")
        ax.bar(X + 0.30, Graph[:, 7], color='blue', edgecolor='k', width=0.15, label="ResUnet")
        ax.bar(X + 0.45, Graph[:, 8], color='green', edgecolor='k', width=0.15, label="TransUnet++")
        ax.bar(X + 0.60, Graph[:, 9], color='k', edgecolor='w', width=0.15, label="3D-Trans-DASPP")
        plt.xticks(X + 0.25, ('50', '100', '150', '200', '250'))
        plt.xlabel('Epochs')
        plt.ylabel(Terms[Graph_Term[j]])
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
        path1 = "./Results/Epochs_Seg_%s_met.png" % (Terms[Graph_Term[j]])
        plt.savefig(path1)
        plt.show()


if __name__ == '__main__':
    plot_results_seg_table()
    Plot_Results_Seg()
