from itertools import cycle
import seaborn as sns
import numpy as np
from matplotlib import pyplot as plt
from prettytable import PrettyTable
from sklearn.metrics import roc_curve, confusion_matrix



def Plot_Confusion():
    fig = plt.figure()
    fig.canvas.manager.set_window_title('Confusion')
    ax = fig.add_axes([0.13, 0.16, 0.7, 0.8])
    Actual = np.load('Actual.npy', allow_pickle=True)
    Predict = np.load('Predict.npy', allow_pickle=True)
    cm = confusion_matrix(np.asarray(Actual).argmax(axis=1), np.asarray(Predict).argmax(axis=1), )
    sns.heatmap(cm, annot=True, fmt='g',
                ax=ax)
    ax.xaxis.set_ticklabels(
        ['Normal', 'Early', 'Early  \n Severe', 'Mid ', 'Severe'])
    ax.yaxis.set_ticklabels(['Normal', 'Early', 'Early \n Severe', 'Mid', 'Severe'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    path = "./Results/Confusion.png"
    plt.savefig(path)
    plt.show()


def Plot_ROC():
    lw = 2
    cls = ['FCN', 'CNN', 'DCNN', 'Densenet', 'FtA-WSA-DAReDN']
    colors1 = cycle(["#65fe08", "#4e0550", "#f70ffa", "#a8a495", "#004577", ])
    for i, color in zip(range(5), colors1):  # For all classifiers
        Predicted = np.load('roc_score.npy', allow_pickle=True)[i].astype('float')
        Actual = np.load('roc_act.npy', allow_pickle=True)[i].astype('int')
        false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual[:, -1], Predicted[:, -1].ravel())
        plt.plot(
            false_positive_rate1,
            true_positive_rate1,
            color=color,
            lw=lw,
            label="{0}".format(cls[i]),
        )
    plt.plot([0, 1], [0, 1], "k--", lw=lw)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    path1 = "./Results/roc.png"
    plt.savefig(path1)
    plt.show()


def plot_results_conv():
    conv = np.load('Fitness.npy', allow_pickle=True)

    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Algorithm = ['DMO-DAReDN', 'SBOA-DAReDN', 'DBO-DAReDN', 'WSA-DAReDN', 'FtA-WSA-DAReDN']

    Value = np.zeros((conv.shape[0], 5))
    for j in range(conv.shape[0]):
        Value[j, 0] = np.min(conv[j, :])
        Value[j, 1] = np.max(conv[j, :])
        Value[j, 2] = np.mean(conv[j, :])
        Value[j, 3] = np.median(conv[j, :])
        Value[j, 4] = np.std(conv[j, :])

    Table = PrettyTable()
    Table.add_column("ALGORITHMS", Statistics)
    for j in range(len(Algorithm)):
        Table.add_column(Algorithm[j], Value[j, :])
    print(
        '--------------------------------------------------- Statistical Analysis --------------------------------------------------')
    print(Table)

    fig = plt.figure()
    fig.canvas.manager.set_window_title('Convergence')
    iteration = np.arange(conv.shape[1])
    plt.plot(iteration, conv[0, :], color='Deeppink', linewidth=3, marker='*', markerfacecolor='red', markersize=12,
             label='DMO-DAReDN')
    plt.plot(iteration, conv[1, :], color='m', linewidth=3, marker='*', markerfacecolor='green', markersize=12,
             label='SBOA-DAReDN')
    plt.plot(iteration, conv[2, :], color='r', linewidth=3, marker='*', markerfacecolor='cyan', markersize=12,
             label='DBO-DAReDN')
    plt.plot(iteration, conv[3, :], color='y', linewidth=3, marker='*', markerfacecolor='magenta', markersize=12,
             label='WSA-DAReDN')
    plt.plot(iteration, conv[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black', markersize=12,
             label='FtA-WSA-DAReDN')
    plt.xlabel('Iteration')
    plt.ylabel('Cost Function')
    plt.legend(loc=1)
    path = "./Results/Conv.png"
    plt.savefig(path)
    plt.show()


def Plot_Results():
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 score', 'MCC',
             'FOR', 'pt', 'CSI',
             'BA', 'FM', 'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']
    Graph_Term = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    Eval = np.load('Eval_ALL_batch.npy', allow_pickle=True)
    for j in range(len(Graph_Term)):
        Graph = Eval[:, :, Graph_Term[j] + 4]

        # fig = plt.figure(facecolor='#FFDCDB')
        fig = plt.figure()
        sns.set(style="whitegrid", rc={'axes.facecolor': '#FFDCDB'})
        fig.canvas.manager.set_window_title('BatchSize - Algorithm')
        X = np.arange(Graph.shape[0])
        plt.plot(X, Graph[:, 0], color='#1f77b4', linewidth=4, marker='h', markerfacecolor='#1f77b4',
                 markersize=12,
                 label="DMO-DAReDN")
        plt.plot(X, Graph[:, 1], color='#ff7f0e', linewidth=4, marker='h', markerfacecolor='#ff7f0e',
                 markersize=12,
                 label="SBOA-DAReDN")
        plt.plot(X, Graph[:, 2], color='#2ca02c', linewidth=4, marker='h', markerfacecolor='#2ca02c',
                 markersize=12,
                 label="DBO-DAReDN")
        plt.plot(X, Graph[:, 3], color='#d62728', linewidth=4, marker='h', markerfacecolor='#d62728', markersize=12,
                 label="WSA-DAReDN")
        plt.plot(X, Graph[:, 4], color='k', linewidth=4, marker='h', markerfacecolor='k', markersize=12,
                 label="FtA-WSA-DAReDN")
        plt.xlabel('Batch Size')
        plt.xticks(X, ('4', '8', '16', '32', '48'))
        plt.ylabel(Terms[Graph_Term[j]])
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   ncol=3, fancybox=True, shadow=True)
        path = "./Results/Batchsize_%s_Alg.png" % (Terms[Graph_Term[j]])
        plt.savefig(path)
        plt.show()


def Plot_Results_method():
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 score', 'MCC',
             'FOR', 'pt', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']
    Graph_Term = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    Batch = [4, 8, 16, 32, 48]

    # Define a list of colors
    # colors = plt.cm.tab20.colors  # You can use other colormaps or define your own colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#FFCC00']

    Eval = np.load('Eval_ALL_batch.npy', allow_pickle=True)

    for j in range(len(Graph_Term)):
        Graph = Eval[:, :, Graph_Term[j] + 4].T

        # Plotting
        fig = plt.figure(figsize=(12, 6))
        fig.canvas.manager.set_window_title('BatchSize - Method')
        sns.set(style="whitegrid", rc={'axes.facecolor': '#FFDCDB'})
        data = Graph[5:, :]
        bar_patches = []
        for idx, (row, classifier) in enumerate(zip(data, Batch)):
            bar_positions = np.arange((idx * 5) + idx, (idx + 1) * 5 + idx)
            for bar_pos, value, color in zip(bar_positions, row, colors[:len(row)]):
                bar_patch = plt.bar(bar_pos, value, width=0.7, color=color)
                bar_patches.append(bar_patch)

        plt.ylabel(Terms[Graph_Term[j]])
        # Adjust x-axis labels
        plt.xticks(ticks=np.arange(0, Eval.shape[2], Eval.shape[0] + 1) + round(data.shape[0] / 2),
                   labels=['FCN', 'CNN', 'DCNN', 'Densenet', 'FtA-WSA-DAReDN'])

        # Create legend
        handles, labels = plt.gca().get_legend_handles_labels()
        plt.legend(labels=[f'Batch Size {clf}' for clf in Batch],
                   loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)

        path = "./Results/BatchSize_%s_Method.png" % (Terms[Graph_Term[j]])
        plt.savefig(path)
        plt.show()


def Plot_table():
    Eval = np.load('Eval_ALL_kfold.npy', allow_pickle=True)
    Graph_Term = np.array([0]).astype(int)
    Algorithm = [' Activation function', 'DMO-DAReDN', 'SBOA-DAReDN', 'DBO-DAReDN', 'WSA-DAReDN', 'FtA-WSA-DAReDN']
    Classifier = [' Activation function', 'FCN', 'CNN', 'DCNN', 'Densenet', 'FtA-WSA-DAReDN']
    variation = ['Linear', 'ReLU', 'Tanh', 'Softmax', 'Sigmoid']
    value = Eval[:, :, 4:]
    Table = PrettyTable()
    Table.add_column(Algorithm[0], variation)
    for j in range(len(Algorithm) - 1):
        Table.add_column(Algorithm[j + 1], [item for sublist in value[:, j, Graph_Term] for item in sublist])
    print('--------------------------------------------------  Activation function - Algorithm Comparison -',
          'Accuracy',
          '--------------------------------------------------')
    print(Table)
    Table = PrettyTable()
    Table.add_column(Classifier[0], variation)
    for j in range(len(Classifier) - 1):
        Table.add_column(Classifier[j + 1],
                         [item for sublist in value[:, len(Algorithm) + j - 1, Graph_Term] for item in sublist])
    print('---------------------------------------------------  Activation function - Classifier Comparison -',
          'Accuracy',
          '--------------------------------------------------')
    print(Table)


if __name__ == '__main__':
    Plot_Confusion()
    Plot_ROC()
    plot_results_conv()
    Plot_Results()
    Plot_table()
    Plot_Results_method()
