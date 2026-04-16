from itertools import cycle
import numpy as np
from matplotlib import pyplot as plt
from prettytable import PrettyTable
from sklearn.metrics import roc_curve


def stats(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v


def Plot_Conv():
    Result = np.load('Fitness.npy', allow_pickle=True)
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'AOA-SCAEnet-AM', 'EVO-SCAEnet-AM', 'GTBO-SCAEnet-AM', 'RTHA-SCAEnet-AM', 'RRTHA-SCAEnet-AM']
    Terms = ['Worst', 'Best', 'Mean', 'Median', 'Std']
    Conv_Graph = np.zeros((5, 5))
    for j in range(5):
        Conv_Graph[j, :] = stats(Fitness[j, :])
    Table = PrettyTable()
    Table.add_column(Algorithm[0], Terms)
    for j in range(len(Algorithm) - 1):
        Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
    print('-------------------------------------------------- Statistical Report ',
          '--------------------------------------------------')
    print(Table)
    length = np.arange(50)
    Conv_Graph = Fitness
    fig = plt.figure()
    fig.canvas.manager.set_window_title('Convergence')
    plt.plot(length, Conv_Graph[0, :], color='r', linewidth=3, marker='*', markerfacecolor='red', markersize=12,
             label='AOA-SCAEnet-AM')
    plt.plot(length, Conv_Graph[1, :], color='c', linewidth=3, marker='*', markerfacecolor='green',
             markersize=12,
             label='EVO-SCAEnet-AM')
    plt.plot(length, Conv_Graph[2, :], color='b', linewidth=3, marker='*', markerfacecolor='cyan',
             markersize=12,
             label='GTBO-SCAEnet-AM')
    plt.plot(length, Conv_Graph[3, :], color='y', linewidth=3, marker='*', markerfacecolor='magenta',
             markersize=12,
             label='RTHA-SCAEnet-AM')
    plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
             markersize=12,
             label='RRTHA-SCAEnet-AM')
    plt.xlabel('No of Iteration')
    plt.ylabel('Cost Function')
    plt.legend(loc=1)
    plt.savefig("./Results/Conv.png")
    plt.show()

def Plot_ROC():
    lw = 2
    cls = ['1DCNN', 'Autoencoder', 'CNN', 'Conv-LSTM', 'RRTHA-SCAEnet-AM']
    fig = plt.figure()
    fig.canvas.manager.set_window_title('ROC')
    Targets = np.load('Target.npy', allow_pickle=True).astype('int')
    Actual = np.reshape(Targets, [-1, 1])
    colors = cycle(["red", "green", "DeepPink", "gold", "black"])  # "cornflowerblue","darkorange", "aqua"
    for i, color in zip(range(5), colors):  # For all classifiers
        Predicted = np.load('Y_Score.npy', allow_pickle=True)[i]
        false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
        plt.plot(
            false_positive_rate1,
            true_positive_rate1,
            color=color,
            lw=lw,
            label=cls[i],
        )
    plt.plot([0, 1], [0, 1], "k--", lw=lw)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    path1 = "./Results/ROC.png"
    plt.savefig(path1)
    plt.show()


def Plot_Results_Kfold():
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 score', 'MCC',
         'FOR', 'pt',
         'ba', 'fm', 'bm', 'mk', 'PLHR', 'lrminus', 'dor', 'prevalence', 'TS']
    Graph_Term = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    Eval = np.load('Eval_all_Kfold.npy', allow_pickle=True)
    KFOLD = [1, 2, 3, 4, 5]
    for j in range(len(Graph_Term)):
        Graph = np.zeros((Eval.shape[0], Eval.shape[1]))
        for k in range(Eval.shape[0]):
            for l in range(Eval.shape[1]):
                if Graph_Term[j] == 9:
                    Graph[k, l] = Eval[k, l, Graph_Term[j] + 4]
                else:
                    Graph[k, l] = Eval[k, l, Graph_Term[j] + 4]
        X = np.arange(5)
        plt.plot(KFOLD, Graph[:, 0],  color='DeepPink', linewidth=4, marker='*', markerfacecolor='white', markersize=16,
                 label="AOA-SCAEnet-AM")
        plt.plot(KFOLD, Graph[:, 1],  color='blue', linewidth=4, marker='*', markerfacecolor='white', markersize=16,
                 label="EVO-SCAEnet-AM")
        plt.plot(KFOLD, Graph[:, 2], color='cyan', linewidth=4, marker='*', markerfacecolor='white', markersize=16,
                 label="GTBO-SCAEnet-AM")
        plt.plot(KFOLD, Graph[:, 3], color='red', linewidth=4, marker='*', markerfacecolor='white', markersize=16,
                 label="RTHA-SCAEnet-AM")
        plt.plot(KFOLD, Graph[:, 4], color='k', linewidth=4, marker='*', markerfacecolor='white', markersize=16,
                 label="RRTHA-SCAEnet-AM")
        plt.xlabel('KFOLD')
        plt.xticks(X + 1, ('1', '2', '3', '4', '5'))
        plt.ylabel(Terms[Graph_Term[j]])
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   ncol=3, fancybox=True, shadow=True)
        path1 = "./Results/KFOLD_%s_Alg.png" % (Terms[Graph_Term[j]])
        plt.savefig(path1)
        plt.show()

        fig = plt.figure()
        ax = fig.add_axes([0.15, 0.10, 0.7, 0.8])
        X = np.arange(5)
        ax.bar(X + 0.00, Graph[:, 5], color='DeepPink', edgecolor='k',  width=0.15, hatch="..", label="1DCNN")
        ax.bar(X + 0.15, Graph[:, 6], color='blue', edgecolor='k',  width=0.15, hatch="..",  label="Autoencoder")
        ax.bar(X + 0.30, Graph[:, 7], color='cyan', edgecolor='k',  width=0.15, hatch="..", label="CNN")
        ax.bar(X + 0.45, Graph[:, 8], color='red', edgecolor='k',  width=0.15, hatch="..", label="Conv-LSTM")
        ax.bar(X + 0.60, Graph[:, 9], color='k', edgecolor='w',  width=0.15, hatch="//", label="RRTHA-SCAEnet-AM")
        plt.xticks(X + 0.25, ('1', '2', '3', '4', '5'))
        plt.xlabel('KFOLD')
        plt.ylabel(Terms[Graph_Term[j]])
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
        path1 = "./Results/KFOLD_%s_met.png" % (Terms[Graph_Term[j]])
        plt.savefig(path1)
        plt.show()


def Plot_table():
    Eval = np.load('Eval_ALL_Batch.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Precision', 'FOR', 'PT', 'BM', 'MK', 'Prevalence', 'TS']
    Graph_Term = np.array([0]).astype(int)
    Algorithm = ['Epochs',  'AOA-SCAEnet-AM', 'EVO-SCAEnet-AM', 'GTBO-SCAEnet-AM', 'RTHA-SCAEnet-AM', 'RRTHA-SCAEnet-AM']
    Classifier = ['Epochs', '1DCNN', 'Autoencoder', 'CNN', 'Conv-LSTM', 'RRTHA-SCAEnet-AM']
    variation  = ['100', '200', '300', '400', '500']
    value = Eval[:, :, 4:]
    Table = PrettyTable()
    Table.add_column(Algorithm[0], variation[0:])
    for j in range(len(Algorithm) - 1):
        Table.add_column(Algorithm[j + 1], value[:, j, Graph_Term])
    print('--------------------------------------------------  Epochs - Algorithm Comparison -',
          'Accuracy'
          '--------------------------------------------------')
    print(Table)
    Table = PrettyTable()
    Table.add_column(Classifier[0], variation[0:])
    for j in range(len(Classifier) - 1):
        Table.add_column(Classifier[j + 1], value[:, len(Algorithm) + j - 1, Graph_Term])
    print('--------------------------------------------------- Epochs - Classifier Comparison -',
          'Accuracy'
          '--------------------------------------------------')
    print(Table)

if __name__ == '__main__':
    Plot_Conv()
    Plot_ROC()
    Plot_Results_Kfold()
    Plot_table()