from ModelAnalysis import BasicPlots
import matplotlib.pyplot as plt
import numpy as np
from m1dls import prettyplot as prplt

saveData = False

def make_fig_data_split(ax=None):
    model = 'cnn'
    exp_list = ['single_mouse', 'across_mouse']
    folder_list = ['Data_X_contra_X_ipsi_H_160', 'Data_X_contra_X_ipsi']
    label_list = ['within', 'across']
    barplot_data = {}
    data = []
    for ee, exp_datatype in enumerate(exp_list):
        rr_single, *_ = BasicPlots(plotoff=True, exp_datatype=exp_datatype,
                                   filename=model + '_model',
                                   data_folder=folder_list[ee]).plot()
        barplot_data[label_list[ee]] = np.array(rr_single)**2
        data.append(np.mean(rr_single) ** 2)

    if ax is None:
        fig, ax = plt.subplots()
    else:
        plt.sca(ax)

    ax.bar(np.arange(len(label_list)), data, color='black')
    ax.set_xticks(np.arange(len(label_list)))
    ax.set_xticklabels(label_list)
    plt.ylim([0, 0.52])
    prplt.no_box()

    if saveData:
        np.save('Barplot_data/barplot_data_data_split.npy', barplot_data, allow_pickle=True)

def make_fig_different_models(ax=None):
    model_list = ['linear', 'FCFF', 'cnn', 'cnn_deep', 'transformer', 'transformer2']
    folder = 'Data'
    barplot_data = {}
    data = []
    for model in model_list:
        rr_single, *_ = BasicPlots(plotoff=True, exp_datatype='single_mouse',
                                   filename=model + '_model',
                                   data_folder=folder).plot()
        barplot_data[model] = np.array(rr_single)**2
        data.append(np.mean(rr_single) ** 2)
        print(len(rr_single),': ' ,data[-1])

    if ax is None:
        fig, ax = plt.subplots()
    else:
        plt.sca(ax)
    ax.bar(np.arange(len(model_list)), data, color='black')
    ax.set_xticks(np.arange(len(model_list)))
    ax.set_xticklabels(model_list)
    plt.ylim([0, 0.52])
    prplt.no_box()

    if saveData:
        np.save('Barplot_data/barplot_data_different_models.npy', barplot_data, allow_pickle=True)

def make_fig_input_feat(ax=None):
    # fig, ax1, ax2, ax3, ax4, ax5 = make_figure_grid()
    data = []
    barplot_data = {}
    folder_list = ['Data_X_contra', 'Data_X_contra_X_ipsi', 'Data']
    folder_list_label = ['X_contra', 'X_contra_ipsi', 'X_Y_contra_ipsi']
    model_list = ['cnn', 'cnn_deep', 'transformer', 'transformer2']
    for ff, folder in enumerate(folder_list):
        model_rr = []
        for model in model_list:
            rr_single, *_ = BasicPlots(plotoff=True, exp_datatype='single_mouse',
                                       filename=model + '_model',
                                       data_folder=folder).plot()
            model_rr.append(np.mean(rr_single)**2)
            barplot_data[folder_list_label[ff], model] = np.array(rr_single)**2
        data.append(model_rr)
    data = np.asarray(data)
    # Number of groups and bar width
    n_rows, n_groups = data.shape
    bar_width = 0.2
    # X locations for the groups
    ind = np.arange(n_groups)
    # Create subplots
    if ax is None:
        fig, ax = plt.subplots()
    else:
        plt.sca(ax)
    # Plot each row as a different set of bars
    for i in range(n_rows):
        ax.bar(ind + i * bar_width, data[i], bar_width, label=folder_list_label[i])

    # Add labels and title
    prplt.xlabel('Models')
    prplt.ylabel(f'r\N{SUPERSCRIPT TWO}')
    prplt.title('Effect of input features on model performance')
    ax.set_xticks(ind + bar_width / 2 * (n_rows - 1))
    ax.set_xticklabels([model_list[i] for i in range(n_groups)])
    plt.ylim([0, 0.52])
    prplt.no_box()
    plt.legend()

    if saveData:
        np.save('Barplot_data/barplot_data_input_features.npy', barplot_data, allow_pickle=True)

def make_fig_window_length(ax=None):
    # fig, ax1, ax2, ax3, ax4, ax5 = make_figure_grid()
    data = []
    folder_list = ['Data_H_20', 'Data_H_40', 'Data_H_80', 'Data_H_160', 'Data', 'Data_H_640']
    folder_list_label = ['0.5s', '1s', '2s', '4s', '8s', '16s']
    model = 'transformer2'
    barplot_data = {}
    for ff, folder in enumerate(folder_list):
        rr_single, *_ = BasicPlots(plotoff=True, exp_datatype='single_mouse',
                                   filename=model + '_model',
                                   data_folder=folder).plot()
        data.append(np.mean(rr_single)**2)
        barplot_data[folder_list_label[ff]] = np.array(rr_single)**2
    # Create subplots
    if ax is None:
        fig, ax = plt.subplots()
    else:
        plt.sca(ax)
    ax.bar(np.arange(len(folder_list)), data, color='black')
    ax.set_xticks(np.arange(len(folder_list)))
    ax.set_xticklabels(folder_list_label)
    plt.ylim([0, 0.52])
    prplt.no_box()

    if saveData:
        np.save('Barplot_data/barplot_data_window_length.npy', barplot_data, allow_pickle=True)


def make_fig_different_loss(ax=None):
    model_list = ['transformer2_meanvar', 'transformer2', 'cnn_meanvar', 'cnn_deep']
    folder = 'Data'
    barplot_data = {}
    data = []
    if ax is None:
        fig, ax = plt.subplots()
    else:
        plt.sca(ax)
    for mm, model in enumerate(model_list):
        rr_single, *_ = BasicPlots(plotoff=True, exp_datatype='single_mouse',
                                   filename=model + '_model',
                                   data_folder=folder).plot()
        barplot_data[model] = np.array(rr_single)**2
        data.append(np.mean(rr_single) ** 2)
        ax.plot(mm*np.ones(barplot_data[model].shape), barplot_data[model], '.k')

    ax.bar(np.arange(len(model_list)), data, edgecolor='blue', fill=False, linewidth=2)
    ax.set_xticks(np.arange(len(model_list)))
    ax.set_xticklabels(model_list)
    plt.ylim([0, 0.52])
    prplt.no_box()

    if saveData:
        np.save('Barplot_data/barplot_data_different_loss.npy', barplot_data, allow_pickle=True)


if __name__ == '__main__':
    # make_fig_data_split()
    make_fig_different_models()
    # make_fig_input_feat()
    # make_fig_window_length()
    # make_fig_different_loss()
    #plt.show()

