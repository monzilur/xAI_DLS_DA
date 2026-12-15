from ModelAnalysis import GradAnalysis
from ModelTrainingTesting import Datasets, GetBatch
from panel_and_subplots_grid import make_figure_grid_grad_consistency
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import zscore
from m1dls import prettyplot as prplt
from m1dls import event_aligned_plot_functions as pf
import matplotlib.gridspec as gridspec
        
def run_all_model(mouse=4, data_folder='Data', suffix='_predicted_outputs.npz'):
    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation', data_folder=data_folder)
    list_of_mice = data.list_of_mice_for_driven_task()
    list_of_models = ['cnn', 'cnn_deep', 'transformer', 'transformer2']
    fig = plt.figure(figsize=(10, 4))
    for mm, model in enumerate(list_of_models):
        modelGrad = GradAnalysis(exp_datatype='single_mouse', mouse=mouse, grad_ind=(0, -1),
                                 filename= model + '_model', data_folder=data_folder, suffix=suffix)
        modelGrad.grads = modelGrad.grads[500:2500]
        grads = modelGrad.transform_axis().transpose()
        plt.subplot(len(list_of_models), 1, mm + 1)
        plt.imshow(grads, aspect='auto', interpolation='none', vmin=0, vmax=0.005, extent=(0, data.tt[2000], 0, 600, ))
        if mm == len(list_of_models) - 1:
            plt.xlabel('Time (s)')
        else:
            plt.xticks([])
        plt.ylabel(model + '    ', rotation=0)
    # plt.tight_layout()
    pf.save_figure(fig, '/home/monzy/Dropbox/Documents/Talks/DLS/cnn_grad_all')
    return None

def plot_single_mouse(mouse=4, data_folder='Data', suffix='_predicted_outputs.npz',
                                   model = 'cnn', exp_datatype='single_mouse'):
    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation', data_folder=data_folder)
    list_of_mice = data.list_of_mice_for_driven_task()

    modelGrad = GradAnalysis(exp_datatype=exp_datatype, mouse=mouse, grad_ind=(0, -1),
                             filename= model + '_model', data_folder=data_folder, suffix=suffix)
    modelGrad.grads = modelGrad.grads[500:2500]
    grads = modelGrad.transform_axis().transpose()
    fig = plt.figure(figsize=(7, 3))
    gs = gridspec.GridSpec(2, 1, height_ratios=[7, 4])
    ax1 = fig.add_subplot(gs[0])
    plt.sca(ax1)
    plt.imshow(grads, aspect='auto', interpolation='none', vmin=0, vmax=0.005, extent=(0, data.tt[2000], 0, 600, ))
    plt.xlabel('Time (s)')
    plt.ylabel('Features:\nFH vectorized')
    ax2 = fig.add_subplot(gs[1])
    plt.sca(ax2)
    modelGrad.gradient_bands()
    plt.plot(data.tt[:2000], modelGrad.grad_band)
    plt.xlim([0, data.tt[2000]])
    plt.xlabel('Time (s)')
    plt.ylabel('Band width')
    plt.tight_layout()
    return fig


def plot_predict_limb(mouse=4, data_folder='Data', suffix='_predicted_outputs.npz'):
    fig = plot_single_mouse(model='cnn', exp_datatype='predict_limb')
    return fig


if __name__ == '__main__':
    data_folder = 'Data'
    # fig = plot_single_mouse()
    # pf.save_figure(fig, '/home/monzy/Dropbox/Documents/Talks/DLS/cnn_grad')
    # fig = plot_single_mouse(model='transformer2')
    # pf.save_figure(fig, '/home/monzy/Dropbox/Documents/Talks/DLS/transformer2_grad')
    # fig = plot_predict_limb()
    # pf.save_figure(fig, '/home/monzy/Dropbox/Documents/Talks/DLS/cnn_grad_predict_limb')
    run_all_model()
    plt.show()

