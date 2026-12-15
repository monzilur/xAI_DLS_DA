from ModelAnalysis import GradAnalysis
from ModelTrainingTesting import Datasets, GetBatch
from panel_and_subplots_grid import make_figure_grid_grad_consistency
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import zscore
from m1dls import prettyplot as prplt
from m1dls import event_aligned_plot_functions as pf
        
def run_all_model(mouse=2, data_folder='Data', suffix='_predicted_outputs.npz'):
    data = Datasets()
    list_of_mice = data.list_of_mice_for_driven_task()

    list_of_models = ['cnn', 'cnn_deep', 'transformer', 'transformer2']
    data = {}
    for model in list_of_models:
        modelGrad = GradAnalysis(exp_datatype='single_mouse', mouse=mouse, grad_ind=(0, -1),
                                 filename=model + '_model', data_folder=data_folder, suffix=suffix)
        modelGrad.gradient_bands()
        data[model] = modelGrad.grad_band
    # print(np.corrcoef(data['transformer2'], 0.5 * (data['cnn'] + data['cnn_deep']))[0, 1])
    np.savez_compressed(data_folder + '/band_data/grad_data_' + list_of_mice[mouse] + '.npz', **data)
    return None

def run_all_mouse(data_folder='Data'):
    for mouse in range(12):
        # if mouse == 5:
        #     break
        print('Mouse: ', mouse+1)
        run_all_model(mouse=mouse, data_folder=data_folder)

def plot_all_model(data_folder='Data', mouse=3, ax=None):
    if data_folder=='Data':
        num_channel = 12
    else:
        num_channel = 6
    data = Datasets(num_channel=num_channel)
    data.load_single(mouse=mouse, dataset='validation', data_folder=data_folder)
    list_of_mice =data.list_of_mice_for_driven_task()
    nll = np.load(data_folder + '/ex_data_DLS_NLL/transformer2_meanvar_model' + list_of_mice[mouse] + 'nll.npy')

    band_data = np.load(data_folder + '/band_data/grad_data_' + list_of_mice[mouse] + '.npz')
    def plot_band(xx, xrange=np.arange(0,500), yoffset=0.0):
        plt.plot(xx[xrange] + yoffset)

    if ax is None:
        _, ax = plt.subplots(1, 5)

    for ss, start in enumerate([0, 2000, 4000, 5000, 7000]):
        plt.sca(ax[ss])
        xrange = np.arange(start, start + 500)
        plot_band(band_data['cnn'], xrange=xrange, yoffset=0)
        plot_band(band_data['cnn_deep'], xrange=xrange, yoffset=1.1)
        plot_band(band_data['transformer2'], xrange=xrange, yoffset=2.2)

        # plt.plot(np.diff(data.tt[xrange]) * 100 - 2, '-k')
        plt.plot(data.yy[xrange] / 2 - 3, '-k')
        plt.plot(data.XX[xrange, 1] / 2 - 5, 'k')
        plt.plot(3 + nll[xrange] / nll[xrange].max())
        plt.xlim([0, 500])
        plt.yticks([])
    print(np.corrcoef(band_data['transformer2'], 0.5 * (band_data['cnn'] + band_data['cnn_deep']))[0, 1])
    return None

def plot_all_mouse(data_folder='Data', fs=102.24):
    fig, ax1 = make_figure_grid_grad_consistency(nrows=3, ncols=5, wspace=0.1, hspace=0.1)
    for mm, mouse in enumerate([1, 2, 3]):
        plot_all_model(mouse=mouse, ax=ax1[mm*5: mm*5+5], data_folder=data_folder)

def find_cutoff_value_for_top_percentile(common_bands, top_percentile=0.95):
    # Step 1: Sort the array
    sorted_bands = np.sort(common_bands)

    # Step 2: Find the index that corresponds to the top 20%
    num_elements = len(common_bands)
    top_percent_index = int(np.ceil(num_elements * top_percentile))

    # The threshold value for the top 5%
    return sorted_bands[top_percent_index]

def plot_band_triggered_nll(data_folder='Data', top_percentile=0.99, ax2=None):
    list_of_mice = Datasets().list_of_mice_for_driven_task()
    extent = [-3, 3]
    fs = 102.25
    if ax2 is None:
        fig2, ax2 = plt.subplots(len(list_of_mice) + 1, 1, figsize=(3, 4))
    traces_mice = []
    for mm in range(len(list_of_mice)):
        band_data = np.load(data_folder + '/band_data/grad_data_' + list_of_mice[mm] + '.npz')
        nll = np.load(data_folder + '/ex_data_DLS_NLL/transformer2_meanvar_model' + list_of_mice[mm] + 'nll.npy')
        # common_bands = band_data['cnn'] + band_data['cnn_deep'] + band_data['transformer2']
        # band_peaks, _ = find_peaks(common_bands, distance=1)
        common_bands = band_data['cnn'] * band_data['cnn_deep'] * band_data['transformer2'] * band_data['transformer']

        threshold_value = find_cutoff_value_for_top_percentile(common_bands,
                                                               top_percentile=top_percentile)

        # Step 3: Find indices of elements greater than or equal to the threshold value
        band_peaks = np.where(common_bands >= threshold_value)[0]

        threshold_value = np.mean(nll) + 2*np.std(nll)
        nll[nll < threshold_value] = 0

        tt, traces = pf.crop_traces_around_an_event(nll, np.arange(0, len(nll)) / fs, band_peaks / fs,
                                                    output_fs=20, extent=extent)
        ax2[mm].plot(tt[0], traces.mean(0), '-k')
        ax2[mm].set_xlim(extent)
        traces_mice.append(traces.mean(0))
        ax2[mm].set_yticks([])
    traces_mice = np.asarray(traces_mice)
    ax2[len(list_of_mice)].plot(tt[0], traces_mice.mean(0), '-k')
    ax2[len(list_of_mice)].set_yticks([])
    ax2[len(list_of_mice)].set_xlim(extent)
    ax2[len(list_of_mice)].set_ylabel('Average', rotation=0)
    pf.save_figure(fig2, '/home/monzy/Dropbox/Documents/Talks/DLS/cnn_band_triggered_nll')

    # data_length = min(len(nll), len(common_bands))
    # print(np.corrcoef(nll[:data_length], common_bands[:data_length])[0,1])

def plot_nll(data_folder='Data', mouse=3, ax=None):
    if data_folder == 'Data':
        num_channel = 12
    else:
        num_channel = 6
    data = Datasets(num_channel=num_channel)
    data.load_single(mouse=mouse, dataset='validation', data_folder=data_folder)
    list_of_mice = data.list_of_mice_for_driven_task()
    nll = np.load(data_folder + '/ex_data_DLS_NLL/transformer2_meanvar_model' + list_of_mice[mouse] + 'nll.npy')

    band_data = np.load(data_folder + '/band_data/grad_data_' + list_of_mice[mouse] + '.npz')

    def plot_band(xx, xrange=np.arange(0, 500), yoffset=0.0):
        plt.plot(xx[xrange] + yoffset)

    if ax is None:
        fig, ax = plt.subplots(1, 2)

    for ss, start in enumerate([2000, 4000]):
        plt.sca(ax[ss])
        xrange = np.arange(start, start + 500)
        plot_band(band_data['cnn'], xrange=xrange, yoffset=0)
        plot_band(band_data['cnn_deep'], xrange=xrange, yoffset=1.1)
        plot_band(band_data['transformer2'], xrange=xrange, yoffset=2.2)

        # plt.plot(np.diff(data.tt[xrange]) * 100 - 2, '-k')
        plt.plot(data.yy[xrange] / 4 - 3, '-k')
        plt.plot(data.XX[xrange, 1] / 4 - 4, 'k')
        plt.plot(nll[xrange] / nll[xrange].max() - 2)
        plt.xlim([0, 500])
        plt.yticks([])
    print(np.corrcoef(band_data['transformer2'], 0.5 * (band_data['cnn'] + band_data['cnn_deep']))[0, 1])
    pf.save_figure(fig, '/home/monzy/Dropbox/Documents/Talks/DLS/cnn_grad_nll')
    return None
    
    
def plot_band_triggered_nll_average(data_folder='Data', top_percentile=0.99, ax2=None):
    list_of_mice = Datasets().list_of_mice_for_driven_task()
    extent = [-3, 3]
    fs = 102.25
    if ax2 is None:
        fig2, ax2 = plt.subplots(1, 1, figsize=(3, 4))
    traces_mice = []
    for mm in range(len(list_of_mice)):
        band_data = np.load(data_folder + '/band_data/grad_data_' + list_of_mice[mm] + '.npz')
        nll = np.load(data_folder + '/ex_data_DLS_NLL/transformer2_meanvar_model' + list_of_mice[mm] + 'nll.npy')
        # common_bands = band_data['cnn'] + band_data['cnn_deep'] + band_data['transformer2']
        # band_peaks, _ = find_peaks(common_bands, distance=1)
        common_bands = band_data['cnn'] * band_data['cnn_deep'] * band_data['transformer2'] * band_data['transformer']

        threshold_value = find_cutoff_value_for_top_percentile(common_bands,
                                                               top_percentile=top_percentile)

        # Step 3: Find indices of elements greater than or equal to the threshold value
        band_peaks = np.where(common_bands >= threshold_value)[0]
        nll = zscore(nll)
        threshold_value = np.mean(nll) + 2*np.std(nll)
        nll[nll < threshold_value] = 0

        tt, traces = pf.crop_traces_around_an_event(nll, np.arange(0, len(nll)) / fs, band_peaks / fs,
                                                    output_fs=20, extent=extent)

        traces_mice.append(traces.mean(0))

    traces_mice = np.asarray(traces_mice)
    ax2.plot(tt[0], traces_mice.mean(0), '-k')
    #ax2.set_yticks([])
    ax2.set_xlim(extent)
    ax2.set_ylabel('NLL')
    ax2.set_xlabel('Time from band (s)')
    plt.xlim([-1, 1])
    pf.save_figure(fig2, '/home/monzy/Dropbox/Documents/Talks/DLS/cnn_band_triggered_nll_average')

    # data_length = min(len(nll), len(common_bands))
    # print(np.corrcoef(nll[:data_length], common_bands[:data_length])[0,1])


if __name__ == '__main__':
    data_folder = 'Data'
    # run_all_mouse(data_folder=data_folder)
    # plot_all_mouse(data_folder=data_folder)
    # plot_all_model(data_folder=data_folder)
    #plot_band_triggered_nll(data_folder=data_folder)
    plot_band_triggered_nll_average(data_folder=data_folder)
    # plot_nll()
    plt.show()

