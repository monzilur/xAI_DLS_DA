from ModelAnalysis import BasicPlots, LoadPredictionData, GradAnalysis
from ModelTrainingTesting import Datasets
from panel_and_subplots_grid import make_figure_grid
import matplotlib.pyplot as plt
import numpy as np
from m1dls import prettyplot as prplt
from m1dls import event_aligned_plot_functions as pf
from m1dls import file_system_pythonspace_functions as fsf


def make_fig4a(mouse=8, ax=None):
    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation')
    if ax is not None:
        plt.sca(ax)
    ind = np.where(data.tt == 0)[0]
    plt.imshow(data.XX[ind[0]: ind[1]], aspect='auto', interpolation=None)
    plt.show()


def make_fig4b():
    fig, ax1, ax2, ax3, ax4, ax5 = make_figure_grid()
    rr = BasicPlots(plotoff=True, exp_datatype='all').plot()
    rr_across, *_ = BasicPlots(plotoff=True, exp_datatype='across_mouse').plot()
    rr_single, true_outputs, outputs, tt, all_grads = BasicPlots(
        plotoff=True, exp_datatype='single_mouse').plot()

    mouse_number, trial_numer = 2, 1

    all_data = LoadPredictionData('all')
    plt.sca(ax1[0])
    plt.plot(tt[mouse_number], true_outputs[mouse_number][trial_numer],
             color=prplt.lighten_color('tab:blue', 0.3))
    plt.plot(tt[mouse_number], outputs[mouse_number][trial_numer], 'k')
    plt.xlim([0, 30])
    prplt.xlabel('Time (s)')
    prplt.ylabel(pf.deltaFF0_string + ' (std)')
    ax1[0].set_title(f'r: {rr_single[mouse_number]:.2f}', prplt.fontdict_title,
                     y=1, pad=-10)
    ax1[0].yaxis.set_label_coords(-0.175, 0.45)

    event_list = [3, 84]
    for ii in range(2):
        extent = [-0.5, 2]
        all_traces = []
        all_traces_true = []
        for mouse in range(len(outputs)):
            tt[mouse] = tt[mouse] - event_list[ii]
            ind = (tt[mouse] >= extent[0]) & (tt[mouse] <= extent[1])
            all_traces.append(outputs[mouse][:, ind].mean(0))
            all_traces_true.append(true_outputs[mouse][:, ind].mean(0))
        all_traces = np.asarray(all_traces)
        all_traces_true = np.asarray(all_traces_true)
        tt_plot = tt[0][(tt[0] >= extent[0]) & (tt[0] <= extent[1])]

        plt.sca(ax4[2+ii])
        prplt.plot_with_sem(tt_plot, all_traces_true.transpose(), color='tab:blue')
        prplt.plot_with_sem(tt_plot, all_traces.transpose(), color='black')

        # plt.axvline(x=0, color='black')
        if ii == 1:
            prplt.x_axis_only()

        plt.sca(ax4[ii])
        plt.plot(tt_plot, all_traces_true[5], color='tab:blue')
        plt.plot(tt_plot, all_traces[5], color='black')

        if ii == 1:
            prplt.x_axis_only()

    prplt.xlabel('Time (s)', ax4[2:])
    prplt.ylabel(pf.deltaFF0_string + ' (std)', [ax4[0], ax4[2]])

    color_list = ['purple', 'green', 'black']
    ax = ax2[0]
    n = len(rr_across)
    x = np.arange(n) + 1
    width = 0.35
    bars1 = ax.bar(x - width / 2, rr_across, width, label='Across', color=color_list[0])
    bars2 = ax.bar(x + width / 2, rr_single, width, label='Single', color=color_list[2])
    prplt.xlabel('Mouse Index', [ax])
    prplt.ylabel('CC Values', [ax])
    ax.set_xticks(x)
    prplt.no_box(ax)

    ax = ax3[0]
    plt.sca(ax)
    width = 0.35
    x = np.arange(3) + width
    bars = ax.bar(x, [rr_across.mean(0), rr, rr_single.mean(0)], width, color=color_list)
    ax.set_xticks(x)
    ax.set_xticklabels(['Across', 'All', 'Single'])
    plt.xticks(rotation=40)
    prplt.ylabel('CC', [ax])
    prplt.no_box()

    ax5[0].axvline(x=0, color='black')
    kk = 1
    for mouse in [2, 4, 9]:
        grads = all_grads[mouse]
        t_steps = grads.shape[-1]

        ax5[0].plot(np.linspace(-(t_steps/160), (t_steps/160), t_steps),
                    grads.mean(0)/grads.mean(0).max() + kk, 'gray')
        kk += 1
    all_grads = np.concatenate(all_grads).mean(0)
    ax5[0].plot(np.linspace(-(t_steps / 160), (t_steps / 160), t_steps),
        all_grads / all_grads.max(), 'red')
    prplt.xlabel('Time (s)', ax5)
    prplt.ylabel('Dependence', ax5)
    prplt.no_box(ax5[0])
    ax5[0].spines['left'].set_bounds(0, 1)
    ax5[0].spines['left'].set_linewidth(2)
    ax5[0].set_yticks([0, 1], labels=['0', '1'])
    pf.save_figure(fig, 'Figures/fig4b')
    plt.show()


def make_fig4c(exp_datatype='twofeat', mouse=2):
    rand_ind = np.arange(2100, 2420)
    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation')
    N = 8000
    grad_data = GradAnalysis(exp_datatype=exp_datatype, mouse=mouse, grad_ind=(0, N))
    print(data.XX.shape, grad_data.prediction_data['grads'].shape)
    grad_data.grads = grad_data.grads[:N]
    grad_data.normalize()
    plt.subplot(3, 1, 1)
    grad_data.plot_random_traces_xy(grad_data.grads[rand_ind], rand_ind)
    plt.plot(np.linspace(0, len(rand_ind), len(rand_ind)), data.XX[rand_ind, 0])
    plt.subplot(3, 1, 2)
    plt.imshow(grad_data.grads.transpose(), aspect='auto')

    plt.subplot(3, 1, 3)
    plt.imshow(grad_data.transform_axis().transpose(), aspect='auto')
    # plt.axhline(y=320, color='gray')
    plt.plot(np.linspace(0, N, N), data.XX[:N, 4]*100+500, '-r')
    plt.plot(np.linspace(0, N, N), data.XX[:N, 0] * 100 + 500, '-g')
    plt.xlim([400, N])
    plt.show()


def separate_limb(exp_datatype='single_mouse', mouse=2, grad_ind=(0, 8000)):
    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation')
    grads_contra = GradAnalysis(exp_datatype=exp_datatype, mouse=mouse, grad_ind=grad_ind, mode='contra')
    grads_ipsi = GradAnalysis(exp_datatype=exp_datatype, mouse=mouse, grad_ind=grad_ind, mode='ipsi')
    fig, ax = plt.subplots(2, 1)
    plt.sca(ax[0])
    plt.imshow(grads_contra.transform_axis().transpose(), aspect='auto')
    plt.plot(data.XX[grad_ind[0]: grad_ind[1], 1] * 100 + 500, '-k')

    plt.sca(ax[1])
    plt.imshow(grads_ipsi.transform_axis().transpose(), aspect='auto')
    plt.plot(data.XX[grad_ind[0]: grad_ind[1], 4] * 100 + 500, '-k')
    plt.tight_layout()
    plt.show()


def make_fig4d(exp_datatype='single_mouse', filename='cnn_deep_model', mouse=2, grad_ind=(0, 7200)):
    from scipy.signal import hilbert
    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation')
    grad_data = GradAnalysis(exp_datatype=exp_datatype, mouse=mouse, grad_ind=grad_ind,
                             filename=filename)
    color = grad_data.transform_axis().mean(1)
    color = color/color.max()
    analytic_contra = hilbert(data.XX[grad_ind[0]: grad_ind[1], 1])
    analytic_ipsi = hilbert(data.XX[grad_ind[0]: grad_ind[1], 4])

    instantaneous_phase = np.angle(analytic_contra)
    t = np.log2(1 + data.tt[grad_ind[0]: grad_ind[1]])

    plt.figure(figsize=(4, 4))
    # ax = plt.subplot(111, projection='polar')
    # ax.set_theta_direction(-1)  # Reverse the direction of theta
    # ax.set_theta_offset(np.pi / 2.0)  # Offset theta to start at the top
    # polar_plot = ax.scatter(instantaneous_phase, t, c=color, cmap='viridis', marker='.', s=10)
    # plt.title('Instantaneous Phase in Polar Coordinates')

    plt.axhline(y=0, color='black')
    plt.plot(instantaneous_phase)
    plt.plot(data.XX[grad_ind[0]: grad_ind[1], 1])
    plt.plot(data.yy[grad_ind[0]: grad_ind[1]])

    # plt.plot(data.yy[grad_ind[0]: grad_ind[1]])
    # plt.hist(instantaneous_phase * 180 / np.pi, color='black')
    plt.xlabel('Running phase (degree)')
    plt.ylabel('# of samples')
    plt.show()


def make_fig4e(mouse=0):
    N = 10000
    fig2, ax2 = plt.subplots(1, 1, figsize=(20, 8))
    def plot_grads(filename='cnn_model', exp_datatype='all'):
        grad_data = GradAnalysis(exp_datatype=exp_datatype, mouse=mouse, grad_ind=(0, N),
                                 filename=filename)
        grad_data.grads = grad_data.grads[:N]
        grad_data.normalize()
        plt.imshow(grad_data.transform_axis().transpose(), aspect='auto', vmin=0)#,
                   # vmax=grad_data.transform_axis().transpose().mean() + 8*grad_data.transform_axis().transpose().std())
        # plt.axvline(x=3*80, color='gray')
        # plt.axvline(x=93*80, color='gray')
        plt.xlim([0, N])
        plt.title(filename)

    fig, ax = plt.subplots(5, 1, figsize=(20, 8))

    model_list = ['cnn_model', 'cnn_deep_model', 'transformer']
    for mm, model in enumerate(model_list):
        plt.sca(ax[mm])
        plot_grads(filename=model, exp_datatype='single_mouse')

    plt.sca(ax[3])
    plot_grads(filename='cnn_model', exp_datatype='twofeat')

    data = Datasets()
    data.load_single(mouse=mouse, dataset='validation')
    plt.sca(ax[4])
    plt.plot(data.XX[:N, 1], '-k')
    plt.plot(data.XX[:N, 4], '-b')
    plt.xlim([0, N])
    plt.title('Paw data')
    plt.legend(['Contra', 'Ipsi'])

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    import os, sys
    command = fsf.show_message_for_commands(argv=sys.argv, script_path=os.path.abspath(__file__))
    eval(command + '()')




