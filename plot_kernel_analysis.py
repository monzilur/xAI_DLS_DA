from ModelAnalysis import GradAnalysis
from ModelTrainingTesting import Datasets
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from m1dls import event_aligned_plot_functions as pf
from m1dls import prettyplot as prplt


class TrainDeconvModel:
    def __init__(self, mouse=8, num_epochs=10000, kernel_size=80, num_kernels=3, band_width=0.01,
                 data_folder='Data_X_contra_X_ipsi'):
        self.mouse = mouse
        self.data_folder = data_folder
        self.grad_file = self.data_folder + '/grad_data.npy'
        self.model_filename = self.data_folder + '/deconv_model'
        self.delta_signal = None
        self.da_signal = None
        self.num_epochs = num_epochs
        self.kernel_size = kernel_size
        self.num_kernels = num_kernels
        self.mask = None
        self.band_width = band_width
        self.model_output = None
        self.traces = None
        self.tt = None

    def get_grad_band(self):
        filename = 'transformer_model'
        exp_datatype = 'single_mouse'
        grad_data = GradAnalysis(exp_datatype=exp_datatype, mouse=self.mouse, grad_ind=(0, -1),
                                 filename=filename, data_folder=self.data_folder)
        grad_data.gradient_bands()
        np.save(self.grad_file, grad_data.grad_band)

    def load_data(self, shuffle=False):
        grad_band = np.load(self.grad_file)
        data = Datasets()
        data.load_single(mouse=self.mouse, dataset='validation', data_folder=self.data_folder)
        print(grad_band.shape, data.yy.shape)
        self.da_signal = torch.tensor(data.yy[:80000], dtype=torch.float32)
        self.delta_signal = torch.tensor(grad_band[:80000], dtype=torch.float32)
        self.delta_signal[self.delta_signal < self.band_width] = 0
        self.delta_signal[self.delta_signal >= self.band_width] = 1
        ind = np.diff(self.delta_signal) == 1
        ind = np.insert(ind, 0, False)
        self.delta_signal[ind] = 1
        self.delta_signal[~ind] = 0
        if shuffle:
            self.shuffle_delta_signal()
        self.mask = np.convolve(self.delta_signal, np.ones(self.kernel_size), 'same')
        self.mask[self.mask > 0.5] = 1

    def shuffle_delta_signal(self):
        half_ind = int(len(self.delta_signal)/2)
        first_half = self.delta_signal[:half_ind].detach().clone()
        self.delta_signal[:len(self.delta_signal[half_ind:])] = self.delta_signal[half_ind:]
        self.delta_signal[len(self.delta_signal[half_ind:]):] = first_half

    def train_deconv_model(self):
        # self.load_data()
        deconv_da = DeconvolveDA(self.delta_signal, self.da_signal, num_kernels=self.num_kernels,
                                 num_epochs=self.num_epochs, kernel_size=self.kernel_size)
        deconv_da.save_model(filename=self.model_filename + '_untrained')
        deconv_da.train()
        deconv_da.save_model(filename=self.model_filename)
        self.model_output = deconv_da.model_output()

    def plot_event_aligned(self):
        eventPoints = np.where(self.delta_signal == 1)[0]
        ts = np.arange(0, len(self.da_signal))/80
        self.tt, self.traces = pf.crop_traces_around_an_event(self.da_signal, ts, eventPoints,
                                                    extent=[-2, 5], output_fs=10)
        plt.plot(self.tt[0], self.traces.mean(0))

    def plot(self):
        # self.load_data()
        deconv_da = DeconvolveDA(self.delta_signal, self.da_signal, num_kernels=self.num_kernels,
                                 num_epochs=self.num_epochs, kernel_size=self.kernel_size)
        mask_ind = self.mask > 0.5

        def plot_it(col=0):
            plt.subplot(3, 2, 1 + col)
            plt.plot(self.da_signal * self.mask, color='gray')
            plt.plot(self.delta_signal, color='black')
            plt.plot(deconv_da.model_output(), color='green')
            plt.subplot(3, 2, 3 + col)
            plt.plot(deconv_da.weights())
            plt.subplot(3, 2, 5 + col)
            plt.plot(deconv_da.kernel_values())

        deconv_da.load_model(filename=self.model_filename + '_untrained')
        plot_it()
        deconv_da.load_model(filename=self.model_filename)
        plot_it(col=1)
        print(f'r squared: '
              f'{np.corrcoef(self.da_signal, deconv_da.model_output())[0, 1]**2:.4f}')
        print(f'r squared: '
              f'{np.corrcoef(self.da_signal[mask_ind], deconv_da.model_output()[mask_ind])[0, 1]**2:.4f}')


class DeconvolveDA:
    def __init__(self, delta_signal, da_signal, kernel_size=2*80,
                 num_epochs=1000, lr=0.05, num_kernels=3):
        # Initialize kernels (example with two kernels)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_kernels = num_kernels
        self.delta_signal = delta_signal
        self.repeated_signal = self.delta_signal.unsqueeze(0).repeat(self.num_kernels, 1).unsqueeze(0)
        self.kernel_weights = (self.repeated_signal * torch.rand(self.repeated_signal.shape))
        self.kernel_weights = self.kernel_weights.to(dtype=torch.float32).requires_grad_(True)
        self.da_signal = da_signal
        self.weight_mask = torch.zeros_like(self.kernel_weights).requires_grad_(False)
        self.kernels = torch.randn(size=(1, self.num_kernels, kernel_size),
                                   requires_grad=True, dtype=torch.float32)
        self.num_epochs = num_epochs # Training loop
        self.lr = lr
        # self.start_kernel = get_start_end_kernel(event='start')
        # self.end_kernel = get_start_end_kernel(event='end')
        # self.kernels = torch.tensor(np.array([self.start_kernel]),
        #                             dtype=torch.float32).unsqueeze(0)

    def __call__(self, *args, **kwargs):
        return self.model()

    def model(self):
        return F.conv1d(self.repeated_signal * self.kernel_weights, self.kernels, padding='same').view(-1)

    def weight_max(self):
        _, max_indices = self.kernel_weights.abs().max(dim=1, keepdim=True)
        return self.weight_mask.scatter(1, max_indices, 1)

    def train(self):
        # Loss function
        loss_fn = nn.MSELoss()
        # Optimizer
        optimizer = optim.Adam([self.kernels, self.kernel_weights], lr=self.lr)
        for epoch in range(self.num_epochs):
            optimizer.zero_grad()
            # Forward pass
            reconstructed_signal = self.model()
            # Compute loss
            loss = loss_fn(reconstructed_signal, self.da_signal)
            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{self.num_epochs}], Loss: {loss.item():.4f}')

    def kernel_values(self):
        return self.kernels.squeeze().detach().numpy().transpose()

    def weights(self):
        return self.kernel_weights.squeeze(0).detach().numpy().transpose()

    def model_output(self):
        return self.model().detach().numpy()

    def save_model(self, filename='saved_model'):
        torch.save([self.kernel_weights, self.kernels], filename + '.pt')

    def load_model(self, filename='saved_model'):
        data = torch.load(filename + '.pt')
        self.kernel_weights = data[0]
        self.kernels = data[1]


def get_start_end_kernel(event='start'):
    data = np.load('/home/monzy/Dropbox/Experiment_Codes/DLS_data_analysis/' + \
                   'saved_data/driven_and_free' + event + 'Points.npz', allow_pickle=True)
    mouse_list = list(data['traces_mice_driven'].item().keys())
    ind = (data['tt_driven'] >= 0) & (data['tt_driven'] <= 2)
    trace = []
    for mouse in mouse_list:
        trace.append(data['traces_mice_driven'].item()[mouse]['D4'].mean(0)[ind])
    trace = np.asarray(trace).mean(0)
    old_tt = np.linspace(0, 2, 41)
    new_tt = np.linspace(0, 2, 160)
    return np.interp(new_tt, old_tt, trace)/max(abs(trace))


if __name__ == '__main__':
    # exp_datatype = 'single_mouse'
    # data_folder = 'Data_time_uneven'
    # grad_data = GradAnalysis(exp_datatype=exp_datatype, mouse=2, grad_ind=(0, -1),
    #             filename='transformer_model', data_folder=data_folder)
    # grad_data.gradient_bands()
    # plt.plot(grad_data.grad_band)
    # fig = plt.figure(figsize=(11.69, 5))
    # tt = []
    # traces = []
    # for mouse in range(12):
    #     plt.subplot(4,4, mouse+1)
    #     model = TrainDeconvModel(mouse=mouse, num_epochs=500, num_kernels=1,
    #                              kernel_size=2*80)
    #     model.get_grad_band()
    #     model.load_data(shuffle=False)
    #     model.plot_event_aligned()
    #     traces.append(model.traces.mean(0))
    #     print(model.traces.shape)
    #     tt.append(model.tt[0])
    # plt.subplot(4,4,13)
    # plt.plot(tt[-1], np.asarray(traces).mean(0), '-k')
    # pf.save_figure(fig, 'Figures/band_aligned_DA')
    model = TrainDeconvModel(mouse=2, band_width=3, num_epochs=500,
                             num_kernels=1, kernel_size=1*25)
    model.get_grad_band()
    model.load_data(shuffle=False)
    model.train_deconv_model()
    model.plot()
    model.load_data(shuffle=True)
    model.train_deconv_model()
    model.plot()

    #
    # model.load_data(shuffle=True)
    # model.train_deconv_model()
    # model.load_data(shuffle=True)
    # model.plot()
    # # plt.plot(model.delta_signal, '-r')
    # # plt.plot(model.model_output, '-r')
    plt.show()