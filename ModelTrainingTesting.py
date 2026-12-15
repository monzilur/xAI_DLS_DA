import sys
import time, os
import numpy as np
from ModelArchitectures import CNN, EarlyStopping, CNNDeep, OneHLFF, LinearModel, NLLoss, CNNMeanVar
from Transformer import Transformer
import torch
from scipy.signal import hilbert
from colorednoise import powerlaw_psd_gaussian
from make_ex_data_single_mouse import load_ex_data
from make_ex_data_all_mice import ConcatenateAllSessions
from m1dls import file_system_pythonspace_functions as fsf


class GetBatch:
    def __init__(self, X_tensor, yy, batch_size=128, test=False):
        self.batch_size = batch_size
        self.dataloader = []
        self.X_tensor = X_tensor
        self.yy = yy
        self.test = test
        if self.test:
            self.zeros_padding_for_batch_data()
        self.number_of_batches = int(self.X_tensor.shape[0] / self.batch_size)
        self.batch_shape = (self.batch_size, self.X_tensor.shape[1], self.X_tensor.shape[2])
        self.flat_shape = (np.prod(self.batch_shape[:-1]), self.batch_shape[-1])
        self.beta = 1  # 1 for pink noise
        self.initialize()

    def initialize(self):
        if self.test:
            rand_ind = np.arange(self.X_tensor.shape[0])
        else:
            rand_ind = np.random.permutation(self.X_tensor.shape[0])
        for ii in range(self.number_of_batches):
            ind = np.arange(0, self.batch_size) + ii*self.batch_size
            self.dataloader.append(rand_ind[ind])
        self.iterator = iter(self.dataloader)

    def iterate(self):
        try:
            ind = next(self.iterator)
            image_batch, label_batch = (self.X_tensor[ind], self.yy[ind])
            # image_batch, label_batch = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.dataloader)
            ind = next(self.iterator)
            image_batch, label_batch = (self.X_tensor[ind], self.yy[ind])
        return torch.tensor(image_batch), torch.tensor(label_batch)

    def zeros_padding_for_batch_data(self):
        d1, d2, d3 = self.X_tensor.shape
        padding_length = self.batch_size - (d1 % self.batch_size)
        self.X_tensor = np.concatenate([self.X_tensor, np.zeros((padding_length, d2, d3))],
                                       dtype=np.float32)
        if len(self.yy.shape) == 1:
            self.yy = np.concatenate([self.yy, np.zeros((padding_length,))], dtype=np.float32)
        else:
            self.yy = np.concatenate([self.yy, np.zeros((padding_length,self.yy.shape[1]))], dtype=np.float32)
        return self.X_tensor, self.yy

    def generate_pink_noise(self):
        return torch.tensor(powerlaw_psd_gaussian(self.beta, self.flat_shape).reshape(self.batch_shape),
                            dtype=torch.float32)

    @staticmethod
    def tensorize(XX, h_bin=160):
        XX = torch.tensor(np.concatenate([np.zeros((h_bin, XX.shape[1])),
                        XX, np.zeros((h_bin - 1, XX.shape[1]))]), dtype=torch.float32)
        return np.float32(XX.unfold(dimension=0, size=h_bin * 2, step=1).detach().numpy())
    
    
class Datasets:
    def __init__(self, num_channel=12):
        self.XX, self.yy, self.tt = None, None, None
        self.num_channel = num_channel

    def list_of_mice_for_driven_task(self):
        return list(np.load('Data/ex_data_DLS_single_mouse/list_of_mice.npy'))
        
    def load_single(self, mouse=0, dataset='training', exp_days='[0-4]', data_folder='Data',
                    output_fs=80):
        self.mouse = mouse
        list_of_mice = self.list_of_mice_for_driven_task()
        self.mouse_name = list_of_mice[self.mouse]
        trials = '[0-3,5-7,9]'
        if dataset == 'validation':
            trials = '[4]'
        elif dataset == 'test':
            trials = '[8]'
        self.XX, self.yy, self.tt = load_ex_data(
            regex='data_' + self.mouse_name + '_day_' + exp_days + '_session_[0-9]_trial_' + trials + '*',
            num_channel=self.num_channel, data_folder=data_folder, output_fs=output_fs)

    def load_across(self, mouse=0, dataset='training', exp_days='[0-4]'):
        list_of_mice = self.list_of_mice_for_driven_task()
        self.mouse = mouse
        self.mouse_name = list_of_mice[self.mouse]
        if dataset == 'training':
            training_list = [pp for pp in list_of_mice if pp != self.mouse_name]
            data = ConcatenateAllSessions(number_of_features=self.num_channel)
            for new_mouse in training_list:
                data.xx, data.yy, data.tt = load_ex_data(
                    regex='data_' + new_mouse + '_day_[0-4]_session_[0-9]_trial_*',
                    num_channel=self.num_channel)
                data.concat_session()
            self.XX, self.yy, self.tt = data.output_data()[0], data.output_data()[1], data.output_data()[2]
        else:
            self.XX, self.yy, self.tt = load_ex_data(
                regex='data_' + self.mouse_name + '_day_' + exp_days + '_session_[0-9]_trial_*',
                num_channel=self.num_channel)

    def load_all(self, dataset='training'):
        storage_folder = 'Data/ex_data_DLS/driven/'
        data = np.load(storage_folder + dataset + '_data.npz')
        self.XX, self.yy, self.tt = data['x'], data['y'], data['tt']

    def tensorize(self, h_bin=160):
        self.XX = torch.tensor(np.concatenate([np.zeros((h_bin, self.XX.shape[1])),
                        self.XX, np.zeros((h_bin - 1, self.XX.shape[1]))]), dtype=torch.float32)
        return np.float32(self.XX.unfold(dimension=0, size=h_bin * 2, step=1).detach().numpy())


class ModelTrainingTesting(Datasets):
    def __init__(self, h_bin=160, exp_datatype='all', num_epochs=5,
                 lr=0.005, mult_factor=4608, net_width=128, model_arch='cnn', num_channel=12):
        super().__init__(num_channel=num_channel)
        self.h_bin = h_bin
        self.exp_datatype = exp_datatype
        self.num_epochs = num_epochs
        self.lr = lr
        self.mult_factor = mult_factor
        self.net_width = net_width
        self.data_iterator = None
        self.mouse = 0
        self.mouse_name = ''
        self.model_arch = model_arch
        self.savefile = fsf.filename_from_current_timestamp('untitled_' + self.model_arch + '_')
        self.loadfile = None
        self.storage_folder = ''
        self.device = None
        self.model = None
        self.list_of_mice = ['']
        self.device = 'cpu'

    def create_model(self, model_arch=None, output_dim=2):
        if model_arch is None:
            model_arch = self.model_arch
        if model_arch == 'cnn':
            self.model = CNN(number_of_features=self.num_channel, n=self.net_width,
                                   mult_factor=self.mult_factor,
                                   window_width=2 * self.h_bin).to(self.device)
        elif model_arch == 'cnn_deep':
            self.model = CNNDeep(number_of_features=self.num_channel, n=self.net_width,
                                   mult_factor=self.mult_factor,
                                   window_width=2 * self.h_bin).to(self.device)
        elif model_arch == 'transformer':
            self.model = Transformer(self.num_channel, 64, 1, 2,
                        1, 2 * self.h_bin, 128, 0.1).to(self.device)
        elif model_arch == 'transformer_nodropout':
            self.model = Transformer(self.num_channel, 64, 1, 2,
                        1, 2 * self.h_bin, 128, 0.1, cnn_dropout=0).to(self.device)
        elif model_arch == 'transformer2':
            self.model = Transformer(self.num_channel, 64, 1, 2,
                    2, 2 * self.h_bin, 128, 0.1).to(self.device)
        elif model_arch == 'FCFF':
            self.model = OneHLFF(2*self.h_bin*self.num_channel, 1, 40,
                                 window_width=2 * self.h_bin)
        elif model_arch == 'linear':
            self.model = LinearModel(self.h_bin*2, self.num_channel)
        elif model_arch == 'cnn_meanvar':
            self.model = CNNMeanVar(number_of_features=self.num_channel, n=self.net_width,
                                   mult_factor=self.mult_factor,
                                   window_width=2 * self.h_bin).to(self.device)
        elif model_arch == 'transformer2_meanvar':
            self.model = Transformer(self.num_channel, 64, output_dim, 2,
                    2, 2 * self.h_bin, 128, 0.1).to(self.device)
        else:
            print('Please select the correct model')

    def select_storage_path(self, storage_folder=None, mouse=0, suffix=''):
        if storage_folder is None:
            self.storage_folder = 'Data/ex_data_DLS/driven/'
            if self.exp_datatype != 'all':
                self.storage_folder = 'Data/ex_data_DLS_' + self.exp_datatype + '/'
        else:
            self.storage_folder = storage_folder
            if not os.path.isdir(storage_folder):
                os.makedirs(storage_folder)
                print('Created storage folder: ', storage_folder)
        self.list_of_mice = self.list_of_mice_for_driven_task()
        self.mouse_name = self.list_of_mice[mouse]
        self.savefile = self.storage_folder + self.model_arch + '_model' + suffix + self.mouse_name

    def load_dataset(self, mouse=0, dataset='training', exp_days='[0-4]',
                     data_folder='Data'):
        if self.exp_datatype == 'single_mouse':
            self.load_single(mouse=mouse, dataset=dataset, exp_days=exp_days,
                             data_folder=data_folder)
        elif self.exp_datatype == 'across_mouse':
            self.load_across(mouse=mouse, dataset=dataset, exp_days=exp_days)
        else:
            self.load_all(dataset=dataset)

    def get_batch(self, batch_size=128, test=False, tensorize_on=True):
        if tensorize_on:
            self.XX = self.tensorize(h_bin=self.h_bin)
        self.XX, self.yy = np.float32(self.XX), np.float32(self.yy)
        self.data_iterator = GetBatch(self.XX, self.yy, batch_size=batch_size, test=test)
        self.num_channel = self.XX.shape[1]

    def train_network(self, savedata=True, lr_scale_factor=0.1, val_iterator=None,
                      add_noise=False, criterion=None):
        # Loss and optimizer
        if self.model_arch in ['cnn_meanvar', 'transformer2_meanvar']:
            if criterion is None:
                criterion = NLLoss()
            else:
                pass
            self.lr = 0.0001
            # lr_scale_factor = 1
        else:
            criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        def lr_lambda(epoch):
            if epoch == 0:
                return 1.0  # No change to the initial learning rate
            else:
                return lr_scale_factor  # Scale the initial learning rate by 0.1
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        early_stopping = EarlyStopping(patience=10, delta=0.02)

        n_total_steps = len(self.data_iterator.dataloader)
        store_loss = list()
        t0 = time.time()
        self.model.train()
        for epoch in range(self.num_epochs):
            # self.data_iterator.initialize()
            for step in range(n_total_steps):
                # Get data
                images, labels = self.data_iterator.iterate()
                # if add_noise:
                #     images += self.data_iterator.generate_pink_noise()*0.05
                # Forward pass
                outputs = self.model(images.to(self.device))
                # Loss
                loss = criterion(outputs, labels.to(self.device))
                # Backward and optimize
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                store_loss.append(loss.item())

                if epoch == 0 and step <= 100 and (step+1) % 10 == 0:
                  print(f'Epoch [{epoch+1}/{self.num_epochs}], Step[{step+1}/{n_total_steps}], '
                         f'Loss: {loss.item():.4f}, Time Elapsed: {(time.time()-t0):.2f}')

                if epoch > 4 and val_iterator is not None and (step+1) % 100 == 0:
                    self.model.eval()
                    val_loss = 0
                    val_iterator.initialize()
                    for val_step in range(len(val_iterator.dataloader)):
                        images, labels = val_iterator.iterate()
                        with torch.no_grad():
                            outputs = self.model(images.to(self.device))
                            val_loss += criterion(outputs, labels.to(self.device)).item()
                    self.model.train()
                    early_stopping(val_loss)
                    print(f'Val Loss: {val_loss:.4f} ({early_stopping.best_loss:.3f} #{early_stopping.counter}), Time Elapsed: {(time.time() - t0):.2f}, {early_stopping.early_stop}', end='\r')
                    if early_stopping.early_stop:
                        break
            #scheduler.step()
            print(f'Epoch [{epoch+1}/{self.num_epochs}], Loss: {loss.item():.4f}, '
                  f'Time Elapsed: {(time.time()-t0):.2f}')
            if early_stopping.early_stop:
                break
        if savedata:
            self.model.save_model(self.savefile)
            np.save(self.savefile + 'loss.npy', np.array(store_loss))

    def set_device(self, dev_ID=0, cpu=False):
        if not cpu:
            self.device = torch.device("cuda:" + str(dev_ID) if torch.cuda.is_available() else "cpu")
            print("Device:", self.device)
            self.model.to(self.device)

    def load_model(self, filepath=None):
        if filepath is None:
            self.loadfile = self.savefile
        else:
            self.loadfile = filepath
        self.model, info = self.model.make_model_from_file(self.loadfile)
        self.model = self.model.to(self.device)
        print('Model Loaded: ', self.loadfile)
        self.h_bin = int(info['window_width'] / 2)

    def prediction_and_save(self, suffix='_predicted_outputs.npz', savedata=True,
                            calculate_nll=False, savegrad=True):
        self.model.eval()
        outputs = []
        true_outputs = []
        n_total_steps = len(self.data_iterator.dataloader)
        for ii in range(n_total_steps):
            images, labels = self.data_iterator.iterate()
            with torch.no_grad():
                outputs.append(self.model(images.to(self.device)).cpu())
                true_outputs.append(labels)
        outputs = torch.cat(outputs, dim=0).numpy()
        true_outputs = torch.cat(true_outputs, dim=0).numpy()

        if calculate_nll:
            return torch.tensor(outputs), torch.tensor(true_outputs)
        else:
            summed_grads = self.get_param_gradients()
            if savedata:
                if savegrad:
                    np.savez_compressed(self.savefile + suffix, outputs=outputs, true_outputs=true_outputs,
                             tt=self.tt, grads=summed_grads.mean(1).squeeze())
                    # np.save(self.savefile + '_summed_grads.npy', summed_grads)
                else:
                    np.savez_compressed(self.savefile + suffix, outputs=outputs, true_outputs=true_outputs,
                             tt=self.tt)
            print('Prediction data saved: ', self.savefile)

    def get_param_gradients(self, skip_sample=100):
        self.model.eval()
        n_total_steps = len(self.data_iterator.dataloader) - 1
        self.data_iterator.initialize()

        def cal_grad_of_input(images, labels):
            images.requires_grad_()
            outputs = torch.sum(self.model(images.to(self.device)), dim=0)
            if len(outputs.shape) != 0:
                outputs = outputs[0]
            outputs.backward()
            grad = (images.grad ** 2).cpu().numpy().squeeze()
            images.grad.zero_()
            return grad

        summed_grads = []
        images, labels = self.data_iterator.iterate()
        summed_grads.append(cal_grad_of_input(images, labels))
        t1 = time.time()
        for ii in range(n_total_steps):
            images, labels = self.data_iterator.iterate()

            percent_steps = 100 * ii / n_total_steps + 0.001
            print(f'{percent_steps:.2f}% complete. Time remaining: '
                  f'{(1 / 60) * (100 - percent_steps) * (time.time() - t1) / percent_steps:.2f} min', end='\r')
            # Accumulate gradients
            summed_grads.append(cal_grad_of_input(images, labels))
        self.XX = None
        self.data_iterator = None
        summed_grads = np.concatenate(summed_grads)
        return summed_grads

def get_fraction_of_data_from_one_mouse(model, mouse=0, percent=0.5):
    model.load_dataset(mouse=mouse, dataset='training', exp_days='[0-6]')
    ind = int(len(model.yy) * percent)
    ind = np.random.permutation(len(model.yy))[:ind]
    return model.XX[ind], model.yy[ind]

def get_pretraining_data(model, number_of_mice):
    pretrain_XX, pretrain_yy = get_fraction_of_data_from_one_mouse(model)
    for mm in [1, 4, 10]: #range(1, number_of_mice)
        XX, yy = get_fraction_of_data_from_one_mouse(model, mouse=mm)
        pretrain_XX = np.concatenate([pretrain_XX, XX])
        pretrain_yy = np.concatenate([pretrain_yy, yy])
    return pretrain_XX, pretrain_yy


def train_and_validate_model(exp_datatype='single_mouse', model_arch='cnn_deep',
                             num_epochs=1, dev_ID=0, lr_scale_factor=0.1, h_bin=320,
                             pretraining=False):
    storage_folder = 'Data/ex_data_DLS_single_mouse/'

    if model_arch == 'cnn':
        mult_factor = 9728
    else:
        mult_factor = 3072

    def make_model(lr=0.001):
        if model_arch.startswith('cnn'):
            lr = 0.005
        model = ModelTrainingTesting(exp_datatype=exp_datatype, model_arch=model_arch,
                                 mult_factor=mult_factor, h_bin=h_bin, num_epochs=num_epochs,
                                 lr=lr)
        return model
    model = make_model()
    val_model = make_model()
    model.create_model()
    model.set_device(dev_ID=dev_ID)
    if exp_datatype != 'all':
        number_of_mice = len(Datasets().list_of_mice_for_driven_task())
    else:
        number_of_mice = 1

    # Pretraining
    if pretraining:
        pretrained_model_path = '/home/monzy/tmp/pretrained_network_' + model_arch
        model.savefile = pretrained_model_path
        pretrain_XX, pretrain_yy = get_pretraining_data(model, number_of_mice)
        model.XX, model.yy = pretrain_XX, pretrain_yy
        # model.load_dataset(mouse=2, dataset='training', exp_days='[0-6]')
        model.get_batch(batch_size=128, test=False)
        if model_arch.startswith('transformer'):
            model.num_epochs = 10
        else:
            model.num_epochs = 5
        model.train_network(savedata=True, lr_scale_factor=lr_scale_factor, add_noise=False)

    # Training
    for mm in range(number_of_mice):
        # if mm == 1:
        #     break
        print('Mouse: ', str(mm), 'Training ...')
        if pretraining:
            model.load_model(filepath=pretrained_model_path)
        # else:
        #     model.model.reset_parameters()
        model.select_storage_path(mouse=mm, storage_folder=storage_folder, suffix='')
        model.load_dataset(mouse=mm, dataset='training', exp_days='[0-6]')
        model.get_batch(batch_size=128, test=False)
        # val_model.load_dataset(mouse=mm, dataset='validation', exp_days='[0-6]')
        # val_model.get_batch(batch_size=9600, test=False)
        model.num_epochs = num_epochs
        model.train_network(savedata=True, lr_scale_factor=lr_scale_factor, add_noise=True)#,
                            # val_iterator=val_model.data_iterator)
        print('Mouse: ', str(mm), 'Validation ...')
        # model.load_model()
        model.load_dataset(mouse=mm, dataset='validation', exp_days='[0-4]')
        model.get_batch(batch_size=1024, test=True)
        model.prediction_and_save(savedata=True)


if __name__ == '__main__':
    if len(sys.argv) > 3:
        num_epochs = int(sys.argv[3])
    else:
        num_epochs = 5

    if len(sys.argv) > 2:
        dev_ID = sys.argv[2]
    else:
        dev_ID = 1

    if len(sys.argv) > 1:
        model_arch = sys.argv[1]
    else:
        model_arch = 'cnn_deep'

    train_and_validate_model(exp_datatype='single_mouse', model_arch=model_arch,
                             num_epochs=num_epochs, dev_ID=dev_ID)

