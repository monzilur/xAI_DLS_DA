from ModelTrainingTesting import ModelTrainingTesting, Datasets
from ModelArchitectures import NLLoss
from m1dls import file_system_pythonspace_functions as fsf
import numpy as np
import copy

data_folder = 'Data'

def train_and_validate_movement_model(exp_datatype='single_mouse'):
    model = ModelTrainingTesting(exp_datatype=exp_datatype, model_arch='CNN', num_epochs=5,
                                 h_bin=320, mult_factor=9728)
    model.create_model()
    model.set_device()
    model.select_storage_path()
    number_of_mice = len(model.list_of_mice)
    storage_path = data_folder + '/ex_data_DLS_predict_limb/'
    for mm in range(number_of_mice):
        model.select_storage_path(mouse=mm, storage_folder=storage_path)
        model.load_dataset(mouse=mm, dataset='training', exp_days='[0-4]')
        model.yy = copy.deepcopy(model.XX[:, 2])
        model.XX[:, 2] = np.random.randn(model.XX.shape[0]) * model.yy.std() + model.yy.mean()
        model.get_batch(batch_size=128, test=False)
        model.train_network(savedata=True)
        # model.load_model()
        model.load_dataset(mouse=mm, dataset='validation', exp_days='[0-4]')
        model.get_batch(batch_size=1280, test=True)
        model.prediction_and_save(savedata=True)


def train_and_validate_twofeat_model(exp_datatype='single_mouse'):
    model = ModelTrainingTesting(exp_datatype=exp_datatype, model_arch='cnn', num_epochs=5,
                                 h_bin=320, mult_factor=9728)
    model.create_model()
    model.set_device()
    model.select_storage_path()
    number_of_mice = len(model.list_of_mice)
    storage_path = data_folder + '/ex_data_DLS_twofeat/'
    for mm in range(number_of_mice):
        model.select_storage_path(mouse=mm, storage_folder=storage_path)
        model.load_dataset(mouse=mm, dataset='training', exp_days='[0-4]')
        model.XX[:, [0, 2, 3, 5]] = 0
        model.get_batch(batch_size=128, test=False)
        model.train_network(savedata=True)
        # model.load_model()
        model.load_dataset(mouse=mm, dataset='validation', exp_days='[0-4]')
        model.get_batch(batch_size=1280, test=True)
        model.prediction_and_save(savedata=True)


def train_and_validate_nll_model(exp_datatype='single_mouse', h_bin=320, delay=0):
    model = ModelTrainingTesting(exp_datatype=exp_datatype, model_arch='transformer2_meanvar',
                                 num_epochs=5, h_bin=h_bin, mult_factor=9728)
    model.create_model(output_dim=12*2)
    model.set_device()
    model.select_storage_path()
    number_of_mice = len(model.list_of_mice)
    storage_path = data_folder + '/ex_data_DLS_NLL/'
    nll_loss = NLLoss()
    criterion = lambda output, target: nll_loss(output.reshape(-1,2), target.reshape(-1))
    for mm in range(number_of_mice):
        print('Mouse: ', str(mm), 'Training ...')
        # model.model.reset_parameters()
        model.select_storage_path(mouse=mm, storage_folder=storage_path)
        model.load_dataset(mouse=mm, dataset='training', exp_days='[0-4]', data_folder=data_folder)
        model.yy = copy.deepcopy(model.XX)
        model.XX = np.vstack((np.zeros((h_bin + delay, model.XX.shape[1])), model.XX))[:-h_bin-delay, :]
        model.get_batch(batch_size=128, test=False)
        model.train_network(savedata=True, criterion=criterion)
        # model.load_model()
        model.load_dataset(mouse=mm, dataset='validation', exp_days='[0-4]', data_folder=data_folder)
        model.yy = copy.deepcopy(model.XX)
        model.XX = np.vstack((np.zeros((h_bin + delay, model.XX.shape[1])), model.XX))[:-h_bin - delay, :]
        model.get_batch(batch_size=1280, test=True)
        outputs, true_outputs = model.prediction_and_save(savedata=False, calculate_nll=True)
        nll = np.zeros((outputs.shape[0],))
        for ii in range(len(outputs)):
            nll[ii] = nll_loss(outputs[ii].unsqueeze(0), true_outputs[ii].unsqueeze(0))
        np.save(model.savefile + 'nll', nll)


def test_model(exp_datatype='single_mouse', model_arch='cnn_deep',
                             num_epochs=1, dev_ID=0, h_bin=320):

    storage_folder = data_folder + '/ex_data_DLS_single_mouse/'

    if model_arch == 'cnn':
        mult_factor = 9728
    else:
        mult_factor = 3072

    def make_model():
        model = ModelTrainingTesting(exp_datatype=exp_datatype, model_arch=model_arch,
                                 mult_factor=mult_factor, h_bin=h_bin, num_epochs=num_epochs,
                                num_channel=6)
        return model
    model = make_model()
    model.create_model()
    model.set_device(dev_ID=dev_ID)
    if exp_datatype != 'all':
        number_of_mice = len(Datasets().list_of_mice_for_driven_task())
    else:
        number_of_mice = 1

    # Training
    for mm in range(number_of_mice):
        print('Mouse: ', str(mm), 'Testing ...')
        model.select_storage_path(mouse=mm, storage_folder=storage_folder, suffix='')
        model.load_model()
        model.load_dataset(mouse=mm, dataset='validation', exp_days='[0-4]')
        model.get_batch(batch_size=1024, test=True)
        model.prediction_and_save(savedata=True, suffix='_predicted_outputs_validation.npz')


if __name__ == '__main__':
    import os, sys
    command = fsf.show_message_for_commands(argv=sys.argv, script_path=os.path.abspath(__file__))
    eval(command + '()')