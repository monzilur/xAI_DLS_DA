import glob, os
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample, bessel
from scipy.stats import zscore
from GLM.glm_photometry_data import nan_interp
dropbox = glob.glob(os.getenv('HOME') + '/Dropbox/')[0]


def process_data_for_model(session_folder=dropbox + 'Exp_data_Cornell/DLS_data/mouse_Ivan_project/SCPO_08/01_25_2023/09/',
                           output_fs=80, datatype_np=np.float32):
    bodypart_names = ['earNx', 'earNy', 'shoulderNx', 'shoulderNy', 'elbowNx',
                       'elbowNy', 'wristNx', 'wristNy', 'digitsNx', 'digitsNy'][4:]
    photometry_data = np.load(session_folder + 'photometry_data.npy', allow_pickle=True).item()
    ipsi_data = np.load(session_folder + 'paw_data_left.npy', allow_pickle=True).item()
    contra_data = np.load(session_folder + 'paw_data_right.npy', allow_pickle=True).item()
    ttL = np.load(session_folder + 'pawtimings.npy')
    camera_fs = int(1 / np.diff(ttL).mean())

    order = 5
    downsample_rate = int(camera_fs/output_fs)
    ttL = ttL[::downsample_rate]
    # ttL = np.linspace(ttL[0], ttL[-1], output_fs * (ttL[-1] - ttL[0]))

    sos_low = butter(order, Wn=int(output_fs/2), fs=photometry_data['fs'], btype='low', analog=False, output='sos')
    sub = sosfiltfilt(sos_low, photometry_data['sub'])
    sub = np.interp(ttL, photometry_data['ts'], sub)

    startPoints = photometry_data['startPoints'] - photometry_data['startPoints'][0]
    endPoints = photometry_data['endPoints'] - photometry_data['startPoints'][0]

    # sos_low = butter(order, Wn=8, fs=camera_fs, btype='low', analog=False, output='sos')
    allbodydata_ipsi = np.array([sosfiltfilt(sos_low, ipsi_data[key])[::downsample_rate] for key in bodypart_names]).T
    allbodydata_ipsi[:, 1::2] = 240 - allbodydata_ipsi[:, 1::2]

    allbodydata_contra = np.array([sosfiltfilt(sos_low, contra_data[key])[::downsample_rate] for key in bodypart_names]).T
    allbodydata_contra[:, 1::2] = 240 - allbodydata_contra[:, 1::2]

    allbodydata_ipsi = nan_interp(allbodydata_ipsi)
    allbodydata_contra = nan_interp(allbodydata_contra)

    data_session = []
    pre_post_period = 0
    for ii in range(len(startPoints)):
        data_trial = {}
        ttL_ind = np.where((ttL >= startPoints[ii] - pre_post_period) & \
                           (ttL <= endPoints[ii] + pre_post_period))[0]
        data_trial['X_contra'] = datatype_np(allbodydata_contra[ttL_ind, ::2])
        data_trial['Y_contra'] = datatype_np(allbodydata_contra[ttL_ind, 1::2])
        data_trial['X_ipsi'] = datatype_np(allbodydata_ipsi[ttL_ind, ::2])
        data_trial['Y_ipsi'] = datatype_np(allbodydata_ipsi[ttL_ind, 1::2])
        data_trial['tt'] = datatype_np(ttL[ttL_ind])
        data_trial['tt'] = datatype_np(data_trial['tt'] - data_trial['tt'][0] - pre_post_period)
        data_trial['DA'] = datatype_np(sub[ttL_ind])
        data_session.append(data_trial)
    return data_session


class ConcatenateAllSessions:
    def __init__(self, number_of_features=6, datatype=np.float32):
        self.dims = (0, number_of_features)
        self.xx_concat = None
        self.yy_concat = None
        self.tt_concat = None
        self.xx = []
        self.yy = []
        self.tt = []

    # def get_session_data(self, session_folder='Data/DLS_data/mouse_Ivan_project/SCPO_08/01_25_2023/09/'):
    #     self.data_session = process_data_for_model(session_folder, output_fs=self.output_fs)

    def get_trial_data(self, data_session, trial_ind):
        for ii in trial_ind:
            paw_DA_data = data_session[ii]
            # XX.append(paw_DA_data['X_contra'])
            self.xx.append(zscore(np.concatenate([paw_DA_data['X_contra'], paw_DA_data['Y_contra'],
                                             paw_DA_data['X_ipsi'], paw_DA_data['Y_ipsi']], axis=1)))
            self.yy.append(zscore(paw_DA_data['DA']))
            self.tt.append(paw_DA_data['tt'])

    def output_data(self):
        self.xx_concat = np.concatenate(self.xx)
        self.yy_concat = np.concatenate(self.yy)
        self.tt_concat = np.concatenate(self.tt)
        return self.xx_concat, self.yy_concat, self.tt_concat

    @staticmethod
    def split_array(n):
        # Generate a random permutation of integers from 0 to n-1
        randomized_array = np.random.permutation(n)

        # Calculate the indices for splitting the array
        first_split = int(0.2 * n)
        second_split = int(0.2 * n)

        # Split the array into three parts
        first_part = randomized_array[:first_split]
        second_part = randomized_array[first_split:first_split + second_split]
        third_part = randomized_array[first_split + second_split:]

        first_part, second_part, third_part = [n-1], [4], [i for i in range(n) if i != 4 and i != n-1]

        return first_part, second_part, third_part


def make_miniproject(list_of_mice=['SPO_01', 'SPO_03'],
                     storage_folder='MiniProject/',
                     data_folder=dropbox + 'Exp_data_Cornell/DLS_data/mouse_Ivan_project/'):
    list_of_ex_data_files = ['photometry_data.npy', 'paw_data_left.npy', 'paw_data_right.npy']
    print(list_of_mice)

    if not os.path.isdir(storage_folder):
        os.makedirs(storage_folder)

    training = ConcatenateAllSessions()
    validation = ConcatenateAllSessions()
    test = ConcatenateAllSessions()
    output_fs = 80

    kk = 1
    for mouse in list_of_mice:
        list_of_days = sorted(os.listdir(data_folder + mouse + '/'))[:5]
        for dd, day in enumerate(list_of_days):
            list_of_sessions = sorted(os.listdir(data_folder + mouse + '/' + day))
            for ss, session in enumerate(list_of_sessions):
                list_of_files = []
                session_folder = data_folder + mouse + '/' + day + '/' + session + '/'
                for file in list_of_ex_data_files:
                    list_of_files.extend(glob.glob(session_folder + file))
                if len(list_of_files) == 3:
                    # if kk > 1:
                    #     break
                    print(session_folder)
                    data_session = process_data_for_model(session_folder, output_fs=output_fs)
                    test_ind, valid_ind, train_ind = ConcatenateAllSessions.split_array(len(data_session))

                    training.get_trial_data(data_session=data_session, trial_ind=train_ind)

                    validation.get_trial_data(data_session=data_session, trial_ind=valid_ind)

                    test.get_trial_data(data_session=data_session, trial_ind=test_ind)


        kk += 1

    file = storage_folder + 'training_data.npz'
    np.savez(file, x=training.output_data()[0], y=training.output_data()[1], tt=training.output_data()[2])

    file = storage_folder + 'validation_data.npz'
    np.savez(file, x=validation.output_data()[0], y=validation.output_data()[1], tt=validation.output_data()[2])

    file = storage_folder + 'test_data.npz'
    np.savez(file, x=test.output_data()[0], y=test.output_data()[1], tt=test.output_data()[2])


if __name__ == '__main__':
    # # make full project
    # data_folder = dropbox + 'Exp_data_Cornell/DLS_data/mouse_Ivan_project/'
    # list_of_mice = sorted(os.listdir(data_folder))
    # list_of_mice.remove('SPD_08')
    # make_miniproject(list_of_mice=list_of_mice)
    #
    # # make mini project
    # make_miniproject()

    # # make separate mice
    mice_list = ['SPO_01', 'SPO_03']
    for mouse in mice_list:
        make_miniproject(list_of_mice=[mouse], storage_folder='MiniProject/' + mouse + '/')