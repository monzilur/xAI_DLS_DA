import glob, os
import numpy as np
from scipy.stats import zscore
from make_ex_data_all_mice import process_data_for_model
dropbox = glob.glob(os.getenv('HOME') + '/Dropbox/')[0]


def mean_centering(xx):
    return xx - np.min(xx, 0)

def load_ex_data(regex='data_SCPO_[0-9][0-9]_day_1*', num_channel=12, output_fs=80,
                 data_folder='Data'):
    storage_folder = data_folder + '/ex_data_DLS_single_mouse/data_files/'
    list_of_files = sorted(glob.glob(storage_folder + regex))
    # dict_keys(['X_contra', 'Y_contra', 'X_ipsi', 'Y_ipsi', 'tt', 'DA'])
    XX = []
    yy = []
    tt = []
    for file in list_of_files:
        paw_DA_data = np.load(file, allow_pickle=True).item()
        # XX.append(paw_DA_data['X_contra'])
        if num_channel == 12:
            XX.append(zscore(np.concatenate([paw_DA_data['X_contra'], paw_DA_data['Y_contra'],
                                      paw_DA_data['X_ipsi'], paw_DA_data['Y_ipsi']], axis=1)))
        elif num_channel == 3:
            XX.append(zscore(paw_DA_data['X_contra']))
        else:
            XX.append(zscore(np.concatenate([paw_DA_data['X_contra'],
                                             paw_DA_data['X_ipsi']], axis=1)))
        yy.append(zscore(paw_DA_data['DA']))
        tt.append(paw_DA_data['tt'])
    XX = np.concatenate(XX)
    yy = np.concatenate(yy)
    tt = np.concatenate(tt)
    return np.float32(XX), np.float32(yy), np.float32(tt)


if __name__ == '__main__':
    data_folder = dropbox + 'Exp_data_Cornell/DLS_data/mouse_Ivan_project/'
    storage_folder = 'Data/ex_data_DLS_single_mouse/'
    list_of_ex_data_files = ['photometry_data.npy', 'paw_data_left.npy', 'paw_data_right.npy']

    list_of_mice = sorted(os.listdir(data_folder))
    list_of_mice.remove('SPD_08')
    print(list_of_mice)

    output_fs = 80

    kk = 1
    for mouse in list_of_mice:
        list_of_days = sorted(os.listdir(data_folder + mouse + '/'))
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
                    print(1/np.diff(data_session[0]['tt']).mean(), 'Hz')
                    # print(data_session)
                    for ii in range(len(data_session)):
                        filename = 'data_' + mouse + '_day_' + str(dd) + '_session_' + str(ss) + '_trial_' + str(ii) + '.npy'
                        np.save(storage_folder + 'data_files/' + filename, data_session[ii], allow_pickle=True)
        kk += 1
    np.save(storage_folder + 'list_of_mice.npy', list_of_mice)




