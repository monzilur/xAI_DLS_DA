import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
from ModelTrainingTesting import Datasets
from ModelAnalysis import LoadPredictionData

data_folder = 'Data'

# Parameters
sample_rate = 102  # Hz
nyquist_rate = sample_rate / 2  # Nyquist frequency
cutoff_frequency = 10  # Hz
normalized_cutoff = cutoff_frequency / nyquist_rate

data = Datasets(num_channel=12)
mouse = 3
data.load_single(mouse=mouse, dataset='validation', data_folder=data_folder)
list_of_mice =data.list_of_mice_for_driven_task()

nll = np.load(data_folder + '/ex_data_DLS_NLL/transformer2_meanvar_model' + list_of_mice[mouse] + 'nll.npy')
sos_low = signal.bessel(
    N=5,                             # Filter order
    Wn=normalized_cutoff,            # Normalized cutoff frequency
    btype='low',                     # Low-pass filter
    analog=False,                    # Digital filter (not analog)
    output='sos'                     # Second-order sections for stability
)

nice_tt, nice_nll = LoadPredictionData.chunk_data_into_trials(data.tt, nll[:len(data.tt)])
nice_tt, nice_yy = LoadPredictionData.chunk_data_into_trials(data.tt, data.XX[:,3])

plt.plot(nice_tt, nice_nll[0])
plt.plot(nice_tt, nice_yy[0])
# plt.plot(signal.sosfilt(sos_low, nll))
plt.show()