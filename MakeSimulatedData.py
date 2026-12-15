import numpy as np
import colorednoise as cn
import matplotlib.pyplot as plt


class SignalSimulator:
    def __init__(self, time_interval_s, fs_Hz, run_speed_Hz=0.5, kernel_window_s=10,
                 kernel_height=1, lambda_fast=15, lambda_slow=4.0):
        self.time_interval_s = time_interval_s
        self.fs_Hz = fs_Hz
        self.run_speed_Hz = run_speed_Hz
        self.kernel_window_s = kernel_window_s
        self.kernel_height = kernel_height
        self.lambda_fast = lambda_fast
        self.lambda_slow = lambda_slow

    @staticmethod
    def make_noise(n, large_n=10000, z_score=False):
        noise = cn.powerlaw_psd_gaussian(1, large_n)
        if z_score:
            noise = (noise - np.mean(noise)) / np.std(noise)
        noise = np.array(noise)[:n]
        return noise

    @staticmethod
    def make_kernel(kernel_window_s, kernel_height, fs_Hz, lambda_fast_Hz, lambda_slow_Hz):
        ts = np.arange(0, int(np.round(kernel_window_s * fs_Hz))) / fs_Hz
        epsp = np.exp(-ts * lambda_slow_Hz) - np.exp(-ts * lambda_fast_Hz)
        epsp = epsp / np.max(epsp) * kernel_height
        return ts, epsp

    def simulate_data(self):
        epsp_ts, epsp = self.make_kernel(self.kernel_window_s, self.kernel_height, self.fs_Hz,
                                         self.lambda_fast, self.lambda_slow)
        n = int(np.round(self.time_interval_s * self.fs_Hz))
        ts = np.arange(0, n * 3) / self.fs_Hz
        pink_noise_motor = self.make_noise(len(ts))
        pink_noise_da = self.make_noise(len(ts))
        pink_noise_ts = self.make_noise(len(ts), z_score=True)
        pink_noise_ts = np.exp(pink_noise_ts) + 20 / self.fs_Hz
        ts_motor = np.cumsum(pink_noise_ts)
        ts_motor = ts_motor - ts_motor[0]
        ts_motor = ts_motor / ts_motor[-1] * ts[-1]
        ts_motor = ts_motor + np.random.random() * 14234.4234123
        motor_signal = 2 * np.sin(ts_motor * 0.5 * np.pi * self.run_speed_Hz) + \
                       0.0773456 * np.sin(ts_motor * 0.05 * np.pi * self.run_speed_Hz)
        event = (np.diff(motor_signal > 1, prepend=0) > 0).astype(float)
        da = np.convolve(np.flip(event), np.flip(epsp), mode='full')
        da = np.flip(da[da.shape[0] - ts.shape[0]:]) + pink_noise_da * 0.1
        motor_signal = motor_signal + pink_noise_motor * 0.1
        ts = ts[n:2 * n]
        ts = ts - np.mean(ts)
        motor_signal = motor_signal[n:2 * n]
        da = da[n:2 * n]
        event = event[n:2 * n]
        return ts, motor_signal, da, event

    def simulate_data_batch(self, batch_size=128):
        motor, da, event = [], [], []
        for _ in range(batch_size):
            ts, motor_i, da_i, event_i = self.simulate_data()
            motor.append(motor_i)
            da.append(da_i)
            event.append(event_i)
        motor = np.array(motor)
        da = np.array(da)
        event = np.array(event)
        return ts, motor, da, event

    def make_continuous_batch(self, n=100):
        ts, _, _, _ = self.simulate_data()
        n = len(ts)
        self.time_interval_s = self.time_interval_s * 4.5
        ts_long, motor, da, event = self.simulate_data()
        motor_batch, da_batch, event_batch = [], [], []
        for i in range(n):
            motor_batch.append(motor[i + n:i + 2 * n])
            da_batch.append(da[i + n:i + 2 * n])
            event_batch.append(event[i + n:i + 2 * n])
        motor_batch = np.array(motor_batch)
        da_batch = np.array(da_batch)
        event_batch = np.array(event_batch)
        plt.show()
        return ts, motor_batch, da_batch, event_batch


if __name__ == '__main__':
    on_time = 4
    off_time = .5
    SigSim = SignalSimulator(16, 20, lambda_fast=on_time, lambda_slow=off_time)
    # ts, motor_numpy, da_numpy, event = SigSim.simulate_data_batch(128)
    # ts, motor_numpy, da_numpy, event = SigSim.simulate_data()
    ts, motor_numpy, da_numpy, event = SigSim.make_continuous_batch()

    plt.plot(ts, da_numpy[160, :])
    # plt.plot(ts, da_numpy[10])
    plt.show()
    print(ts.shape, motor_numpy.shape, da_numpy.shape, event.shape)