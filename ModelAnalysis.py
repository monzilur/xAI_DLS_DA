import time, glob
import numpy as np
from sklearn.metrics import mean_squared_error
from scipy.signal import butter, sosfiltfilt, find_peaks
import matplotlib.pyplot as plt


class LoadPredictionData:
    def __init__(self, exp_datatype='single_mouse', filename='cnn_model',
                 data_folder='Data', suffix = '_predicted_outputs.npz'):
        self.exp_datatype = exp_datatype
        if self.exp_datatype == 'all':
            self.storage_folder = data_folder + '/ex_data_DLS/driven/'
        else:
            self.storage_folder = data_folder + '/ex_data_DLS_' + self.exp_datatype + '/'
        self.filename = self.storage_folder + filename
        self.suffix = suffix
        self.filelist = sorted(glob.glob(self.filename + '*' + self.suffix))
        self.filelist_iterator = iter(self.filelist)
        self.number_of_files = len(self.filelist)
        self.current_file = None
        self.prediction_data = None
        self.pre_processed_data = {}
        self.processed_data = {}
        self.filtered_data = {}
        self.remove_duration = 2
        self.fs = 80
        self.Wn = 10
        self.sos_low = self.make_filter(order=5)

    def make_filter(self, order=5, cutoff=None, fs=None, type='low'):
        if cutoff is None or fs is None:
            cutoff = self.Wn
            fs = self.fs
        return butter(order, Wn=cutoff, fs=fs, btype=type, analog=False, output='sos')

    def load(self, mouse=None):
        try:
            if mouse is None:
                self.current_file = next(self.filelist_iterator)
            else:
                self.current_file = self.filelist[mouse]
            self.prediction_data = np.load(self.current_file, allow_pickle=True)
            self.preprocess_prediction_data()
            self.organize_into_trials()
            return True, self.prediction_data, self.pre_processed_data, self.processed_data
        except StopIteration:
            print("No more files to load.")
            return False
        except FileNotFoundError:
            print(f"File not found: {self.current_file}")
            return False

    def filter(self, signal):
        # return sosfiltfilt(self.sos_low, signal)
        return np.apply_along_axis(lambda x: sosfiltfilt(self.sos_low, x), axis=1, arr=signal)

    def preprocess_prediction_data(self):
        true_outputs = sosfiltfilt(self.sos_low, self.prediction_data['true_outputs'])[::4]
        if len(self.prediction_data['outputs'].shape) > 1:
            outputs = self.prediction_data['outputs'][:,0]
        else:
            outputs = self.prediction_data['outputs']
        outputs = sosfiltfilt(self.sos_low, outputs)[::4]
        tt = self.prediction_data['tt'][::4][:len(outputs)]
        self.pre_processed_data = {
            "true_outputs": true_outputs,
            "outputs": outputs,
            "tt": tt
        }
        return self.pre_processed_data

    def lowpass(self, cutoff=2):
        fs = 1/np.diff(self.prediction_data['tt']).mean()
        sos_low = self.make_filter(cutoff=cutoff, fs=fs, type='low')
        true_outputs = sosfiltfilt(sos_low, self.prediction_data['true_outputs'])
        outputs = sosfiltfilt(sos_low, self.prediction_data['outputs'])
        tt = self.prediction_data['tt'][:len(outputs)]
        self.filtered_data = {
            "true_outputs": true_outputs,
            "outputs": outputs,
            "tt": tt
        }
        return self.filtered_data

    def highpass(self, cutoff=2):
        fs = 1/np.diff(self.prediction_data['tt']).mean()
        sos_high = self.make_filter(cutoff=cutoff, fs=fs, type='high')
        true_outputs = sosfiltfilt(sos_high, self.prediction_data['true_outputs'])
        outputs = sosfiltfilt(sos_high, self.prediction_data['outputs'])
        tt = self.prediction_data['tt'][:len(outputs)]
        self.filtered_data = {
            "true_outputs": true_outputs,
            "outputs": outputs,
            "tt": tt
        }
        return self.filtered_data

    def organize_into_trials(self):
        true_outputs, outputs, tt = (self.pre_processed_data['true_outputs'],
                                     self.pre_processed_data['outputs'], self.pre_processed_data['tt'])

        # def chunk_data_into_trials(tt_array=(), true_outputs_array=(), outputs_array=()):
        #     tt_ind = np.arange(1, len(tt_array))
        #     startPoints_ind = tt_ind[np.diff(tt_array) < -10]
        #
        #     trial_init = int(tt_array[startPoints_ind].mean())
        #     trial_end = round(tt_array[startPoints_ind[1:] - 1].mean())
        #     nice_tt = np.linspace(trial_init, trial_end, 20 * (trial_end - trial_init) + 1)
        #     num_trials = len(startPoints_ind) - 1
        #     nice_outputs = np.zeros((num_trials, len(nice_tt)))
        #     nice_true_outputs = np.zeros((num_trials, len(nice_tt)))
        #
        #     for ss in range(num_trials):
        #         ind = np.arange(startPoints_ind[ss], startPoints_ind[ss + 1])
        #         trial_tt = tt_array[ind]
        #         trial_true_outputs = true_outputs_array[ind]
        #         trial_outputs = outputs_array[ind]
        #         nice_outputs[ss] = np.interp(nice_tt, trial_tt, trial_outputs)
        #         nice_true_outputs[ss] = np.interp(nice_tt, trial_tt, trial_true_outputs)
        #     return nice_tt, nice_true_outputs, nice_outputs

        # def remove_datapoints_from_beginning_and_end(remove_duration=self.remove_duration,
        #                                              tt_array=(), outputs_array=()):
        #     ind = (tt_array >= tt_array[0] + remove_duration) & (tt_array <= tt_array[-1] - remove_duration)
        #     return tt_array[ind], outputs_array[:, ind]

        nice_tt, nice_outputs = self.chunk_data_into_trials(tt_array=tt, outputs_array=outputs)
        nice_tt, nice_true_outputs = self.chunk_data_into_trials(tt_array=tt,
            outputs_array=true_outputs)
        _, nice_outputs = self.remove_datapoints_from_beginning_and_end(2, nice_tt, nice_outputs)
        nice_tt, nice_true_outputs = self.remove_datapoints_from_beginning_and_end(
            2, nice_tt, nice_true_outputs)
        mse = mean_squared_error(nice_true_outputs.flatten(), nice_outputs.flatten())
        rr = np.corrcoef(nice_true_outputs.flatten(), nice_outputs.flatten())[0, 1]

        self.processed_data = {
            "nice_tt": nice_tt,
            "nice_true_outputs": nice_true_outputs,
            "nice_outputs": nice_outputs,
            "mse": mse,
            "rr": rr
        }

        return self.processed_data

    def plot(self, ax=None):
        if self.processed_data is None:
            raise ValueError("No data available in 'processed_data'.")
        rr = self.processed_data['rr']
        if ax is not None:
            plt.sca(ax)
        for trial in range(self.processed_data['nice_outputs'].shape[0]):
            plt.plot(self.processed_data['nice_tt'],
                     self.processed_data['nice_true_outputs'][trial] + trial * 8, 'gray')
            plt.plot(self.processed_data['nice_tt'],
                     self.processed_data['nice_outputs'][trial] + trial * 8, 'k')
            if trial > 9:
                break
        plt.title(f'{rr:.3f} {rr ** 2:.3f}')

    @staticmethod
    def chunk_data_into_trials(tt_array=(), outputs_array=()):
        tt_ind = np.arange(1, len(tt_array))
        startPoints_ind = tt_ind[np.diff(tt_array) < -10]

        trial_init = int(tt_array[startPoints_ind].mean())
        trial_end = round(tt_array[startPoints_ind[1:] - 1].mean())
        nice_tt = np.linspace(trial_init, trial_end, 20 * (trial_end - trial_init) + 1)
        num_trials = len(startPoints_ind) - 1

        nice_outputs = []
        for ss in range(num_trials):
            ind = np.arange(startPoints_ind[ss], startPoints_ind[ss + 1])
            trial_tt = tt_array[ind]
            trial_outputs = outputs_array[ind]
            nice_outputs.append(np.interp(nice_tt, trial_tt, trial_outputs))
        nice_outputs = np.asarray(nice_outputs)
        return nice_tt, nice_outputs

    @staticmethod
    def remove_datapoints_from_beginning_and_end(remove_duration=0,
                                                 tt_array=(), outputs_array=()):
        ind = (tt_array >= tt_array[0] + remove_duration) & (tt_array <= tt_array[-1] - remove_duration)
        return tt_array[ind], outputs_array[:, ind]


class BasicPlots:
    def __init__(self, plotoff=False, filename='cnn_model', exp_datatype='all',
                 data_folder='Data', suffix='_predicted_outputs.npz'):
        self.plotoff = plotoff
        self.exp_datatype = exp_datatype
        self.filename = filename
        self.data_folder = data_folder
        self.suffix = suffix

    def plot(self):
        if self.exp_datatype == 'all':
            return self.plot_all_mouse_model()
        elif self.exp_datatype == 'across_mouse':
            return self.plot_across_mouse_model()
        elif self.exp_datatype in ['single_mouse', 'twofeat', 'predict_limb']:
            return self.plot_across_mouse_model()
        else:
            print('Wrong model!')

    def plot_all_mouse_model(self):
        data = LoadPredictionData(self.exp_datatype, filename=self.filename)
        data.load()
        rr = data.processed_data['rr']
        if not self.plotoff:
            data.plot()
            plt.show()
        return rr

    def plot_single_mouse_model(self):
        data = LoadPredictionData(self.exp_datatype, filename=self.filename,
                                  data_folder=self.data_folder, suffix=self.suffix)
        rr, true_outputs, outputs, tt, all_grads = [], [], [], [], []
        for mm in range(data.number_of_files):
            data.load()
            rr.append(data.processed_data['rr'])
            true_outputs.append(data.processed_data['nice_true_outputs'])
            outputs.append(data.processed_data['nice_outputs'])
            tt.append(data.processed_data['nice_tt'])
            if 'grads' in data.prediction_data:
                all_grads.append(data.prediction_data['grads'])
            if not self.plotoff:
                ax = plt.subplot(3, 4, mm+1)
                data.plot(ax=ax)
        if not self.plotoff:
            plt.show()
        rr = np.asarray(rr)
        return rr, true_outputs, outputs, tt, all_grads

    def plot_across_mouse_model(self):
        rr, true_outputs, outputs, tt, all_grads = self.plot_single_mouse_model()
        return rr, true_outputs, outputs, tt, all_grads


class GradAnalysis(LoadPredictionData):
    def __init__(self, exp_datatype, mouse=0, mode='all', grad_ind=(0, 5000), filename='cnn_model',
                 data_folder='Data', suffix='_predicted_outputs.npz'):
        super().__init__(exp_datatype, filename=filename, data_folder=data_folder,
                         suffix=suffix)
        self.load(mouse)
        if mode == 'contra':
            self.left_right_gradients(mouse=mouse, grad_ind=grad_ind, limb_ind=np.arange(0, 3))
        elif mode == 'ipsi':
            self.left_right_gradients(mouse=mouse, grad_ind=grad_ind, limb_ind=np.arange(2, 6))
        else:
            self.grads = self.prediction_data['grads'][grad_ind[0]:grad_ind[1]]
        t_steps = self.grads.shape[-1]
        self.tt = np.linspace(-(t_steps / 160), (t_steps / 160), t_steps)
        self.extent = [self.tt[0], self.tt[-1], 1, self.grads.shape[0]]
        self.umap_filename = 'Data/umamp_result.npz'
        self.sos_low = self.make_filter(cutoff=10, fs=1 / np.diff(self.tt).mean())
        self.grad_band = None
        # self.load_umap_results()

    def plot_random_traces(self, rand_grads, rand_ind, ax=None):
        if ax is not None:
            plt.sca(ax)
        for ii in range(len(rand_ind)):
            plt.plot(self.tt, rand_grads[ii] / rand_grads[ii].max() + ii, '-k')
        tt = np.linspace(0, len(rand_ind), len(rand_ind))
        plt.plot(self.prediction_data['true_outputs'][rand_ind],
                 tt, '-k')
        plt.axvline(x=0, color='gray')

    def plot_random_traces_xy(self, rand_grads, rand_ind, ax=None):
        if ax is not None:
            plt.sca(ax)
        for ii in range(len(rand_ind)):
            plt.plot(rand_grads[ii] / rand_grads[ii].max() + ii, self.tt, '-k')
        tt = np.linspace(0, len(rand_ind), len(rand_ind))
        plt.plot(tt, self.prediction_data['true_outputs'][rand_ind], '-k')
        plt.axhline(y=0, color='gray')

    def plot_gradients(self, grad_to_plot=20):
        plt.subplot(1,3,1)
        plt.imshow(np.log10(self.grads), extent=self.extent, aspect="auto", origin='lower')
        plt.xlim([-1, 1])
        plt.axvline(x=0, color='gray')

        rand_ind = np.random.permutation(self.grads.shape[0])[:grad_to_plot]
        rand_grads = self.grads[rand_ind]
        plt.subplot(1, 3, 2)
        self.plot_random_traces(rand_grads, rand_ind)
        self.calculate_skewness()
        plt.yticks(np.arange(len(rand_ind)), labels=np.round(self.skewness[rand_ind, 0] * 100) / 100)

        rand_ind = np.arange(0, grad_to_plot*3, 3) + int(rand_ind.mean())
        rand_grads = self.grads[rand_ind]
        plt.subplot(1, 3, 3)
        self.plot_random_traces(rand_grads, rand_ind)

    def run_umap(self, n_components=3):
        from sklearn.decomposition import PCA
        import umap
        self.grads = self.filter(self.grads)#[:, ::4]
        self.tt = self.tt#[::4]
        pca = PCA(n_components=6)
        self.pca_result = pca.fit_transform(self.grads)
        self.pca_components = pca.components_

        umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=n_components, random_state=42)
        self.umap_result = umap_model.fit_transform(self.pca_result)

        np.savez(self.umap_filename, umap_result=self.umap_result, pca_result=self.pca_result,
                 pca_components=self.pca_components)

    def run_clustering(self):
        data = np.load(self.umap_filename)
        umap_data = {key: data[key] for key in data}
        from sklearn.cluster import KMeans
        # Cluster based on skewness
        n_clusters = 6  # Choose the desired number of clusters
        kmeans = KMeans(n_clusters=n_clusters)
        self.clusters = kmeans.fit_predict(self.grads)
        umap_data['clusters'] = self.clusters
        np.savez(self.umap_filename, **umap_data)
        return self.clusters

    def fit_gmm_to_time_courses(self, max_components=5):
        from sklearn.mixture import GaussianMixture
        n_samples, t_time_course = self.grads.shape

        def determine_number_of_components(data):
            # Determine the optimal number of components using BIC
            n_components_range = range(1, max_components)
            bics = []
            aics = []
            for n_components in n_components_range:
                gmm = GaussianMixture(n_components=n_components, random_state=0)
                gmm.fit(data.reshape(-1, 1))
                bics.append(gmm.bic(data.reshape(-1, 1)))
                aics.append(gmm.aic(data.reshape(-1, 1)))
            optimal_n_components = n_components_range[np.argmin(bics)]
            gmm = GaussianMixture(n_components=optimal_n_components, random_state=0)
            return gmm

        gmms = []
        # Fit a GMM to each time course signal
        for i in range(t_time_course):
            time_course_data = self.grads[i, :].reshape(-1, 1)
            gmm = determine_number_of_components(time_course_data)
            gmm.fit(time_course_data)
            gmms.append(gmm)
        return gmms

    def plot_gmm(self, gmm, ind=0):
        gmm = gmm[ind]
        time_course_data = self.grads[ind, :].reshape(-1, 1)
        x = np.linspace(time_course_data.min(), time_course_data.max(), 1000).reshape(-1, 1)
        logprob = gmm.score_samples(x)
        responsibilities = gmm.predict_proba(x)
        pdf = np.exp(logprob)
        pdf_individual = responsibilities * pdf[:, np.newaxis]

        # plt.hist(time_course_data, bins=30, density=True, alpha=0.5)
        plt.plot(x, pdf, '-k')
        plt.plot(x, pdf_individual, '--k')
        plt.title(f"GMM fit for time course data (n_components={gmm.n_components})")
        plt.xlabel("Data Values")
        plt.ylabel("Density")
        plt.show()

    def load_umap_results(self):
        umap_data = np.load(self.umap_filename)
        self.umap_result = umap_data['umap_result']
        self.clusters = umap_data['clusters']

    def calculate_skewness(self):
        from m1dls import general_analysis as ga
        self.skewness = np.zeros((self.grads.shape[0], 3))
        for ii in range(self.grads.shape[0]):
            A_L, A_R = ga.cal_area_under_curve(self.tt, self.grads[ii])
            self.skewness[ii] = [(A_L - A_R) / (A_L + A_R), A_L, A_R]
        np.save('Data/skewness.npy', self.skewness)
        return self.skewness

    def plot(self, ax=None):
        if ax is not None:
            plt.sca(ax)
        self.calculate_skewness()
        skewness_values = self.skewness[:, 0]
        norm_skewness = skewness_values - np.min(skewness_values)
        norm_skewness = norm_skewness / np.max(norm_skewness)
        # Create a colormap (e.g., 'viridis', 'plasma', 'inferno', 'magma', 'cividis')
        cmap = plt.get_cmap('inferno')
        colors = cmap(norm_skewness)
        # Plot the UMAP result
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(self.umap_result[:, 0], self.umap_result[:, 1], self.umap_result[:, 2],
                        c=colors, s=0.5)
        plt.figure()
        plt.scatter(self.umap_result[:, 0], self.umap_result[:, 2], c=colors, s=0.5)
        plt.title('UMAP projection of PCA-reduced data')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')

    def plot_clusters(self):
        unique_clusters = np.unique(self.clusters)
        cluster_indices = {cluster: np.where(self.clusters == cluster)[0] for cluster in unique_clusters}
        for cc, cluster_id in enumerate(list(cluster_indices.values())):
            print(self.grads[cluster_id, :].shape)
            plt.subplot(1, 6, cc + 1)
            plt.imshow(self.grads[cluster_id, :], extent=self.extent, aspect="auto", origin='lower')
            plt.axvline(x=0, color='gray')

    def normalize(self):
        self.grads = self.grads / self.grads.max(axis=1, keepdims=True)

    def transform_axis(self):
        im = np.zeros(self.grads.shape)
        width = int(self.grads.shape[-1]/2)
        for ii in range(im.shape[0]):
            for jj in range(im.shape[1]):
                try:
                    im[ii, jj] = self.grads[ii + (width - jj), jj]
                except:
                    im[ii, jj] = 0
        return im

    def transform_axis_fast(self):
        rows, cols = self.grads.shape  # Get the shape of the grads
        im = np.zeros_like(self.grads)  # Initialize the output array
        width = cols // 2  # Calculate the width
        # Create 2D meshgrid for indices
        ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
        # Calculate the new indices with clipping to avoid out-of-bound errors
        new_ii = np.clip(ii + (width - jj), 0, rows - 1)
        # Perform the transformation vectorized
        im = self.grads[new_ii, jj]
        return im

    def gradient_bands(self):
        grads_transformed = self.transform_axis().transpose()
        thickness = grads_transformed * 0
        # thickness[grads_transformed > 0.8] = 1
        thresh = grads_transformed.mean(keepdims=True) + 2*grads_transformed.std(keepdims=True)
        ind = (grads_transformed - thresh) > 1e-6
        thickness[ind] = grads_transformed[ind]
        self.grad_band = thickness.sum(0)
        self.grad_band[self.grad_band < (self.grad_band.mean())] = 0
        return self.grad_band

    def gradient_peaks(self, peak_distance=1):
        peaks, _ = find_peaks(self.grad_band, distance=peak_distance)
        return peaks

    def left_right_gradients(self, mouse=0, grad_ind=(0, 10000), limb_ind=np.arange(0, 3)):
        grad_files = sorted(glob.glob(self.filename + '*_summed_grads.npy'))
        if len(grad_files) == 1:
            mouse = 0
        self.grads = np.load(grad_files[mouse])[grad_ind[0]:grad_ind[1], limb_ind, :].mean(1)


if __name__ == '__main__':
    umap_analysis = GradAnalysis(exp_datatype='single_mouse', filename='cnn_deep_model')
    # umap_analysis.run_umap()
    # umap_analysis.run_clustering()
    umap_analysis.plot_gradients()
    # umap_analysis.plot_clusters()
    # umap_analysis.plot()
    plt.show()

    # rr, *_ = BasicPlots(filename='cnn_deep_model', exp_datatype='single_mouse').plot()
    # print(np.mean(rr)**2)
    # rr, *_ = BasicPlots(filename='transformer_nodropout', exp_datatype='single_mouse').plot()
    # print(np.mean(rr)**2)

    # BP = BasicPlots(filename='cnn_deep_model')
    # BP.plot(exp_datatype='all')
    # plt.show()



