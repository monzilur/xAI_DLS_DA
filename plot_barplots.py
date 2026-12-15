import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import prettyplot as prplt
import numpy as np

from prettyplot import line_width

full_width = 7.04
# Create a figure
fig = plt.figure(figsize=(full_width, 5))

# Create a GridSpec with 2 rows and 2 columns
gs = GridSpec(2, 3, figure=fig, width_ratios=[0.2, 0.5, 0.3])  # 2 rows, 3 columns for
# flexibility with spanning
# Create the subplot for the first row spanning all columns
ax4 = fig.add_subplot(gs[0, 0])  # Span the entire first row
barplot_data = np.load('Barplot_data/barplot_data_data_split.npy',
                       allow_pickle=True).item()
data_split_list = list(barplot_data.keys())
data = np.array(list(barplot_data.values()))
for ii in range(data.shape[1]):
    plt.plot(data[:, ii], '.k')
ax4.bar(np.arange(len(data_split_list)), data.mean(1), width=0.4,
        edgecolor='green', fill=False, linewidth=2)
ax4.set_xticks(np.arange(len(data_split_list)))
ax4.set_xticklabels([data_split + '\nanimal' for data_split in data_split_list])
prplt.xlabel('cnn_4s')
prplt.ylabel(f'r\N{SUPERSCRIPT TWO}')
plt.axis([-0.5, 1.5, 0, 0.62])
prplt.title('Test data')
prplt.no_box()

ax1 = fig.add_subplot(gs[0, 1:])  # Span the entire first row
barplot_data = np.load('Barplot_data/barplot_data_different_models.npy',
                       allow_pickle=True).item()
model_list = list(barplot_data.keys())
data = np.array(list(barplot_data.values()))
for ii in range(data.shape[1]):
    plt.plot(data[:, ii], '.k')
ax1.bar(np.arange(len(model_list)), data.mean(1), width=0.4,
        edgecolor='blue', fill=False, linewidth=2)
ax1.set_xticks(np.arange(len(model_list)))
ax1.set_xticklabels(model_list, rotation=30)
prplt.ylabel(f'r\N{SUPERSCRIPT TWO}')
plt.axis((-0.5, 6.5, 0, 0.62))
prplt.title('Model architectures')
prplt.no_box()

ax2 = fig.add_subplot(gs[1, :2])  # Occupy the first column of the second row
barplot_data = np.load('Barplot_data/barplot_data_input_features.npy',
                       allow_pickle=True).item()

feature_list = ['X_contra', 'X_contra_ipsi', 'X_Y_contra_ipsi']
color_list = ['red', 'green', 'blue']
model_list = ['cnn', 'cnn_deep', 'transformer', 'transformer2']

bar_width = 0.2
ind = np.arange(len(model_list))
n_groups = len(ind)
handles = []
for mm, model in enumerate(model_list):
    for ff, feature in enumerate(feature_list):
        data = barplot_data[feature, model]
        x_point = mm + ff * bar_width
        plt.plot(x_point * np.ones(data.shape), data, '.k', label=None)
        hh, = ax2.bar(x_point, data.mean(), bar_width, label=feature,
                fill=False, edgecolor=color_list[ff], linewidth=2)
        if mm == 0:
            handles.append(hh)

# Add labels and title
prplt.xlabel('Models')
prplt.ylabel(f'r\N{SUPERSCRIPT TWO}')
prplt.title('Effect of input features on model performance')
ax2.set_xticks(ind + bar_width / 2 * (len(feature_list) - 1))
ax2.set_xticklabels([model_list[i] for i in range(n_groups)])
plt.ylim([0, 0.62])
prplt.no_box()
plt.legend(handles, feature_list, ncols=3)
prplt.title('Input features')
prplt.no_box()

ax3 = fig.add_subplot(gs[1, 2])  # Occupy the second and third columns of the second row
barplot_data = np.load('Barplot_data/barplot_data_window_length.npy',
                       allow_pickle=True).item()
window_lengths = list(barplot_data.keys())
data = np.array(list(barplot_data.values()))
for ii in range(data.shape[1]):
    plt.plot(data[:, ii], '.k')
ax3.bar(np.arange(len(window_lengths)), data.mean(1), width=0.4,
        edgecolor='blue', fill=False, linewidth=2)
ax3.set_xticks(np.arange(len(window_lengths)))
ax3.set_xticklabels(window_lengths)
prplt.xlabel('transformer2')
prplt.ylabel(f'r\N{SUPERSCRIPT TWO}')
plt.axis((-0.5, len(window_lengths) - 0.5, 0, 0.62))
prplt.title('Window lengths')
prplt.no_box()

# Display the plot
plt.tight_layout()

fig.savefig('model_barplots.svg', format='svg', dpi=600)
plt.show()