import matplotlib.pyplot as plt
from ModelTrainingTesting import Datasets
import seaborn as sns
sns.set(style="white", context="talk")
plt.rcParams['font.size'] = 10
from m1dls import event_aligned_plot_functions as pf
import matplotlib.gridspec as gridspec

data = Datasets()
data.load_single(mouse=2, dataset='validation')

# Create a figure
fig = plt.figure(figsize=(7.04, 4))

# Create a GridSpec with 2 rows and 1 column, with specific height ratios
gs = gridspec.GridSpec(2, 1, height_ratios=[7, 3])

# First subplot - occupies 70% of the height
ax1 = fig.add_subplot(gs[0])
plt.imshow(data.XX[300:5000,:].transpose(), extent=(data.tt[300], data.tt[5000], 1, 12), origin='lower',
           aspect='auto', interpolation='none')
ax1.set_title('Tracking features')
ax1.set_ylabel('Features')

# Second subplot - occupies 30% of the height
ax2 = fig.add_subplot(gs[1])
ax2.plot(data.tt[300:5000], data.yy[300:5000])  # Example plot
ax2.set_title('DA activity')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('ΔF/F')
ax2.set_xlim([data.tt[300], data.tt[5000]])

# Adjust the space between the subplots
plt.tight_layout()
pf.save_figure(fig, 'Barplot_data/schematics_mapping_tracking_to_DA')
# Show the plot
plt.show()
