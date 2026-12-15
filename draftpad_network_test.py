from scipy.signal import butter, sosfiltfilt
from MakeSimulatedData import SignalSimulator
import matplotlib.pyplot as plt
import numpy as np
import torch
from ModelArchitectures import CNN, NLLoss, CNNMeanVar, CNNDeep, WindowDimensionalReductionModel, NLLoss
from ModelTrainingTesting import GetBatch
from Transformer import Transformer

training_data = np.load('MiniProject/SPO_01/training_data.npz')
validation_data = np.load('MiniProject/SPO_03/validation_data.npz')
real_data = {'x': np.concatenate([training_data['x'], validation_data['x']]),
             'y': np.concatenate([training_data['y'], validation_data['y']])}
real_data = {'x': training_data['x'], 'y': training_data['y']}
X_tensor = GetBatch.tensorize(real_data['x'], 320)
data_iterator = GetBatch(X_tensor, real_data['y'], 128, test=False)
number_of_features = 12

def get_data_and_predict():
  motor_numpy, da_numpy = data_iterator.iterate()
  Y_hat = myModel(motor_numpy.to(device))
  return motor_numpy, da_numpy, Y_hat

# def get_data_and_predict():
#   ts, motor_numpy, da_numpy, event = SigSim.simulate_data_batch(128)
#   X, Y = (torch.tensor(motor_numpy, dtype=torch.float32),
#          torch.tensor(da_numpy, dtype=torch.float32))
#   X = X.reshape(X.shape[0], 1, X.shape[1]) # make 3d
#   Y = Y[:, int(Y.shape[1]/2)] # take middle val
#   Y_hat = myModel(X.to(device))
#   return X, Y, Y_hat

on_time = 4
off_time = .5
SigSim = SignalSimulator(16, 20, lambda_fast=on_time, lambda_slow=off_time)
ts, motor_numpy, da_numpy, event = SigSim.simulate_data_batch(128)
# ts, motor_numpy, da_numpy, event = SigSim.simulate_data()
# ts, motor_numpy, da_numpy, event = SigSim.make_continuous_batch()
plt.subplot(4,1,1)
plt.plot(np.concatenate(motor_numpy[:10], axis=0))
plt.title('Synthetic Motor Data')
plt.subplot(4,1,2)
plt.plot(np.concatenate(da_numpy[:10], axis=0))
plt.title('Synthetic DA Data')

# if gpu is to be used
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

myModel = CNNDeep(number_of_features=number_of_features, n=128, mult_factor=3072).to(device)
#myModel._initialize_weights()
#myModel.apply(CNNDeep.weights_init_uniform)
pretrained_model_path = '/home/monzy/tmp/pretrained_network_cnn_deep'
myModel, _ = myModel.make_model_from_file(pretrained_model_path)
myModel = myModel.to(device)
# myModel = CNNMeanVar(number_of_features, n=128, mult_factor=3072, window_width=640).to(device)
model_dim = 64
output_dim = 1
num_heads = 2
num_layers = 1
ff_dim = 128
dropout = 0.1
window_width = 320

# Create a transformer model
# myModel = Transformer(number_of_features, model_dim, output_dim, num_heads,
#                     num_layers, window_width, ff_dim, dropout).to(device)

number_of_batches = 5*len(data_iterator.dataloader)
patience = 100
optimizer = torch.optim.Adam(myModel.parameters(), lr=0.001) #0.0001 for MeanVar
myModel.train()
loss_list = []
loss_list_val = []
best_val_loss = float('inf')
epochs_no_improve = 0
print('Model training: ...')

criterion = torch.nn.functional.mse_loss
# criterion = NLLoss()

for ii in range(number_of_batches):
  _, Y, Y_hat = get_data_and_predict()
  # Loss
  loss = criterion(Y_hat, Y.to(device))
  loss_list.append(loss.item())

  # Backward and optimize
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

  # Validation loss
  _, Y, Y_hat = get_data_and_predict()

  # Loss
  loss = criterion(Y_hat, Y.to(device))

  # Loss Print
  if ii % 10 == 0:
    print('Step: ', ii+1,' Loss: ', loss_list[-1],)

plt.subplot(4,1,3)
plt.plot(loss_list)
plt.title('Loss')

# prediction
y_real = []
y_pred = []

real_data = np.load('MiniProject/SPO_01/test_data.npz')
X_tensor = GetBatch.tensorize(real_data['x'], 320)
data_iterator = GetBatch(X_tensor, real_data['y'], 128, test=False)

myModel.eval()
for ii in range(len(data_iterator.dataloader)):
  with torch.no_grad():
    _, Y, Y_hat = get_data_and_predict()

    y_real.append(Y.numpy())
    y_pred.append(Y_hat.cpu().numpy())
y_real = np.concatenate(y_real, axis=0)
y_pred = np.concatenate(y_pred, axis=0)
print('r squared: ', np.corrcoef(y_real, y_pred)[0,1]**2)
sos_20Hz_lowpass = butter(5, Wn=10, fs=80, btype='low', analog=False, output='sos')
y_real = sosfiltfilt(sos_20Hz_lowpass, y_real)[::4]
y_pred = sosfiltfilt(sos_20Hz_lowpass, y_pred)[::4]
print('r squared filtered: ', np.corrcoef(y_real, y_pred)[0,1]**2)
plt.subplot(4,1,4)
plt.plot(y_real)
plt.plot(y_pred)
plt.tight_layout()
plt.show()
