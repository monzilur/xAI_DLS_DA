import torch, sys


class LinearModel(torch.nn.Module):

    def __init__(self, window_width, number_of_features):
        super().__init__()
        self.window_width = window_width
        self.number_of_features = number_of_features

        self.K = torch.nn.Parameter(torch.zeros([window_width, number_of_features], dtype=torch.float32),
                                    requires_grad=True)
        self.b = torch.nn.Parameter(torch.zeros([1], dtype=torch.float32), requires_grad=True)

        self.linear_layer = torch.nn.Linear(window_width * number_of_features, 1, bias=True)

    def forward(self, x):
        return torch.reshape(torch.matmul(torch.flatten(x, 1), torch.flatten(self.K)[:, None]) + self.b[None, :], [-1])

    def auxiliary_loss(self):
        a = 10
        return a * torch.mean(torch.square(torch.diff(self.K, 0))) + a * torch.mean(
            torch.square(self.K[0, :]) + torch.square(self.K[-1, :]))

    def save_model(self, file_name, info=None):
        import pickle
        torch.save(self.state_dict(), file_name + '.pt')

        if info is None:
            info = {}
        info['number_of_features'] = self.number_of_features
        info['window_width'] = self.window_width
        # info['number_of_filters'] = self.n
        with open(file_name + '.pkl', 'wb') as f:
            pickle.dump(info, f)
        # return info

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.uniform_(m.weight, a=-1.0, b=1.0)  # Uniform initialization
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    @staticmethod
    def make_model_from_file(file_name):
        import pickle
        with open(file_name + '.pkl', 'rb') as f:
            info = pickle.load(f)
        model = LinearModel(info['window_width'], info['number_of_features'])
        model.load_state_dict(torch.load(file_name + '.pt'))
        return model, info


class OneHLFF(torch.nn.Module):
    def __init__(self,input_dim, output_dim, hidden_dim=40, window_width=320):
        super(OneHLFF,self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.window_width = window_width
        self.hidden_layer = torch.nn.Linear(input_dim,hidden_dim)
        self.output_layer = torch.nn.Linear(hidden_dim, output_dim)
        self.linear = torch.nn.Sequential(
            torch.nn.Flatten(),
            self.hidden_layer,
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(hidden_dim),
            self.output_layer,
        )

    def forward(self,x):
        #return torch.reshape(torch.sigmoid(self.linear(x)), [-1])
        return torch.reshape(self.linear(x), [-1])

    def l1_norm(self):
        return torch.mean(torch.abs(self.hidden_layer.weight.data))# + \
            # torch.mean(torch.abs(self.output_layer.weight.data))

    def l2_norm(self):
        return torch.mean(torch.square(self.hidden_layer.weight.data))# + \
            # torch.mean(torch.square(self.output_layer.weight.data))

    def save_model(self, file_name, info=None):
        import pickle
        torch.save(self.state_dict(), file_name + '.pt')

        if info is None:
            info = {}
        info['input_dim'] = self.input_dim
        info['output_dim'] = self.output_dim
        info['hidden_dim'] = self.hidden_dim
        info['window_width'] = self.window_width
        with open(file_name + '.pkl', 'wb') as f:
            pickle.dump(info, f)
        # return info

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.uniform_(m.weight, a=-1.0, b=1.0)  # Uniform initialization
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    @staticmethod
    def make_model_from_file(file_name):
        import pickle
        with open(file_name + '.pkl', 'rb') as f:
            info = pickle.load(f)
        model = OneHLFF(info["input_dim"], info["output_dim"], info["hidden_dim"], info['window_width'])
        model.load_state_dict(torch.load(file_name + '.pt'))
        return model, info


class WindowDimensionalReductionModel(torch.nn.Module):

    def __init__(self, window_width, number_of_features, dimensional_reduction=10):
        super().__init__()

        self.M = torch.nn.Parameter(torch.normal(0, 1, size=[window_width, dimensional_reduction], dtype=torch.float32),
                                    requires_grad=True)

        self.K = torch.nn.Parameter(torch.zeros([dimensional_reduction, number_of_features], dtype=torch.float32),
                                    requires_grad=True)
        self.b = torch.nn.Parameter(torch.zeros([1], dtype=torch.float32), requires_grad=True)

        self.linear_layer = torch.nn.Linear(dimensional_reduction * number_of_features, 50, bias=True)
        self.linear_layer_2 = torch.nn.Linear(50, 1, bias=True)

        self.batch_norm_1 = torch.nn.BatchNorm1d(dimensional_reduction * number_of_features)
        self.batch_norm_2 = torch.nn.BatchNorm1d(50)

        self.nonlinearity = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(p=0.5)
        self.dropout_2 = torch.nn.Dropout(p=0.5)

        self.flatten = torch.nn.Flatten()

    def forward(self, x):
        x = torch.matmul(torch.transpose(x, 1, 2), self.M)
        x = torch.transpose(x, 1, 2)
        x = self.flatten(x)
        x = self.batch_norm_1(x)
        x = self.dropout(x)
        x = self.nonlinearity(x)
        return torch.reshape(torch.matmul(torch.flatten(x, 1), torch.flatten(self.K)[:, None]) + self.b[None, :], [-1])

        # return self.linear_layer(torch.flatten(x, 1))

    def auxiliary_loss(self):
        return 10 * torch.mean(
            torch.square(torch.diff(self.M, 0)) + torch.square(self.M[0, :]) + torch.square(self.M[-1, :]))


class CNN(torch.nn.Module):

    def __init__(self, number_of_features, n=128, mult_factor=2048, window_width=160):
        super().__init__()

        self.conv1d = torch.nn.Conv1d(number_of_features, n, 7, padding='same')
        self.n = n
        self.mult_factor = mult_factor
        self.window_width = window_width
        self.number_of_features = number_of_features

        self.seq = torch.nn.Sequential(
            # torch.nn.Conv1d(number_of_features, n, 7, padding='same'),
            self.conv1d,
            torch.nn.BatchNorm1d(n),
            torch.nn.Dropout(p=0.5),
            torch.nn.ReLU(),

            torch.nn.Conv1d(n, n, 5, padding='same'),
            torch.nn.BatchNorm1d(n),
            torch.nn.MaxPool1d(7, stride=4),
            torch.nn.Dropout(p=0.5),

            torch.nn.Conv1d(n, n * 2, 5, padding='same'),
            torch.nn.BatchNorm1d(n * 2),
            torch.nn.ReLU(),

            torch.nn.Conv1d(n * 2, n * 2, 5, padding='same'),
            torch.nn.BatchNorm1d(n * 2),
            torch.nn.MaxPool1d(7, stride=4),
            torch.nn.Dropout(p=0.5),

            torch.nn.Conv1d(n * 2, n * 4, 5, padding='same'),
            torch.nn.BatchNorm1d(n * 4),
            torch.nn.MaxPool1d(3, stride=2),
        )

        self.linear = torch.nn.Sequential(
            torch.nn.Dropout(p=0.5),
            torch.nn.Flatten(),
            torch.nn.Linear(mult_factor, 1)
        )

    def forward(self, x):
        # return torch.reshape(self.seq(torch.permute(x, dims=[0, 2, 1])), [-1])
        return torch.reshape(self.linear(self.seq(x)), [-1])

    def auxiliary_loss(self):
        return 0

    def save_model(self, file_name, info=None):
        import pickle
        torch.save(self.state_dict(), file_name + '.pt')

        if info is None:
            info = {}
        info['number_of_features'] = self.number_of_features
        info['window_width'] = self.window_width
        info['number_of_filters'] = self.n
        info['mult_factor'] = self.mult_factor
        with open(file_name + '.pkl', 'wb') as f:
            pickle.dump(info, f)
        # return info

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.Linear):
                torch.nn.init.uniform_(m.weight, a=-1.0, b=1.0)  # Uniform initialization
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    @staticmethod
    def make_model_from_file(file_name):
        import pickle
        with open(file_name + '.pkl', 'rb') as f:
            info = pickle.load(f)
        model = CNN(info['number_of_features'], n=info['number_of_filters'],
                    mult_factor=info['mult_factor'], window_width=info['window_width'])
        model.load_state_dict(torch.load(file_name + '.pt'))
        return model, info

    @staticmethod
    def weights_init_uniform(m):
        if isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.Linear):
            m.weight.data.uniform_(-1.0, 1.0)
            # print(m, 'Weight normalized')
            if m.bias is not None:
                m.bias.data.fill_(0)


class CNNDeep(CNN):
    def __init__(self, number_of_features, n=128, mult_factor=2048, window_width=160):
        super().__init__(number_of_features, n=n, mult_factor=mult_factor, window_width=window_width)
        self.seq2 = torch.nn.Sequential(
            torch.nn.Conv1d(n * 4, n * 4, 5, padding='same'),
            torch.nn.BatchNorm1d(n * 4),
            torch.nn.MaxPool1d(3, stride=3)
        )

    def forward(self, x):
        # return torch.reshape(self.seq(torch.permute(x, dims=[0, 2, 1])), [-1])
        return torch.reshape(self.linear(self.seq2(self.seq(x))), [-1])

    @staticmethod
    def make_model_from_file(file_name):
        import pickle
        with open(file_name + '.pkl', 'rb') as f:
            info = pickle.load(f)
        model = CNNDeep(info['number_of_features'], n=info['number_of_filters'],
                    mult_factor=info['mult_factor'], window_width=info['window_width'])
        model.load_state_dict(torch.load(file_name + '.pt'))
        return model, info


class CNNMeanVar(CNNDeep):
    def __init__(self, number_of_features, n=128, mult_factor=2048, window_width=160):
        super().__init__(number_of_features, n=n, mult_factor=mult_factor,
                         window_width=window_width)
        self.linear = torch.nn.Sequential(
            torch.nn.Dropout(p=0.5),
            torch.nn.Flatten(),
            torch.nn.Linear(mult_factor, 2),
            # torch.nn.Sigmoid()
        )

    def forward(self, x):
        return torch.reshape(self.linear(self.seq2(self.seq(x))), [-1, 2])


class ResNet(torch.nn.Module):

    def __init__(self, window_width, number_of_features):
        super().__init__()

        self.conv1 = torch.nn.Conv2d(number_of_features, 32, 5)

        n = 128

        def block(n):
            return torch.nn.Sequential(
                torch.nn.Conv1d(n, n, 5, padding='same'),
                torch.nn.BatchNorm1d(n),
                torch.nn.Dropout(p=0.5),
                torch.nn.ReLU(),
                torch.nn.Conv1d(n, n, 5, padding='same')
            )

        self.conv_1 = torch.nn.Conv1d(number_of_features, n, 7, padding='same')
        self.conv_2 = torch.nn.Conv1d(n, 2 * n, 7, padding='same')
        self.conv_3 = torch.nn.Conv1d(2 * n, 4 * n, 7, padding='same')

        self.block_1 = [block(n) for i in range(2)]
        self.block_2 = [block(2 * n) for i in range(2)]
        self.block_3 = [block(4 * n) for i in range(2)]

        self.module_list_1 = torch.nn.ModuleList(self.block_1)
        self.module_list_2 = torch.nn.ModuleList(self.block_2)
        self.module_list_3 = torch.nn.ModuleList(self.block_3)

        self.max_pool_1 = torch.nn.MaxPool1d(5, 4)
        self.max_pool_2 = torch.nn.MaxPool1d(5, 4)
        self.max_pool_3 = torch.nn.MaxPool1d(3, 2)

        self.dropout_1 = torch.nn.Dropout(p=0.5)
        self.dropout_2 = torch.nn.Dropout(p=0.5)
        self.dropout_3 = torch.nn.Dropout(p=0.5)

        self.final_linear_layer = torch.nn.Linear(n * 4, 1)

    def forward(self, x):
        x = torch.permute(x, dims=[0, 2, 1])

        x = self.conv_1(x)
        x = self.dropout_1(x)
        for b in self.block_1:
            y = x
            x = b(x)
            x = x + y
        x = self.max_pool_1(x)

        x = self.conv_2(x)
        x = self.dropout_2(x)
        for b in self.block_2:
            y = x
            x = b(x)
            x = x + y
        x = self.max_pool_2(x)

        x = self.conv_3(x)
        x = self.dropout_3(x)
        for b in self.block_3:
            y = x
            x = b(x)
            x = x + y

        x = self.max_pool_3(x)

        x = torch.flatten(x, 1)
        x = self.final_linear_layer(x)

        return torch.reshape(x, [-1])

    def auxiliary_loss(self):
        return 0


class ExplainedVarianceLoss(torch.nn.Module):
    def __init__(self):
        super(ExplainedVarianceLoss, self).__init__()

    def forward(self, output, target):
        # Calculate total variance
        total_variance = torch.sum((target - torch.mean(target)) ** 2)
        # Calculate explained variance
        # unexplained_variance = torch.sum((target - output) ** 2)
        explained_variance = 1 - (torch.sum((target - output) ** 2) / total_variance)
        # Return explained variance
        return explained_variance


class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 5
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                           Default: 0
        """
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.pre_loss = 0

    def __call__(self, val_loss):
        # val_loss = val_loss * 0.1 + 0.9 * self.pre_loss
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        # self.pre_loss = val_loss


class NLLoss(torch.nn.Module):
    def __init__(self):
        super(NLLoss, self).__init__()

    def forward(self, prediction, target):
        mu, sigma_squared = prediction[:, 0], torch.exp(prediction[:, 1])
        # print(mu, sigma_squared)
        # Calculate the negative log likelihood loss
        loss = 0.5 * torch.log(2 * torch.pi * sigma_squared + 1e-10) + \
               (torch.square(target - mu)) * 0.5 / (sigma_squared + 1e-10)
        # if torch.isnan(loss).sum() > 0:
        #     print(sigma_squared)
        #     print(target)
        #     print(mu)
        #     sys.exit()
        # Return mean loss over the batch
        return torch.mean(loss)
        # likelihood = -0.5 * torch.log(2 * torch.pi * sigma_squared + 1e-10) - 0.5 / (
        #             sigma_squared + 1e-10) * (torch.square(target - mu) + 1e-10)
        # likelihood = torch.mean(likelihood)
        # return -likelihood


if __name__ == '__main__':
    import numpy as np
    import matplotlib.pyplot as plt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    CNN_model = CNN(number_of_features=10, n=128).to(device)
    CNN_model.apply(CNN.weights_init_uniform)


