import torch
import torch.nn as nn


class ToyTransformerEncoder(nn.Module):
    def __init__(self, input_dim, num_heads, hidden_dim):
        super(ToyTransformerEncoder, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim
        )
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=1)

    def forward(self, src):
        return self.encoder(src)


class TransformerLayer(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(TransformerLayer, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        self.layer_norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        attn_output, _ = self.multihead_attn(x, x, x)
        x = self.layer_norm1(x + attn_output)
        ff_output = self.feed_forward(x)
        x = self.layer_norm2(x + ff_output)
        return x


class TransformerDetailedImplementation(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers):
        super(TransformerDetailedImplementation, self).__init__()
        self.layers = nn.ModuleList([TransformerLayer(embed_dim, num_heads) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Transformer(nn.Module):
    def __init__(self, number_of_features, model_dim, output_dim, num_heads, num_layers,
                 window_width, ff_dim, dropout=0.1, patch_size=7, cnn_dropout=0.5):
        super(Transformer, self).__init__()
        self.number_of_features = number_of_features
        self.model_dim = model_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_width = window_width
        self.ff_dim = ff_dim
        self.dropout = dropout
        self.patch_size = patch_size
        self.cnn_dropout = cnn_dropout
        self.conv1 = torch.nn.Conv1d(number_of_features, self.model_dim, 7, padding='same')
        self.conv2 = torch.nn.Conv1d(self.model_dim, self.model_dim, 5, stride=2)
        # Input embedding layer
        self.embedding = torch.nn.Sequential(
            self.conv1,
            torch.nn.BatchNorm1d(self.model_dim),
            torch.nn.Dropout(p=self.cnn_dropout),
            torch.nn.ReLU(),

            self.conv2,
            torch.nn.BatchNorm1d(self.model_dim),
            torch.nn.Dropout(p=self.cnn_dropout),
            torch.nn.ReLU())

        # Positional encoding
        self.pos_encoding = self.create_positional_encoding(max_len=window_width)
        # assuming max sequence length 5000
        # Transformer layers
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=self.model_dim, nhead=self.num_heads,
                                                   dim_feedforward=self.ff_dim,
                                                   dropout=self.dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=self.num_layers)
        # Final output layer
        self.output_layer = nn.Linear(self.model_dim, self.output_dim)
        self.reset_parameters()

    def create_positional_encoding(self, max_len=1000):
        pe = torch.zeros(max_len, self.model_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.model_dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / self.model_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # pe = pe.unsqueeze(0).transpose(0, 1)
        return pe

    def forward(self, src):
        src = self.embedding(src).transpose(1, 2)
        # src = src * torch.sqrt(torch.tensor(self.model_dim, dtype=torch.float))
        # Adding positional encoding to the input embeddings
        src = src + self.pos_encoding[:src.shape[1]]
        # Forward pass through the Transformer encoder
        output = self.transformer_encoder(src)
        # Forward pass through the output layer
        output = self.output_layer(output)
        output = output[:, int(output.shape[1] / 2)]
        # Mean pooling over the sequence length dimension to get a single timestep output
        return output.squeeze()#torch.reshape(output, [-1])

    def reset_parameters(self):
        self.apply(Transformer.weights_init_uniform)
        # Initialize linear layers
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif p.dim() == 1:
                nn.init.constant_(p, 0.01)

    def to(self, *args, **kwargs):
        """Override the `to` method to move `pos_encoding` to the appropriate device."""
        # Use the base class 'to' method to move all the nn.Modules
        model = super(Transformer, self).to(*args, **kwargs)
        # Move the pos_encoding manually
        self.pos_encoding = self.pos_encoding.to(*args, **kwargs)
        return model
    
    def save_model(self, file_name, info=None):
        import pickle
        torch.save(self.state_dict(), file_name + '.pt')

        if info is None:
            info = {}
        info['number_of_features'] = self.number_of_features
        info['model_dim'] = self.model_dim
        info['output_dim'] = self.output_dim
        info['num_heads'] = self.num_heads
        info['num_layers'] = self.num_layers
        info['window_width'] = self.window_width
        info['ff_dim'] = self.ff_dim
        info['dropout'] = self.dropout
        info['patch_size'] = self.patch_size
        info['cnn_dropout'] = self.cnn_dropout
        with open(file_name + '.pkl', 'wb') as f:
            pickle.dump(info, f)
        # return info

    @staticmethod
    def make_model_from_file(file_name):
        import pickle
        with open(file_name + '.pkl', 'rb') as f:
            info = pickle.load(f)
        if not ('cnn_dropout' in info):
            info['cnn_dropout'] = 0.5
        model = Transformer(info['number_of_features'], info['model_dim'], info['output_dim'],
                            info['num_heads'], info['num_layers'], info['window_width'],
                            info['ff_dim'], info['dropout'], info['patch_size'], info['cnn_dropout'])
        model.load_state_dict(torch.load(file_name + '.pt'))
        return model, info

    @staticmethod
    def weights_init_uniform(m):
        if isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.Linear):
            m.weight.data.uniform_(-1.0, 1.0)
            if m.bias is not None:
                m.bias.data.fill_(0)


if __name__ == '__main__':
    # Model hyperparameters
    number_of_features = 6
    model_dim = 128
    output_dim = 3
    num_heads = 4
    num_layers = 1
    ff_dim = 128
    dropout = 0.1
    window_width = 320

    # Create a transformer model
    model = Transformer(number_of_features, model_dim, output_dim, num_heads,
                        num_layers, window_width, ff_dim, dropout)

    # Dummy input tensor (batch_size, sequence_length, number_of_features)
    dummy_input = torch.randn(128, number_of_features, window_width)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total number of parameters: {total_params*dropout}')
    # Forward pass through the model
    output = model(dummy_input)
    print(output.shape)  # Should output (batch_size, sequence_length, number_of_features)
