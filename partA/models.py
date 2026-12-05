"""
NOTES:
import torchvision.models as models

for pretrained ResNet18 
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1) (Torchvision >= 0.13) 
model = models.resnet18(pretrained=True) (Torchvision < 0.13)

https://github.com/arubior/bilstm --> BiLSTM
https://github.com/yangyucheng000/textcnn --> TextCNN 

Text: use 128-dimensional embeddings and TextCNN or a one-layer BiLSTM. 
Build a training-only vocabulary; start with a 64-token limit.

In this file we re-make the TextCNN and BiLSTM architectures to train them from scratch with our data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):
    def __init__(self, 
                 vocab_size,
                 num_classes, 
                 embedding_dim=128,
                 num_filters=100,
                 kernel_sizes=(3,4,5),
                 dropout=0.5,
                 padding_idx=0):
        
        super().__init__()

        self.padding_idx = padding_idx
        self.kernel_sizes = kernel_sizes

        # trainable embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        # parallel conv layers
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=k
            )
            for k in kernel_sizes
        ])

        # dimensions of the extract text features 
        self.feature_dim = num_filters * len(kernel_sizes)

        # dropout 
        self.dropout = nn.Dropout(dropout)

        # fc classifier layers
        self.fc = nn.Linear(
            self.feature_dim,
            num_classes
        )

    def extract_features(self, x):

        # calculate number of non-padded tokens
        lengths = (x != self.padding_idx).sum(dim=1)

        # embedding lookup (B,64) --> (B, 64, 128)
        x = self.embedding(x)

        # rearranging dimensions for conv1d 
        # B, 64, 128 --> B, 64, 128 
        x = x.transpose(1, 2)

        pooled_features = []

        for conv, k in zip(self.convs, self.kernel_sizes):

            # apply convolution and activation 
            features = F.relu(conv(x))

            # valid convolutions positions
            valid_lengths = (lengths - k + 1).clamp(min=1)

            positions = torch.arange(
                features.size(2),
                device=features.device
            )

            # mask unnecesary padded positions
            mask = positions[None, :] >= valid_lengths[:, None]

            features = features.masked_fill(
                mask.unsqueeze(1),
                float("-inf")
            )

            # Global max pooling
            pooled = features.max(dim=2).values

            pooled = pooled.masked_fill(
                (lengths == 0).unsqueeze(1),
                0.0
            )

            pooled_features.append(pooled)

        # concat features from all convolutions
        features = torch.cat(pooled_features, dim=1)

        return features

    def forward(self, x):
        x = self.extract_features(x)

        x = self.dropout(x)

        x = self.fc(x)

        return x


class BiLSTM(nn.Module):

    def __init__(self, 
                 vocab_size,
                 num_classes, 
                 embedding_dim=128,
                 hidden_dim=256,
                 dropout=0.5,
                 padding_idx=0
    ):
        super().__init__()

        self.padding_idx = padding_idx

        # Trainable embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        # One-layer bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # Forward and backward hidden states
        self.feature_dim = 2 * hidden_dim

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Fully connected classification layer
        self.fc = nn.Linear(
            self.feature_dim,
            num_classes
        )

    # convert an entire tweet into a single numerical vector 
    # that captures its useful linguistic information
    def extract_features(self, x):

        # this pretty much tells us how many tokens were padded because the lstm 
        # updates its embedding sequentially so that it wont keep updating them 
        # for 0 (being equivelant to padding)
        # finds lengths of tweets
        lengths = (x != self.padding_idx).sum(dim=1)

        # embedding lookup --> retrieving the embedding vector 
        # corresponding to a token ID
        # replaces token ids with their embedding vectors
        x = self.embedding(x)

        # takes padded sequences and converts them 
        # into a more compact representation that the LSTM understands
        # packs sequences so lstm ignores padding
        packed = pack_padded_sequence(
            x, 
            lengths.clamp(min=1).cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # lstm returns 3 things: 
        # - output (hidden state outputs at every time step)
        # - hidden (final hidden states)
        # - cell (final cell states - internal LSTM memory) 
        # processes sequences in both directions
        _, (hidden, cell) = self.lstm(packed)


        # extracting the final hidden state of each direction
        # because of the way they are stored 
        # retrieve final state of each direction
        forward_hidden = hidden[-2] # second to last is the forward 
        backward_hidden = hidden[-1] # last is the backward hidden layer

        # combined both directions in a vector
        features = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        # replaces selected elements of a tensor with a specified value -->
        # True --> 0 (it was padded)
        # False --> the value (it was not padded)
        # sets features of completelly empty tweets to 0
        features = features.masked_fill(
            (lengths == 0).unsqueeze(1),
            0.0
        )

        # returns representations of each entire tweet
        return features

    def forward(self, x):

        # represent each entire tweet numerically 
        x = self.extract_features(x)
        # regularisation
        x = self.dropout(x)
        # clasification
        x = self.fc(x)
        return x


class ImageClassifier(nn.Module):

    def __init__(self, input_dim=512, num_classes=2):
        super().__init__()

        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class FusionModel(nn.Module):

    def __init__(
        self,
        text_model,
        image_dim=512,
        text_dim=300,
        hidden_dim=128,
        num_classes=2,
        dropout=0.5
    ):
        super().__init__()

        self.text_model = text_model

        # Freeze the unused text-only classification layer
        for p in self.text_model.fc.parameters():
            p.requires_grad = False

        # Ensure both text architectures produce
        # the same feature dimension
        self.text_projection = (
            nn.Identity()
            if text_model.feature_dim == text_dim
            else nn.Linear(text_model.feature_dim, text_dim)
        )

        # Small MLP classifier
        self.mlp = nn.Sequential(
            nn.Linear(image_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, text, image_features):

        # Extract text representation
        text_features = self.text_model.extract_features(text)

        # Standardise text feature dimension
        text_features = self.text_projection(text_features)

        # Concatenate image and text features
        combined = torch.cat(
            (image_features, text_features),
            dim=1
        )

        # Classification
        output = self.mlp(combined)

        return output