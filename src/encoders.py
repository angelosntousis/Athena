"""Text encoders and a shared MLP classification head.

Pool static word representations or process them recurrently, then predict
log class probabilities. Parameterization and checkpoint keys match the original
experiments; the code is consolidated here rather than split by coursework task.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class EmbedAndPoolEncoder(nn.Module):
    """Represent a review by the mean of its word vectors, or optionally their sum."""

    def __init__(self, embedding_matrix, average_pool=True, padding_idx=0, freeze_embeddings=True):
        super().__init__()
        self.average_pool = average_pool
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=padding_idx
        )

    @property
    def enc_dim(self):
        return self.embedding.embedding_dim

    @property
    def pad_idx(self):
        return self.embedding.padding_idx

    def forward(self, x):
        # Ignore padding explicitly, including nonzero imported pad vectors.
        valid = x.ne(self.pad_idx)
        total = self.embedding(x).masked_fill(~valid.unsqueeze(-1), 0).sum(dim=-2)
        divisor = 1
        if self.average_pool:
            divisor = valid.sum(dim=-1, keepdim=True).clamp_min(1)
        return total / divisor

class LSTMEncoder(nn.Module):
    """Represent a review by the hidden state after its last token."""

    def __init__(self, hidden_size, embedding_matrix, padding_idx=0, freeze_embeddings=True,
                 word_dropout=0.0, num_layers=1, lstm_dropout=0.0):
        super().__init__()
        if num_layers == 1 and lstm_dropout != 0.0:
            raise ValueError("LSTM dropout acts between layers and requires num_layers >= 2.")
        self.hidden_size = hidden_size
        self.word_dropout = word_dropout
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=padding_idx
        )
        self.lstm = nn.LSTM(self.embedding.embedding_dim, hidden_size, num_layers=num_layers,
                            dropout=lstm_dropout, batch_first=True)

    @property
    def enc_dim(self):
        return self.hidden_size

    @property
    def pad_idx(self):
        return self.embedding.padding_idx

    def forward(self, x):
        embedded = self.embedding(x)
        valid = x.ne(self.pad_idx)
        if self.training and self.word_dropout > 0:
            drop = (torch.rand(x.shape, device=embedded.device) < self.word_dropout) & valid
            embedded = embedded.masked_fill(drop.unsqueeze(-1), 0.0)

        # Packing stops the LSTM at the last real token in each review.
        lengths = valid.sum(dim=-1).cpu()
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return hidden[-1]

class RNNEncoder(nn.Module):
    def __init__(self, hidden_size, embedding_matrix, padding_idx=0, freeze_embeddings=True):
        """
        hidden_size: the size of the recurrent state

        To simplify implementation, we treat the embedding layer as part of the encoder.

        embedding_matrix: word vectors
        padding_idx: the id of the pad token
        freeze_embeddings: treat the vectors as frozen or not
        """
        super().__init__()
        vocab_size, embedding_dim = embedding_matrix.shape
        self.emb_dim = embedding_dim
        self.hidden_size = hidden_size
        # Pretrained embeddings
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix,
            freeze=freeze_embeddings,
            padding_idx=padding_idx
        )
        # Here's the design of the update
        # see that we can achieve the same parameterisation as explained above
        # via h[i] = tanh(linear(concat(e, h[i-1])))
        # so the key trainable component of the simplest recurrent encoder is this one non-linear transformation with D+H inputs and H outputs
        self.elman_net = nn.Sequential(
            nn.Linear(embedding_dim + hidden_size, hidden_size),
            nn.Tanh(),
        )

    @property
    def enc_dim(self):
        return self.hidden_size

    @property
    def pad_idx(self):
        return self.embedding.padding_idx

    def forward(self, x):
        """
        Encode each sequence in the batch into a single H-dimensional vector.

        x: a batch of sequences of token ids
        """

        embeddings = self.embedding(x)  # (batch_size, max_len, emb_dim)
        # intial state
        # zeros on the same device and with the same dtype as embeddings.
        h = torch.zeros(x.shape[:-1] + (self.hidden_size,), dtype=embeddings.dtype, device=embeddings.device)
        max_len = x.shape[-1]
        for t in range(max_len):
            e_t = embeddings[..., t, :]  # (..., emb_dim)
            # Candidate state for every example in the batch.
             # (..., hidden_dim)
            h_candidate = self.elman_net(torch.cat([e_t, h], -1))
            # Update valid positions; retain the old state at padding positions.
            # (..., 1)
            valid = x[..., t].ne(self.embedding.padding_idx).unsqueeze(-1)
            # (..., hidden_dim)
            h = torch.where(valid, h_candidate, h)
        return h

class SoftmaxRegressor(nn.Module):
    """
    This is a softmax regressor,
     it works with encoded text h(x) as input.
    The map from h(x) to outputs uses an MLP.

    One important detail: for numerical stability the output is not softmax-activitate,
     rather, it is logsoftmax-activated. This means the outputs are log prob masses, not prob masses.
    """
    def __init__(self, hidden_size1, hidden_size2, num_classes, encoder: nn.Module, dropout=0.):
        """
        hidden_size1: size of first hidden layer (in the output transformation)
        hidden_size2: size of second hidden layer
        num_classes: number of possible classes
        encoder: an nn.Module that maps each x to a single vector of size encoder.enc_dim
        """
        super().__init__()
        self.encoder = encoder
        self.num_classes = num_classes
        self.dropout_rate = dropout
        self.output_layer = nn.Sequential(
            nn.Dropout(p=dropout), # dropout is a regularisation technique (whereby at some rate, we drop/0-out inputs to a linear layer)
            nn.Linear(encoder.enc_dim, hidden_size1),
            nn.Tanh(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size1, hidden_size2),
            nn.Tanh(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size2, num_classes),
            nn.LogSoftmax(dim=-1) # for numerical stability, it is common to use log softmax, rather than softmax
        )

    def forward(self, x):
        # [..., enc_dim]
        h = self.encoder(x)
        # [...,num_classes]
        logprobs = self.output_layer(h)
        return logprobs
