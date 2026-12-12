"""Character-level attentional encoder-decoder for grapheme-to-phoneme conversion.

Encoder: character embeddings -> 2-layer bidirectional LSTM, so each letter's
summary includes the letters around it.

Decoder: 2-layer LSTM that outputs one phone per step. At each step it uses
additive (Bahdanau) attention to pick which letters matter most, and input
feeding passes the previous attention output back in with the previous phone.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# Score given to padding so attention ignores it (finite to avoid errors on some hardware).
NEG_INF = -1e9 


class Encoder(nn.Module):
    """Character embeddings + bidirectional LSTM."""

    def __init__(self, n_chars, emb_dim, hidden, layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(n_chars, emb_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.rnn = nn.LSTM(emb_dim, hidden, num_layers=layers, bidirectional=True,
                           batch_first=True, dropout=dropout if layers > 1 else 0.0)

    def forward(self, src, src_lens):
        """Return per-letter encoder states (B, S, 2H) and the final (h, c), each
        (layers*2, B, H), which the bridge uses to initialize the decoder."""
        # Packing tells the LSTM to skip the padding at the end of short words.
        packed = pack_padded_sequence(self.drop(self.embed(src)), src_lens.cpu(),
                                      batch_first=True, enforce_sorted=False)
        out, (h, c) = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        return out, (h, c)


class AdditiveAttention(nn.Module):
    """Additive (Bahdanau) attention: score(q, k) = v^T tanh(W_q q + W_k k).

    Scores each letter against the current decoder state, softmaxes the scores into
    weights, and returns the weighted sum of the encoder states.
    """

    def __init__(self, query_dim, key_dim, attn_dim):
        super().__init__()
        self.w_query = nn.Linear(query_dim, attn_dim, bias=False)
        self.w_key = nn.Linear(key_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, keys):
        # W_k k only needs to be computed once per batch, the encoder states don't change between steps.
        return self.w_key(keys)

    def forward(self, query, proj_keys, values, mask):
        """Return the context vector (B, 2H), the weighted sum of encoder states, and
        the attention weights (B, S) for one decoder step."""   
        scores = self.v(torch.tanh(self.w_query(query).unsqueeze(1) + proj_keys)).squeeze(2)
        weights = torch.softmax(scores.masked_fill(~mask, NEG_INF), dim=1)
        return torch.bmm(weights.unsqueeze(1), values).squeeze(1), weights


class Seq2SeqG2P(nn.Module):
    """BiLSTM encoder + attentional LSTM decoder with input feeding, trained with teacher forcing."""

    def __init__(self, n_chars, n_phones, emb_dim=256, hidden=256, enc_layers=2,
                 dec_layers=2, dropout=0.3, sos_index=1, eos_index=2):
        super().__init__()
        self.sos_index, self.eos_index = sos_index, eos_index 
        self.dec_layers, self.hidden = dec_layers, hidden
        self.encoder = Encoder(n_chars, emb_dim, hidden, enc_layers, dropout)
        # Bridge turns the encoder's final memory into the decoder's starting memory.
        self.bridge_h = nn.Linear(2 * hidden, hidden)
        self.bridge_c = nn.Linear(2 * hidden, hidden)
        self.enc_layers = enc_layers
        self.phone_embed = nn.Embedding(n_phones, emb_dim, padding_idx=0)
        # Input is the previous phone plus the previous attentional vector (input feeding).
        self.decoder = nn.LSTM(emb_dim + hidden, hidden, num_layers=dec_layers, batch_first=True,
                               dropout=dropout if dec_layers > 1 else 0.0)
        self.attention = AdditiveAttention(hidden, 2 * hidden, hidden)
        self.combine = nn.Linear(hidden + 2 * hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_phones)

    # Pieces used by both training and prediction
    def encode(self, src, src_lens):
        """Run the encoder and return everything the decoder needs as a dict."""
        enc_out, (h, c) = self.encoder(src, src_lens)
        batch = src.size(0)
        # Top encoder layer's final forward and backward states -> decoder init, copied to each decoder layer.
        h_top = h.view(self.enc_layers, 2, batch, self.hidden)[-1]
        c_top = c.view(self.enc_layers, 2, batch, self.hidden)[-1]
        h0 = torch.tanh(self.bridge_h(torch.cat([h_top[0], h_top[1]], dim=1)))
        c0 = self.bridge_c(torch.cat([c_top[0], c_top[1]], dim=1))
        state = (h0.unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous(),
                 c0.unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous())
        lens = src_lens.to(src.device)
        mask = torch.arange(src.size(1), device=src.device).unsqueeze(0) < lens.unsqueeze(1)
        return {"values": enc_out, "keys": self.attention.project_keys(enc_out), "mask": mask,
                "state": state, "feed": enc_out.new_zeros(batch, self.hidden)}

    def step(self, prev_phone, memory):
        """One decoder step. Given the previous phone, update the decoder state in
        place and return logits for the next phone (B, n_phones)."""
        x = torch.cat([self.phone_embed(prev_phone), memory["feed"]], dim=1).unsqueeze(1)
        out, memory["state"] = self.decoder(x, memory["state"])
        out = out.squeeze(1)
        context, _ = self.attention(out, memory["keys"], memory["values"], memory["mask"])
        feed = self.drop(torch.tanh(self.combine(torch.cat([out, context], dim=1))))
        memory["feed"] = feed
        return self.out(feed)

    # Training
    def forward(self, src, src_lens, tgt_in, teacher_forcing=1.0):
        """Training forward pass: return logits (B, T, n_phones) for every target position.

        teacher_forcing=1.0 always feeds the gold previous phone; lower values feed
        the model's own prediction with probability 1 - teacher_forcing.
        """
        memory = self.encode(src, src_lens)
        prev = tgt_in[:, 0]  # <s>
        logits = []
        for t in range(tgt_in.size(1)):
            step_logits = self.step(prev, memory)
            logits.append(step_logits)
            if t + 1 < tgt_in.size(1):
                prev = tgt_in[:, t + 1]
                if teacher_forcing < 1.0:
                    use_model = torch.rand(prev.size(0), device=prev.device) >= teacher_forcing
                    prev = torch.where(use_model, step_logits.argmax(1), prev)
        return torch.stack(logits, dim=1)

    # Inference
    @torch.no_grad()
    def greedy_decode(self, src, src_lens, max_len=40):
        """Pick the most likely phone at each step until </s> or max_len.
        Returns one index list per word, without special tokens. Used for all reported results."""
        memory = self.encode(src, src_lens)
        batch = src.size(0)
        prev = torch.full((batch,), self.sos_index, dtype=torch.long, device=src.device)
        done = torch.zeros(batch, dtype=torch.bool, device=src.device)
        steps = []
        for _ in range(max_len):
            prev = self.step(prev, memory).argmax(1)
            steps.append(prev)
            done |= prev == self.eos_index
            if bool(done.all()):
                break
        seqs = torch.stack(steps, dim=1).tolist()
        return [s[: s.index(self.eos_index)] if self.eos_index in s else s for s in seqs]

def build_model(config, n_chars, n_phones, sos_index, eos_index):
    """Create the model using the settings in config."""
    return Seq2SeqG2P(n_chars, n_phones, emb_dim=config["emb_dim"], hidden=config["hidden"],
                      enc_layers=config["enc_layers"], dec_layers=config["dec_layers"],
                      dropout=config["dropout"], sos_index=sos_index, eos_index=eos_index)