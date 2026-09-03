"""Transformer models for peptides."""
import torch
import torch.nn.functional as F

from ..encoders import FloatEncoder, PositionalEncoder
from ..tokenizers import PeptideTokenizer


class _PeptideTransformer(torch.nn.Module):
    """A transformer base class for peptide sequences.

    Parameters
    ----------
    n_tokens : int or PeptideTokenizer
        The number of tokens used to tokenize peptide sequences.
    d_model : int
        The latent dimensionality to represent the amino acids in a peptide
        sequence.
    positional_encoder : PositionalEncoder or bool
        The positional encodings to use for the amino acid sequence. If
        ``True``, the default positional encoder is used. ``False`` disables
        positional encodings, typically only for ablation tests.
    max_charge : int
        The maximum precursor charge to embed.
    """

    def __init__(
        self,
        n_tokens: int | PeptideTokenizer,
        d_model: int,
        positional_encoder: PositionalEncoder | bool,
        max_charge: int,
    ) -> None:
        super().__init__()
        try:
            n_tokens = len(n_tokens)
        except TypeError:
            pass

        if callable(positional_encoder):
            self.positional_encoder = positional_encoder
        elif positional_encoder:
            self.positional_encoder = PositionalEncoder(d_model)
        else:
            self.positional_encoder = torch.nn.Identity()

        self.charge_encoder = torch.nn.Embedding(max_charge + 1, d_model)
        self.aa_encoder = torch.nn.Embedding(
            n_tokens + 1,
            d_model,
            padding_idx=0,
        )

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device


class PeptideTransformerEncoder(_PeptideTransformer):
    """A transformer encoder for peptide sequences.

    Parameters
    ----------
    n_tokens : int or PeptideTokenizer
        The number of tokens used to tokenize peptide sequences.
    d_model : int
        The latent dimensionality to represent the amino acids in a peptide
        sequence.
    nhead : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``nhead``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    positional_encoder : PositionalEncoder or bool, optional
        The positional encodings to use for the amino acid sequence. If
        ``True``, the default positional encoder is used. ``False`` disables
        positional encodings, typically only for ablation tests.
    max_charge : int, optional
        The maximum charge state for peptide sequences.
    """

    def __init__(
        self,
        n_tokens: int | PeptideTokenizer,
        d_model: int = 128,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        positional_encoder: PositionalEncoder | bool = True,
        max_charge: int = 5,
    ) -> None:
        """Initialize a PeptideEncoder."""
        super().__init__(
            n_tokens=n_tokens,
            d_model=d_model,
            positional_encoder=positional_encoder,
            max_charge=max_charge,
        )

        # The Transformer layers:
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )

        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        charges: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the next amino acid for a collection of sequences.

        Parameters
        ----------
        tokens : torch.Tensor of size (batch_size, peptide_length)
            The integer tokens describing each peptide sequence, padded
            to the maximum peptide length in the batch with 0s.
        charges : torch.Tensor of size (batch_size,)
            The charge state of each peptide.

        Returns
        -------
        latent : torch.Tensor of shape (n_sequences, len_sequence, d_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        """
        # Encode everything:
        encoded = self.aa_encoder(tokens)
        charges = self.charge_encoder(charges)[:, None]
        encoded = torch.cat([charges, encoded], dim=1)

        # Create mask
        mask = ~encoded.sum(dim=2).bool()

        # Add positional encodings
        encoded = self.positional_encoder(encoded)

        # Run through the model:
        latent = self.transformer_encoder(encoded, src_key_padding_mask=mask)
        return latent, mask


class PeptideTransformerDecoder(_PeptideTransformer):
    """A transformer decoder for peptide sequences.

    Parameters
    ----------
    n_tokens : int or PeptideTokenizer
        The number of tokens used to tokenize peptide sequences.
    d_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    nhead : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``nhead``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    positional_encoder : PositionalEncoder or bool, optional
        The positional encodings to use for the amino acid sequence. If
        ``True``, the default positional encoder is used. ``False`` disables
        positional encodings, typically only for ablation tests.
    max_charge : int, optional
        The maximum charge state for peptide sequences.
    """

    def __init__(
        self,
        n_tokens: int | PeptideTokenizer,
        d_model: int = 128,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        positional_encoder: PositionalEncoder | bool = True,
        max_charge: int = 5,
    ) -> None:
        """Initialize a PeptideDecoder."""
        super().__init__(
            n_tokens=n_tokens,
            d_model=d_model,
            positional_encoder=positional_encoder,
            max_charge=max_charge,
        )

        # Additional model components
        self.mass_encoder = FloatEncoder(d_model)
        layer = torch.nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )

        self.transformer_decoder = torch.nn.TransformerDecoder(
            layer,
            num_layers=n_layers,
        )

        self.final = torch.nn.Linear(
            d_model,
            self.aa_encoder.num_embeddings,
        )

    def forward(
        self,
        tokens: torch.Tensor | None,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the next amino acid for a collection of sequences.

        Parameters
        ----------
        tokens : list of str, torch.Tensor, or None
            The partial peptide sequences for which to predict the next
            amino acid. Optionally, these may be the token indices instead
            of a string.
        precursors : torch.Tensor of size (batch_size, 2)
            The precursor mass (axis 0) and charge (axis 1).
        memory : torch.Tensor of shape (batch_size, n_peaks, d_model)
            The representations from a ``TransformerEncoder``, such as a
            ``SpectrumEncoder``.
        memory_key_padding_mask : torch.Tensor of shape (batch_size, n_peaks)
            The mask that indicates which elements of ``memory`` are padding.

        Returns
        -------
        scores : torch.Tensor of size (batch_size, len_sequence, n_amino_acids)
            The raw output for the final linear layer. These can be Softmax
            transformed to yield the probability of each amino acid for the
            prediction.

        """
        # Prepare sequences
        if tokens is None:
            tokens = torch.tensor([[]]).to(self.device)

        # Encode everything:
        tokens = self.aa_encoder(tokens)
        masses = self.mass_encoder(precursors[:, None, 0])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursors = masses + charges[:, None, :]

        # Feed through model:
        tgt = torch.cat([precursors, tokens], dim=1)
        tgt_key_padding_mask = tgt.sum(axis=2) == 0
        tgt = self.positional_encoder(tgt)
        tgt_mask = generate_tgt_mask(tgt.shape[1]).to(self.device)
        preds = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask.to(self.device),
        )
        return self.final(preds)


    @torch.no_grad()
    def greedy_decode(
        self,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        max_length: int,
        stop_int: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy autoregressive decoding with key/value caching.

        This computes exactly the same sequence of next-token distributions
        as calling ``forward`` repeatedly with a growing prefix, but each
        decoding step only processes the newest position: the self-attention
        keys/values of earlier positions and the cross-attention keys/values
        of the spectrum memory are computed once and cached.

        Parameters
        ----------
        precursors : torch.Tensor of size (batch_size, 2)
            The precursor mass (axis 0) and charge (axis 1).
        memory : torch.Tensor of shape (batch_size, n_peaks, d_model)
            The representations from the spectrum encoder.
        memory_key_padding_mask : torch.Tensor of shape (batch_size, n_peaks)
            The mask that indicates which elements of ``memory`` are padding.
        max_length : int
            The maximum number of tokens to decode.
        stop_int : int
            The integer index of the stop token. Decoding halts early once
            every sequence in the batch has emitted it.

        Returns
        -------
        tokens : torch.Tensor of shape (batch_size, n_steps)
            The greedily decoded token indices.
        confidences : torch.Tensor of shape (batch_size, n_steps)
            The softmax probability of each decoded token.
        """
        device = memory.device
        batch_size = memory.shape[0]
        layers = self.transformer_decoder.layers
        n_head = layers[0].self_attn.num_heads
        memory_key_padding_mask = memory_key_padding_mask.to(device)
        mem_attn_mask = _padding_to_attn_mask(memory_key_padding_mask)

        # Cross-attention keys/values of the memory never change: cache them.
        mem_kv = [
            (
                _heads(_in_proj(layer.multihead_attn, memory, 1), n_head),
                _heads(_in_proj(layer.multihead_attn, memory, 2), n_head),
            )
            for layer in layers
        ]
        self_kv = [None] * len(layers)

        # Position 0 is the precursor "token".
        masses = self.mass_encoder(precursors[:, None, 0])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        x = masses + charges[:, None, :]
        key_padding = torch.zeros(
            (batch_size, 0), dtype=torch.bool, device=device
        )

        tokens = []
        confidences = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for pos in range(max_length):
            # Padding mask matching forward(): all-zero embeddings are padding.
            key_padding = torch.cat(
                [key_padding, (x.sum(dim=2) == 0)], dim=1
            )
            self_attn_mask = _padding_to_attn_mask(key_padding)
            x = _positional_encoding(self.positional_encoder, pos, x)

            for idx, layer in enumerate(layers):
                x = _decoder_layer_step(
                    layer,
                    x,
                    self_kv,
                    idx,
                    self_attn_mask,
                    mem_kv[idx],
                    mem_attn_mask,
                    n_head,
                )

            scores = torch.softmax(self.final(x[:, -1, :]), dim=1)
            conf, next_token = scores.max(dim=1)
            tokens.append(next_token)
            confidences.append(conf)
            finished |= next_token == stop_int
            if bool(finished.all()):
                break

            x = self.aa_encoder(next_token)[:, None, :]

        return torch.stack(tokens, dim=1), torch.stack(confidences, dim=1)


def _in_proj(
    attn: torch.nn.MultiheadAttention, x: torch.Tensor, which: int
) -> torch.Tensor:
    """Apply the query (0), key (1), or value (2) input projection."""
    d = attn.embed_dim
    weight = attn.in_proj_weight[which * d : (which + 1) * d]
    bias = attn.in_proj_bias
    if bias is not None:
        bias = bias[which * d : (which + 1) * d]

    return F.linear(x, weight, bias)


def _heads(x: torch.Tensor, n_head: int) -> torch.Tensor:
    """Reshape (batch, length, d_model) to (batch, n_head, length, d_head)."""
    batch_size, length, d_model = x.shape
    return x.view(batch_size, length, n_head, d_model // n_head).transpose(
        1, 2
    )


def _padding_to_attn_mask(key_padding_mask: torch.Tensor) -> torch.Tensor:
    """Convert a boolean key padding mask (True = pad) to an SDPA mask."""
    if not bool(key_padding_mask.any()):
        return None

    return ~key_padding_mask[:, None, None, :]


def _attention(
    attn: torch.nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None,
    n_head: int,
) -> torch.Tensor:
    """Multi-head attention with pre-projected keys and values."""
    batch_size, length, d_model = query.shape
    q = _heads(_in_proj(attn, query, 0), n_head)
    out = F.scaled_dot_product_attention(q, key, value, attn_mask=attn_mask)
    out = out.transpose(1, 2).reshape(batch_size, length, d_model)
    return attn.out_proj(out)


def _decoder_layer_step(
    layer: torch.nn.TransformerDecoderLayer,
    x: torch.Tensor,
    self_kv: list,
    idx: int,
    self_attn_mask: torch.Tensor | None,
    mem_kv: tuple[torch.Tensor, torch.Tensor],
    mem_attn_mask: torch.Tensor | None,
    n_head: int,
) -> torch.Tensor:
    """One post-norm TransformerDecoderLayer applied to the newest position."""
    if layer.norm_first:
        raise NotImplementedError("Only post-norm decoder layers are supported.")

    k = _heads(_in_proj(layer.self_attn, x, 1), n_head)
    v = _heads(_in_proj(layer.self_attn, x, 2), n_head)
    if self_kv[idx] is not None:
        k = torch.cat([self_kv[idx][0], k], dim=2)
        v = torch.cat([self_kv[idx][1], v], dim=2)

    self_kv[idx] = (k, v)

    x = layer.norm1(
        x + _attention(layer.self_attn, x, k, v, self_attn_mask, n_head)
    )
    x = layer.norm2(
        x
        + _attention(
            layer.multihead_attn, x, mem_kv[0], mem_kv[1], mem_attn_mask, n_head
        )
    )
    x = layer.norm3(
        x + layer.linear2(layer.activation(layer.linear1(x)))
    )
    return x


def _positional_encoding(
    encoder: torch.nn.Module, position: int, x: torch.Tensor
) -> torch.Tensor:
    """Add the positional encoding for a single sequence position."""
    if isinstance(encoder, torch.nn.Identity):
        return x

    pos = torch.tensor(float(position)).type_as(encoder.sin_term)
    sin_pos = torch.sin(pos / encoder.sin_term)
    cos_pos = torch.cos(pos / encoder.cos_term)
    return x + torch.cat([sin_pos, cos_pos])[None, None, :]


def generate_tgt_mask(sz: int) -> torch.Tensor:
    """Generate a square mask for the sequence.

    Parameters
    ----------
    sz : int
        The length of the target sequence.
    """
    return ~torch.triu(torch.ones(sz, sz, dtype=torch.bool)).transpose(0, 1)
