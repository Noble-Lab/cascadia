from .depthcharge.encoders import PeakEncoder, FloatEncoder
from .depthcharge.transformers import SpectrumTransformerEncoder, PeptideTransformerDecoder
from typing import Any, Dict, Iterable, List, Tuple
import torch
import numpy as np
import pytorch_lightning as pl

class AugmentedPeakEncoder(torch.nn.Module):
    """Encode an augmented m/z, intensity,

    Parameters
    ----------
    d_model : int
        The number of features to output.
    min_rt_wavelength : float, optional
        The minimum wavelength to use for m/z.
    max_rt_wavelength : float, optional
        The maximum wavelength to use for m/z.
    min_intensity_wavelength : float, optional
        The minimum wavelength to use for intensity. The default assumes
        intensities between [0, 1].
    max_intensity_wavelength : float, optional
        The maximum wavelength to use for intensity. The default assumes
        intensities between [0, 1].
    """

    def __init__(
        self,
        d_model: int,
        min_intensity_wavelength: float = 1e-6,
        max_intensity_wavelength: float = 1,
        min_rt_wavelength: float = 1e-6,
        max_rt_wavelength: float = 10
    ) -> None:
        """Initialize the MzEncoder."""
        super().__init__()
        self.d_model = d_model

        self.peak_encoder = PeakEncoder(
            d_model,
            min_intensity_wavelength,
            max_intensity_wavelength,
            learnable_wavelengths = False
        )

        self.rt_encoder = FloatEncoder(
            d_model,
            min_wavelength=min_rt_wavelength,
            max_wavelength=max_rt_wavelength
        )

        self.level_encoder = torch.nn.Embedding(3, d_model)

        self.combiner = torch.nn.Linear(3 * d_model, d_model, bias=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Encode m/z values, intensities, rts, and mslevel

        Note that we expect intensities to fall within the interval [0, 1].

        Parameters
        ----------
        X : torch.Tensor of shape (n_spectra, n_peaks, 4)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is a 4-tuple
            specifying the (m/z, intensity, retention time, ms level) for each peak.
            These are zero-padded, such that all of the spectra in the batch
            are the same length.

        Returns
        -------
        torch.Tensor of shape (n_spectra, n_peaks, d_model)
            The encoded features for the augmented mass spectra.
        """

        encoded = torch.cat(
            [
                self.peak_encoder(X),
                self.rt_encoder(X[:, :, 2]),
                self.level_encoder(X[:, :, 3].int())
            ],
            dim=2,
        )

        return self.combiner(encoded)

class AugmentedSpec2Pep(pl.LightningModule):
    def __init__(
            self,
            d_model,
            n_layers,
            rt_width,
            n_head,
            dropout,
            dim_feedforward,
            tokenizer,
            max_charge,
            lr = 1e-4,
            frag_weight = 20,
            lr_decay=1e-9, 
            alpha = 1e-3
        ):

        super().__init__()

        self.peak_encoder = AugmentedPeakEncoder(
            d_model=d_model,
            max_rt_wavelength=2*rt_width
        )

        self.spectrum_encoder = SpectrumTransformerEncoder(
            d_model=d_model,
            n_head=n_head,
            n_layers=n_layers,
            dropout=dropout,
            dim_feedforward=dim_feedforward,
            peak_encoder=self.peak_encoder
        )

        self.decoder = PeptideTransformerDecoder(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            n_tokens=tokenizer,
            max_charge=max_charge
        )

        self.prec_layer = torch.nn.Linear(d_model,1)
        self.frag_layer = torch.nn.Linear(d_model,2)

        self.CELoss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.fragCELoss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.,frag_weight]))
        self.MSELoss = torch.nn.MSELoss()
        self.lr = lr
        self.lr_decay=lr_decay
        self.alpha = alpha
        self.tokenizer = tokenizer

    def _forward_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        sequences: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.spectrum_encoder(spectra)
        result =  self.decoder(sequences, precursors, *emb)
        spec_rep = emb[0][:,0]
        pred_prec = self.prec_layer(spec_rep)[:,0]
        pred_frag = self.frag_layer(emb[0])

        return result, pred_prec, pred_frag

    def training_step(self, batch):

        spectra, precursors, sequences, frag_labels, _ = batch
        preds, pred_prec, pred_frags= self._forward_step(spectra, precursors, sequences)
        preds_seqs = torch.argmax(preds, dim=2)[:,:-1]
        preds = preds[:,:-1,:].reshape(-1, len(self.tokenizer) + 1)
        true_seqs = batch[2][:,:]

        loss = self.CELoss(preds,true_seqs.flatten())

        true_prec = batch[1][:,0]/1000
        mse_loss = self.MSELoss(pred_prec, true_prec)

        pred_frags = pred_frags[:,1:,:].reshape(-1, 2)
        frag_loss = self.alpha * self.fragCELoss(pred_frags, frag_labels)

        correct_aas = torch.logical_or(preds_seqs == true_seqs, true_seqs == 0)
        aa_acc = torch.mean(correct_aas.float())

        correct_peps = torch.mean(correct_aas.float(), dim=1) == 1
        pep_acc = torch.mean(correct_peps.float())

        frag_acc = torch.mean((torch.argmax(pred_frags, dim=1) == frag_labels).float())
        frag_baseline = 1 - torch.sum(frag_labels)/len(frag_labels)

        self.log(
            "Train CELoss",
            loss.detach()
        )
        self.log(
            "Train Frag Loss",
            frag_loss.detach()
        )
        self.log(
            "Train AA Acc.",
            aa_acc.detach()
        )
        self.log(
            "Train Pep. Acc.",
            pep_acc.detach()
        )
        self.log(
            "Train Frag Acc.",
            frag_acc.detach()
        )

        return loss + frag_loss

    def validation_step(self, batch, _):
        torch.set_grad_enabled(True)

        spectra, precursors, sequences, frag_labels, _ = batch
        preds, pred_prec, pred_frags = self._forward_step(spectra, precursors, sequences)
        preds_seqs = torch.argmax(preds, dim=2)[:,:-1]
        preds = preds[:,:-1,:].reshape(-1, len(self.tokenizer) + 1)
        true_seqs = batch[2][:,:]
        loss = self.CELoss(preds,true_seqs.flatten())

        pred_frags = pred_frags[:,1:,:].reshape(-1, 2)
        frag_loss = self.alpha*self.fragCELoss(pred_frags, frag_labels)
        frag_acc = torch.mean((torch.argmax(pred_frags, dim=1) == frag_labels).float())
        frag_baseline = 1 - torch.sum(frag_labels)/len(frag_labels)

        correct_aas = torch.logical_or(preds_seqs == true_seqs, true_seqs == 0)
        padding = torch.sum(true_seqs == 0)
        aa_acc = (torch.sum(correct_aas.float()) - padding) / torch.sum(true_seqs != 0)

        correct_peps = torch.mean(correct_aas.float(), dim=1) == 1
        pep_acc = torch.mean(correct_peps.float())

        self.log(
            f"Val CELoss",
            loss.detach(),
            on_epoch=True,
            sync_dist=True
        )
        self.log(
            f"Val Frag Loss",
            frag_loss.detach(),
            on_epoch=True,
            sync_dist=True
        )
        self.log(
            f"Val AA Acc.",
            aa_acc.detach(),
            on_epoch=True,
            sync_dist=True
        )
        self.log(
            f"Val Pep. Acc.",
            pep_acc.detach(),
            on_epoch=True,
            sync_dist=True
        )
        self.log(
            f"Val Frag Acc.",
            frag_acc.detach(),
            on_epoch=True,
            sync_dist=True
        )

        return loss + frag_loss, pep_acc

    def predict_step(self, batch, *args):
        """Greedy autoregressive decoding of a batch of augmented spectra.

        The spectrum encoder is run exactly once per unique spectrum in the
        batch (augmented spectra are emitted once per candidate charge state
        with identical peaks, and the charge only enters the decoder). The
        decoder is then applied step by step, stopping as soon as every
        sequence in the batch has produced a stop token.
        """
        spectra, precursors, sequences, frag_labels, rts = batch
        device = spectra.device
        n_spectra = spectra.shape[0]
        max_length = sequences.shape[1] + 1

        with torch.no_grad():
            # Encode each unique spectrum only once.
            flat = spectra.reshape(n_spectra, -1)
            unique_spectra, inverse = torch.unique(
                flat.cpu(), dim=0, return_inverse=True
            )
            if unique_spectra.shape[0] < n_spectra:
                unique_spectra = unique_spectra.reshape(-1, *spectra.shape[1:])
                memory, mem_mask = self.spectrum_encoder(
                    unique_spectra.to(device)
                )
                inverse = inverse.to(device)
                memory, mem_mask = memory[inverse], mem_mask[inverse]
            else:
                memory, mem_mask = self.spectrum_encoder(spectra)

            cur_sequences, aa_conf = self.decoder.greedy_decode(
                precursors,
                memory,
                mem_mask,
                max_length=max_length,
                stop_int=self.tokenizer.stop_int,
            )

        cur_sequences = cur_sequences.cpu()
        aa_conf = aa_conf.cpu()
        pred_seqs = self.tokenizer.detokenize(cur_sequences)
        # Move to the CPU first: element-wise iteration over a GPU tensor
        # forces one device synchronization per token.
        true_seqs = self.tokenizer.detokenize(batch[2].cpu())

        # Number of decoded tokens up to and including the stop token.
        is_stop = cur_sequences == self.tokenizer.stop_int
        has_stop = is_stop.any(dim=1)
        n_tokens = torch.where(
            has_stop,
            is_stop.float().argmax(dim=1) + 1,
            torch.full_like(has_stop, cur_sequences.shape[1], dtype=torch.long),
        )
        log_conf = torch.log(aa_conf)
        token_mask = (
            torch.arange(cur_sequences.shape[1])[None, :] < n_tokens[:, None]
        )
        pep_conf = (log_conf * token_mask).sum(dim=1)

        trimmed_pred_seqs = [pep.split("$")[0] for pep in pred_seqs]
        return trimmed_pred_seqs, true_seqs, list(pep_conf), aa_conf, rts, precursors

    def configure_optimizers(self):
        """
        Initialize the optimizer.
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay = self.lr_decay)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer, warmup=10000, max_iters=100000
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm up followed by cosine shaped decay.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup : int
        The number of warm up iterations.
    max_iters : torch.optim
        The total number of iterations.
    """

    def __init__(
        self, optimizer: torch.optim.Optimizer, warmup: int, max_iters: int
    ):
        self.warmup, self.max_iters = warmup, max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_iters))
        if epoch <= self.warmup:
            lr_factor *= epoch / self.warmup
        return lr_factor
