import math
import torch
from torch import nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class RKRec(SequentialRecommender):
    def __init__(self, config, dataset):
        super(RKRec, self).__init__(config, dataset)

        self.hidden_size = config["hidden_size"]
        self.loss_type = config["loss_type"]
        self.num_layers = config["num_layers"]
        self.dropout_prob = config["dropout_prob"]

        self.cl_weight = config["cl_weight"] if "cl_weight" in config else 0.0

        self.cl_temperature = config['cl_temperature'] if 'cl_temperature' in config else 0.2

        # Rational kernel hyperparameters
        self.n_groups = config["n_groups"]
        self.n_poles = config["n_poles"]
        self.fir_order = config["fir_order"]
        self.kernel_size = config["kernel_size"]
        self.pole_max = config["pole_max"] if "pole_max" in config else 0.995

        assert (
            self.hidden_size % self.n_groups == 0
        ), "hidden_size must be divisible by n_groups"

        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )

        self.input_layer_norm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.input_dropout = nn.Dropout(self.dropout_prob)

        self.mixer_layers = nn.ModuleList(
            [
                RationalKernelLayer(
                    d_model=self.hidden_size,
                    n_groups=self.n_groups,
                    n_poles=self.n_poles,
                    fir_order=self.fir_order,
                    kernel_size=self.kernel_size,
                    pole_max=self.pole_max,
                    dropout=self.dropout_prob,
                )
                for _ in range(self.num_layers)
            ]
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1)
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)

            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)

            if module.bias is not None:
                module.bias.data.zero_()

        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, item_seq, item_seq_len, return_aux=False):
        item_emb = self.item_embedding(item_seq)  # [B, L, D]

        # Padding mask
        input_mask = (item_seq > 0).unsqueeze(-1).to(item_emb.dtype)  # [B, L, 1]

        item_emb = self.input_dropout(item_emb)
        item_emb = self.input_layer_norm(item_emb)
        item_emb = item_emb * input_mask

        short_emb = None
        long_emb = None

        for layer_idx, layer in enumerate(self.mixer_layers):
            is_last_layer = layer_idx == len(self.mixer_layers) - 1

            if return_aux and is_last_layer:
                item_emb, short_emb, long_emb = layer(
                    item_emb,
                    return_aux=True,
                )

                item_emb = item_emb * input_mask
                short_emb = short_emb * input_mask
                long_emb = long_emb * input_mask

            else:
                item_emb = layer(item_emb)
                item_emb = item_emb * input_mask

        seq_output = self.gather_indexes(item_emb, item_seq_len - 1)

        if return_aux:
            short_output = self.gather_indexes(short_emb, item_seq_len - 1)
            long_output = self.gather_indexes(long_emb, item_seq_len - 1)
            return seq_output, short_output, long_output

        return seq_output

    def target_guided_kernel_cl_loss(
        self,
        z_view,
        pos_items,
        neg_items=None,
        valid_mask=None,
    ):
        if valid_mask is not None:
            valid_mask = valid_mask.bool()

            if valid_mask.sum().item() == 0:
                return z_view.new_tensor(0.0)

            z_view = z_view[valid_mask]
            pos_items = pos_items[valid_mask]

            if neg_items is not None:
                neg_items = neg_items[valid_mask]

        if z_view.size(0) == 0:
            return z_view.new_tensor(0.0)

        # Normalize representation.
        z_view = F.normalize(z_view, dim=-1)

        if self.loss_type == "BPR" and neg_items is not None:
            pos_emb = self.item_embedding(pos_items).detach()
            neg_emb = self.item_embedding(neg_items).detach()

            pos_emb = F.normalize(pos_emb, dim=-1)
            neg_emb = F.normalize(neg_emb, dim=-1)

            pos_score = torch.sum(z_view * pos_emb, dim=-1) / self.cl_temperature
            neg_score = torch.sum(z_view * neg_emb, dim=-1) / self.cl_temperature

            loss = self.loss_fct(pos_score, neg_score)
            return loss

        else:
            item_emb = self.item_embedding.weight.detach()
            item_emb = F.normalize(item_emb, dim=-1)

            logits = torch.matmul(z_view, item_emb.transpose(0, 1))
            logits = logits / self.cl_temperature

            if logits.size(1) > 0:
                logits[:, 0] = -1e9

            loss = F.cross_entropy(logits, pos_items, label_smoothing=0.1)
            return loss

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]

        use_aux = self.cl_weight > 0

        if use_aux:
            seq_output, short_output, long_output = self.forward(
                item_seq,
                item_seq_len,
                return_aux=True,
            )
        else:
            seq_output = self.forward(item_seq, item_seq_len)

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]

            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)

            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)

            rec_loss = self.loss_fct(pos_score, neg_score)

        else:  # CE loss
            neg_items = None

            test_item_emb = self.item_embedding.weight
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            rec_loss = self.loss_fct(logits, pos_items)


        if use_aux:
            # FIR-only short-view auxiliary loss.
            short_cl_loss = self.target_guided_kernel_cl_loss(
                z_view=short_output,
                pos_items=pos_items,
                neg_items=neg_items,
            )

            # Pole-residue long-view auxiliary loss.

            long_valid_mask = item_seq_len > (self.fir_order + 1)

            long_cl_loss = self.target_guided_kernel_cl_loss(
                z_view=long_output,
                pos_items=pos_items,
                neg_items=neg_items,
                valid_mask=long_valid_mask,
            )

            aux_loss = 0.5 * short_cl_loss + 0.5 * long_cl_loss

            loss = rec_loss + self.cl_weight * aux_loss
            return loss

        return rec_loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]

        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)

        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)
        return scores

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]

        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.item_embedding.weight

        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))
        return scores


class RationalKernelLayer(nn.Module):

    def __init__(
        self,
        d_model,
        n_groups,
        n_poles,
        fir_order,
        kernel_size,
        pole_max,
        dropout,
    ):
        super().__init__()
        assert d_model % n_groups == 0, "d_model must be divisible by n_groups"

        self.d_model = d_model
        self.n_groups = n_groups
        self.group_dim = d_model // n_groups
        self.n_poles = n_poles
        self.fir_order = fir_order
        self.kernel_size = kernel_size
        self.pole_max = pole_max

        self.in_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Transfer-function parameters, shared per group
        self.pole_raw = nn.Parameter(torch.zeros(n_groups, n_poles))
        self.residue = nn.Parameter(0.01 * torch.randn(n_groups, n_poles))
        self.fir = nn.Parameter(torch.zeros(n_groups, fir_order + 1))

        with torch.no_grad():
            self.fir[:, 0] = 1.0

        self._init_poles()

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-12)

        self.aux_layer_norm = nn.LayerNorm(d_model, eps=1e-12)

        self.ffn = InertialMixer(
            d_model=d_model,
            hidden_rate=4,
            dropout=dropout,
        )

    def _init_poles(self):

        taus = torch.logspace(
            math.log10(2.0),
            math.log10(float(max(self.kernel_size, 2))),
            steps=self.n_poles,
        )

        p0 = torch.exp(-1.0 / taus)  # (0, 1)
        p0 = torch.clamp(p0, max=self.pole_max * 0.95)

        p0 = torch.clamp(p0 / self.pole_max, min=-0.999, max=0.999)
        raw0 = 0.5 * torch.log((1 + p0) / (1 - p0))

        with torch.no_grad():
            for g in range(self.n_groups):
                self.pole_raw[g].copy_(raw0)

    def build_kernel(self, device, dtype, return_parts=False):

        n = torch.arange(
            self.kernel_size,
            device=device,
            dtype=torch.long,
        )  # [K]

        poles = self.pole_max * torch.tanh(self.pole_raw)  # [G, P]
        poles = poles.to(dtype=dtype)

        residues = self.residue.to(dtype=dtype)  # [G, P]
        fir = self.fir.to(dtype=dtype)           # [G, M+1]

        # Long-memory pole-residue kernel
        pole_powers = torch.pow(
            poles.unsqueeze(-1),
            n.view(1, 1, -1),
        )  # [G, P, K]

        long_kernel = (
            residues.unsqueeze(-1) * pole_powers
        ).sum(dim=1)  # [G, K]

        # Short FIR kernel
        fir_kernel = torch.zeros(
            self.n_groups,
            self.kernel_size,
            device=device,
            dtype=dtype,
        )
        fir_kernel[:, : self.fir_order + 1] = fir

        full_kernel = long_kernel + fir_kernel

        if return_parts:
            return full_kernel, fir_kernel, long_kernel

        return full_kernel

    def causal_group_conv(self, x, kernel):

        B, L, D = x.shape
        x = x.transpose(1, 2)  # [B, D, L]

        weight = kernel.repeat_interleave(self.group_dim, dim=0).unsqueeze(1)
        weight = weight.flip(-1).contiguous()

        y = F.conv1d(
            x,
            weight,
            bias=None,
            stride=1,
            padding=self.kernel_size - 1,
            groups=D,
        )

        y = y[:, :, :L]
        y = y.transpose(1, 2)
        return y

    def output_block(self, hidden_states, residual):
        hidden_states = self.out_proj(hidden_states)
        hidden_states = self.layer_norm(self.dropout(hidden_states) + residual)
        hidden_states = self.ffn(hidden_states)
        return hidden_states

    def aux_output_block(self, hidden_states):
        hidden_states = self.out_proj(hidden_states)
        hidden_states = self.aux_layer_norm(hidden_states)
        return hidden_states

    def forward(self, input_tensor, return_aux=False):
        residual = input_tensor

        v = self.in_proj(input_tensor)
        g = torch.sigmoid(self.gate_proj(input_tensor))

        if return_aux:
            full_kernel, fir_kernel, long_kernel = self.build_kernel(
                device=input_tensor.device,
                dtype=input_tensor.dtype,
                return_parts=True,
            )

            full_states = self.causal_group_conv(v, full_kernel)
            short_states = self.causal_group_conv(v, fir_kernel)
            long_states = self.causal_group_conv(v, long_kernel)

            full_states = full_states * g
            short_states = short_states * g
            long_states = long_states * g

            full_states = self.output_block(full_states, residual)

            # Kernel-only auxiliary views
            short_states = self.aux_output_block(short_states)
            long_states = self.aux_output_block(long_states)

            return full_states, short_states, long_states

        kernel = self.build_kernel(
            device=input_tensor.device,
            dtype=input_tensor.dtype,
        )

        hidden_states = self.causal_group_conv(v, kernel)
        hidden_states = hidden_states * g
        hidden_states = self.output_block(hidden_states, residual)

        return hidden_states


class InertialMixer(nn.Module):
    def __init__(self, d_model, hidden_rate=4, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.x_k = nn.Parameter(torch.zeros(self.d_model))

        hidden_sz = int(hidden_rate * self.d_model)
        self.key = nn.Linear(self.d_model, hidden_sz, bias=True)
        self.value = nn.Linear(hidden_sz, self.d_model, bias=True)

        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def sequence_shift(self, x):
        xx = F.pad(x, (0, 0, 1, 0), mode="constant", value=0)
        return xx[:, :-1, :]

    def forward(self, input_tensor):
        delta = self.sequence_shift(input_tensor)
        x_processed = input_tensor.addcmul(delta, self.x_k)

        k = self.key(x_processed)
        k_activated = torch.square(torch.relu(k))
        kv = self.value(k_activated)

        hidden = self.dropout(kv)
        hidden = self.LayerNorm(hidden + input_tensor)

        return hidden