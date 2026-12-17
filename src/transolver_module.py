"""
PyTorch Lightning Module for Transolver++.
Wraps Model, CompoundLoss, optimizer, and scheduler.
"""

import lightning as L
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from omegaconf import DictConfig
import torchmetrics
from lightning.pytorch.utilities import rank_zero_info

from src.Transolver_plus import Model
from src.loss import CompoundLoss
from src.optimizer import get_optimizer
from src.scheduler import get_scheduler
from src.utils import get_loss_function, parse_components, match_pred_target_shapes, compute_drag, compute_drag_partial, plot_drag_scatter, save_metrics


class RelativeL2(torchmetrics.Metric):
    """||pred - target||_2 / ||target||_2, accumulated correctly across all batches."""

    higher_is_better = False

    def __init__(self):
        super().__init__()
        self.add_state("sum_sq_diff", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("sum_sq_targ", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        self.sum_sq_diff += torch.sum((preds - targets) ** 2)
        self.sum_sq_targ += torch.sum(targets ** 2)

    def compute(self) -> torch.Tensor:
        return torch.sqrt(self.sum_sq_diff) / (torch.sqrt(self.sum_sq_targ) + 1e-12)


class TransolverModule(L.LightningModule):
    """
    LightningModule for Transolver++.
    Handles forward pass, loss computation, logging, and optimizer/scheduler setup.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(logger=False)

        # Build model
        self.model = Model(
            space_dim=cfg.model.space_dim,
            n_layers=cfg.model.n_layers,
            n_hidden=cfg.model.n_hidden,
            dropout=cfg.model.dropout,
            n_head=cfg.model.n_head,
            act=cfg.model.act,
            mlp_ratio=cfg.model.mlp_ratio,
            fun_dim=cfg.model.fun_dim,
            out_dim=cfg.model.out_dim,
            slice_num=cfg.model.slice_num,
            tile_size=cfg.model.tile_size,
            gnn_dict=dict(cfg.model.gnn),
            use_distributed=cfg.model.use_distributed,
            predict_drag=cfg.model.get("predict_drag", False),
            drag_hidden=cfg.model.get("drag_hidden", 128),
            split_heads=cfg.model.get("split_heads", False),
            head_cp_dim=cfg.model.get("head_cp_dim", 1),
            head_hidden_dim=cfg.model.get("head_hidden_dim", 0),
            branch_blocks=cfg.model.get("branch_blocks", 0),
            cond_dim=cfg.model.get("cond_dim", 0),
        )

        # Drag-prediction branch config
        self._predict_drag = cfg.model.get("predict_drag", False)
        self._drag_weight = cfg.loss.get("drag_weight", 0.0)
        self._field_weight = cfg.loss.get("field_weight", 1.0)

        # Build loss
        loss_func_type = get_loss_function(cfg.loss.type, cfg.loss.reduction)
        components = parse_components(cfg.loss.components)
        self.loss_func = CompoundLoss(
            loss_func_type,
            components=components,
            normalize_weights=cfg.loss.normalize_w,
        )

        # Needed to compute steps_per_epoch for OneCycleLR
        self._steps_per_epoch: int | None = None

        # transform is auto-wired from trainer.datamodule in on_fit_start / on_test_start
        self.transform = None

        # Standardization stats — saved with the checkpoint so inference
        # does not need access to the training data.
        self._stats: dict | None = None

        # Per-field test metrics — TorchMetrics aggregates correctly over the full epoch
        self._field_names = list(
            cfg.evaluation.get("field_keys_eval", ["pressure", "shear_x", "shear_y", "shear_z"])
        )
        self.test_metrics = nn.ModuleDict(
            {
                name: torchmetrics.MetricCollection(
                    {
                        "rmse": torchmetrics.MeanSquaredError(squared=False),
                        "mae": torchmetrics.MeanAbsoluteError(),
                        "rel_l2": RelativeL2(),
                    },
                    prefix=f"test/{name}_",
                )
                for name in self._field_names
            }
        )

        # Drag-coefficient regression metrics (vs the reference CFD Cd label),
        # aggregated by TorchMetrics over the whole test epoch (handles
        # distributed reduction automatically).  Two collections make the
        # residual head's contribution measurable:
        #   - drag_baseline: physics-integrated Cd alone (the residual baseline)
        #   - drag_pred:     integrated Cd + head residual (the final prediction)
        def _make_drag_metrics(prefix):
            return torchmetrics.MetricCollection(
                {
                    "rmse": torchmetrics.MeanSquaredError(squared=False),
                    "mae": torchmetrics.MeanAbsoluteError(),
                    "rel_l2": RelativeL2(),
                    "r2": torchmetrics.R2Score(),
                },
                prefix=prefix,
            )

        self.test_drag_baseline_metrics = _make_drag_metrics("test/drag_baseline_")
        self.test_drag_pred_metrics = _make_drag_metrics("test/drag_pred_")

        # Drag accumulation (custom multi-step computation)
        self._test_drag_preds: list = []
        self._test_drag_targets: list = []
        # Partial (unnormalized) drag integrals — used in sequence-parallel mode
        self._test_drag_partial_pred: list = []
        self._test_drag_partial_targ: list = []
        # Whether any drag-labelled sample was seen this test epoch (gates metrics)
        self._drag_seen: bool = False
        # Physical-space Cd values kept only for the scatter plots
        self._test_drag_baseline_preds: list = []
        self._test_drag_pred_preds: list = []
        self._test_drag_label_phys: list = []
        # Reference Cd label (physical) collected for EVERY drag-labelled sample,
        # independent of the drag-head branch — powers the integrated-vs-label plot.
        self._test_drag_label_all: list = []

    # ------------------------------------------------------------------
    # Sequence-parallel helpers
    # ------------------------------------------------------------------

    @property
    def _seq_parallel(self) -> bool:
        """True when sequence parallelism is enabled and we actually have >1 rank."""
        return (
            self.cfg.training.get("sequence_parallel", False)
            and self.trainer is not None
            and self.trainer.world_size > 1
        )

    def _shard_nodes(self, tensor_batch):
        """Shard nodes across ranks for sequence parallelism.

        Returns (start, end, shard_size). ``shard_size`` is the padded,
        per-rank slice length (ceil(N/P)); the last rank's actual slice
        (end - start) may be shorter. Callers that only need the slice can
        ignore the third value.
        """
        N = tensor_batch.shape[0]
        P = self.trainer.world_size
        rank = self.trainer.global_rank

        shard_size = (N + P - 1) // P  # ceiling division
        start = rank * shard_size
        end = min(start + shard_size, N)
        return start, end, shard_size

    # ------------------------------------------------------------------
    # Auto-wire transform from datamodule
    # ------------------------------------------------------------------

    def _wire_transform(self):
        """Grab transform from trainer.datamodule, or rebuild from saved stats."""
        if self.transform is not None:
            return

        # Try to get transform from an attached datamodule
        if self.trainer is not None and self.trainer.datamodule is not None:
            self.transform = self.trainer.datamodule.transform
            # Persist stats so they're saved with the checkpoint
            if self.transform is not None and self._stats is None:
                self._stats = self.transform.stats
            return

        # Reconstruct from stats saved in the checkpoint
        if self._stats is not None:
            from src.pyg_dataset import PrecomputedStandardize
            self.transform = PrecomputedStandardize(stats=self._stats)

    def on_fit_start(self):
        self._wire_transform()

    def on_test_start(self):
        self._wire_transform()

    def on_predict_start(self):
        self._wire_transform()

    def _cd_to_physical(self, cd_std):
        """Inverse-standardize a drag-coefficient tensor back to physical units.

        Falls back to the input unchanged when ``cd`` was never standardized
        (e.g. checkpoints/stats produced before ``cd`` was added to stand_vars).
        """
        stats = getattr(self.transform, "stats", None) if self.transform is not None else None
        if stats is not None and "cd" in stats:
            return self.transform.inverse(cd_std, "cd")
        return cd_std

    def _cd_to_std(self, cd_phys):
        """Forward-standardize a physical drag coefficient into model space.

        Inverse of :meth:`_cd_to_physical`; identity when ``cd`` was never
        standardized.
        """
        stats = getattr(self.transform, "stats", None) if self.transform is not None else None
        if stats is not None and "cd" in stats:
            mean = stats["cd"]["mean"].to(cd_phys.device)
            std = stats["cd"]["std"].to(cd_phys.device)
            return (cd_phys - mean) / (std + 1e-8)
        return cd_phys

    def _integrated_cd_std(self, pred_fields, batch, sharded=None):
        """Physics-integrated Cd (standardized) used as the residual baseline.

        Integrates the predicted surface fields (pressure + shear) over the mesh
        to obtain a drag coefficient -- the same estimator as the post-hoc
        ``compute_drag`` -- then standardizes it so the drag head's residual can
        be added on top (``Cd_pred = integrated_Cd + residual``).  The integral
        is a non-differentiable constant, so the head receives all the gradient
        and learns only a correction.

        Sequence-parallel aware: by default each rank integrates its own node
        shard and the partial integrals are summed across ranks.  Pass
        ``sharded=False`` when ``pred_fields`` already spans the full mesh
        (e.g. in ``predict_step`` after the shards have been gathered).
        """
        if sharded is None:
            sharded = self._seq_parallel

        REFERENCE_AREA = 2.17
        area = getattr(batch, "area", None)
        if area is None or not hasattr(batch, "x"):
            # No geometry to integrate over -- fall back to a zero baseline so
            # the head regresses the (standardized) cd directly.
            return pred_fields.new_zeros(1)

        if self.transform is not None:
            pred_phys = self.transform.inverse(pred_fields.detach(), "y")
        else:
            pred_phys = pred_fields.detach()

        if sharded:
            start, end, _ = self._shard_nodes(batch.x)
            normals = batch.x[start:end]
            areas = area[start:end]
        else:
            normals = batch.x
            areas = area

        local_dfc = compute_drag_partial(pred_phys, normals, areas)  # python float
        dfc = pred_phys.new_tensor([float(local_dfc)])  # [1]
        if sharded:
            dfc = self.all_gather(dfc).sum().view(1)  # sum partial integrals across ranks
        cd_phys = dfc / REFERENCE_AREA  # [1], physical units
        return self._cd_to_std(cd_phys)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch):
        x = batch.x
        pos = batch.pos
        edge_index = getattr(batch, 'edge_index', None)
        # Standardized per-sample bbox scale (see data.scale); None when the
        # model/stats profile doesn't provide it (cond_embedding is then also None).
        # disable_condition forces None even when batch.scale exists, for ablating
        # a trained cond_embedding without retraining (weights stay loaded, just unused).
        if self.cfg.model.get("disable_condition", False):
            condition = None
        else:
            condition = getattr(batch, "scale", None)
        return self.model((x, pos, condition, edge_index))

    # ------------------------------------------------------------------
    # Shared step
    # ------------------------------------------------------------------

    def _shared_step(self, batch):

        predictions = self(batch)
        drag_pred = None
        if isinstance(predictions, tuple):
            predictions, drag_pred = predictions
        if predictions.dim() == 3:
            predictions = predictions.squeeze(0)    # [N, out_dim]

        # Per-sample label availability (batch size is always 1, so a single
        # flag governs the whole batch).  Defaults preserve legacy behaviour
        # when the flags are absent (field present, drag absent).
        has_field = bool(getattr(batch, "has_field", None).any()) \
            if getattr(batch, "has_field", None) is not None else (batch.y is not None)
        has_drag = bool(getattr(batch, "has_drag", None).any()) \
            if getattr(batch, "has_drag", None) is not None else False

        # Surface-field loss — gated on label availability
        field_loss = predictions.new_zeros(())
        if has_field and batch.y is not None:
            targets = batch.y.to(predictions.device)
            if predictions.dtype.is_floating_point and not targets.dtype.is_floating_point:
                targets = targets.float()

            if self._seq_parallel:
                start, end, _ = self._shard_nodes(batch.x)
                targets = targets[start:end]

            predictions, targets = match_pred_target_shapes(predictions, targets)
            field_loss = self.loss_func(predictions, targets)

        # Auxiliary drag-coefficient regression loss — gated on label availability
        drag_loss = predictions.new_zeros(())
        if (self._predict_drag and drag_pred is not None and has_drag
                and getattr(batch, "cd", None) is not None):
            drag_target = batch.cd.to(drag_pred.device).float().view(-1)
            # Residual drag head: the head predicts a correction to the physics-
            # integrated Cd baseline, so Cd_pred = integrated_Cd + residual.  The
            # integral is a non-differentiable constant (gradients flow only
            # through the head), anchoring the head at an already-strong estimate
            # instead of regressing Cd from scratch on tiny data.
            cd_base_std = self._integrated_cd_std(predictions, batch).to(drag_pred.device).view(-1)
            cd_pred_std = cd_base_std + drag_pred.view(-1)
            drag_loss = nn.functional.mse_loss(cd_pred_std, drag_target)

        total_loss = self._field_weight * field_loss + self._drag_weight * drag_loss
        return total_loss, field_loss, drag_loss
        

    # ------------------------------------------------------------------
    # Training / Validation / Test
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        loss, field_loss, drag_loss = self._shared_step(batch)
        # self.log("train/loss_step", loss, on_step=True, on_epoch=False, prog_bar=False, batch_size=batch.num_graphs)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch.num_graphs)
        if self._predict_drag:
            self.log("train/field_loss", field_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=batch.num_graphs)
            self.log("train/drag_loss", drag_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=batch.num_graphs)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, field_loss, drag_loss = self._shared_step(batch)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch.num_graphs)
        if self._predict_drag:
            self.log("val/field_loss", field_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=batch.num_graphs)
            self.log("val/drag_loss", drag_loss, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=batch.num_graphs)
        return loss

    def test_step(self, batch, batch_idx):

        predictions = self(batch)
        drag_head_pred = None
        if isinstance(predictions, tuple):
            predictions, drag_head_pred = predictions
        if predictions.dim() == 3:
            predictions = predictions.squeeze(0)    # [N, out_dim]
        
        targets = batch.y.to(predictions.device)
        if predictions.dtype.is_floating_point and not targets.dtype.is_floating_point:
            targets = targets.float()
        
        if self._seq_parallel:
            start, end, _ = self._shard_nodes(batch.x)
            targets = targets[start:end]
            area_s = batch.area[start:end] if hasattr(batch, "area") and batch.area is not None else None
            normals_s = batch.x[start:end] if hasattr(batch, "x") else None
        else:
            area_s = batch.area if hasattr(batch, "area") and batch.area is not None else None
            normals_s = batch.x if hasattr(batch, "x") else None    

        predictions, targets = match_pred_target_shapes(predictions, targets)

        # 3. calculate local shard loss
        loss = self.loss_func(predictions, targets)
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch.num_graphs)

        # 4. inverse transform to physical space for metric calculation
        if self.transform is not None:
            pred_phys = self.transform.inverse(predictions.detach(), "y")
            targ_phys = self.transform.inverse(targets.detach(), "y")
        else:
            pred_phys = predictions.detach()
            targ_phys = targets.detach()
        
        # 5. update per-field metrics with physical predictions and targets
        for i, name in enumerate(self._field_names):
            if pred_phys.dim() > 1 and i < pred_phys.shape[-1]:
                self.test_metrics[name].update(pred_phys[:, i], targ_phys[:, i])
        
        # 6. accumulate drag predictions and targets for final epoch metrics
        if self._seq_parallel:
            if area_s is not None and normals_s is not None:
                self._test_drag_partial_pred.append(
                    compute_drag_partial(pred_phys, normals_s, area_s)
                )
                self._test_drag_partial_targ.append(
                    compute_drag_partial(targ_phys, normals_s, area_s)
                )
        else:
            if area_s is not None and normals_s is not None:
                drag_pred = compute_drag(pred_phys, normals_s, area_s)["cd"]
                drag_targ = compute_drag(targ_phys, normals_s, area_s)["cd"]
                self._test_drag_preds.append(drag_pred)
                self._test_drag_targets.append(drag_targ)

        # 6b. Accumulate the reference Cd label (physical) for the
        #     integrated-from-predicted-fields vs label scatter. Only collected
        #     when predict_drag is OFF; with the head on, the drag-head branch
        #     already emits the equivalent baseline-vs-label plot, so skipping
        #     here avoids a duplicate.
        if not self._predict_drag and getattr(batch, "cd", None) is not None:
            cd_label_phys = self._cd_to_physical(
                batch.cd.to(pred_phys.device).float().detach()
            ).view(-1)
            self._test_drag_label_all.extend(cd_label_phys.cpu().tolist())

        # 7. drag-head branch (if active): log its loss and update the drag-head
        #    TorchMetrics collection with the physical-space prediction vs the
        #    reference cd target.
        has_drag = bool(getattr(batch, "has_drag", None).any()) \
            if getattr(batch, "has_drag", None) is not None else False
        if (self._predict_drag and drag_head_pred is not None and has_drag
                and getattr(batch, "cd", None) is not None):
            cd_target_std = batch.cd.to(predictions.device).float().view(-1)
            # Residual head: Cd_pred = physics-integrated baseline + head residual.
            cd_base_std = self._integrated_cd_std(predictions, batch).to(predictions.device).view(-1)
            cd_pred_std = cd_base_std + drag_head_pred.view(-1)
            drag_pred_loss = torch.nn.functional.mse_loss(cd_pred_std, cd_target_std)
            self.log("test/drag_pred_loss", drag_pred_loss, on_step=False,
                     on_epoch=True, prog_bar=False, sync_dist=True,
                     batch_size=batch.num_graphs)

            # Physical-space Cd for the label-referenced metrics:
            #   baseline = integrated only, pred = integrated + residual.
            cd_base_phys = self._cd_to_physical(cd_base_std.detach()).view(-1)
            cd_pred_phys = self._cd_to_physical(cd_pred_std.detach()).view(-1)
            cd_targ_phys = self._cd_to_physical(cd_target_std.detach()).view(-1)
            self.test_drag_baseline_metrics.update(cd_base_phys, cd_targ_phys)
            self.test_drag_pred_metrics.update(cd_pred_phys, cd_targ_phys)
            self._drag_seen = True
            # Keep the raw physical values for the end-of-epoch scatter plots.
            self._test_drag_baseline_preds.extend(cd_base_phys.cpu().tolist())
            self._test_drag_pred_preds.extend(cd_pred_phys.cpu().tolist())
            self._test_drag_label_phys.extend(cd_targ_phys.cpu().tolist())

        return loss

    # ------------------------------------------------------------------
    # Predict (used by trainer.predict())
    # ------------------------------------------------------------------

    def predict_step(self, batch, batch_idx):
         # Full mesh size, before the model shards nodes across ranks.
        rank_zero_info(f"  Mesh points: {batch.x.shape[0]:,}")
        
        predictions = self(batch)
        drag_head_pred = None
        if isinstance(predictions, tuple):
            predictions, drag_head_pred = predictions
        if predictions.dim() == 3:
            predictions = predictions.squeeze(0)

        # In sequence-parallel mode the model returns only this rank's node
        # shard. Gather all shards so every rank holds the full prediction,
        # aligned with the (un-sharded) positions/normals/areas/targets.
        if self._seq_parallel:
            _, _, shard_size = self._shard_nodes(batch.x)
            N = batch.x.shape[0]
            P = self.trainer.world_size

            # Pad local shard to shard_size so all ranks send equal-sized tensors.
            pad = shard_size - predictions.shape[0]
            if pad > 0:
                predictions = torch.cat(
                    [predictions, predictions.new_zeros(pad, predictions.shape[-1])],
                    dim=0,
                )

            # all_gather collates by rank index → reshape rebuilds original order.
            gathered = self.all_gather(predictions)          # [P, shard_size, C]
            predictions = gathered.reshape(P * shard_size, -1)[:N]

        # Inverse-transform predictions to physical space
        if self.transform is not None:
            pred_phys = self.transform.inverse(predictions.detach(), "y")
            pos_phys = self.transform.inverse(batch.pos.detach(), "pos")
        else:
            pred_phys = predictions.detach()
            pos_phys = batch.pos.detach()

        result = {
            "predictions": pred_phys.cpu(),
            "positions": pos_phys.cpu(),
            "normals": batch.x.detach().cpu(),
            "areas": batch.area.detach().cpu() if hasattr(batch, "area") and batch.area is not None else None,
        }

        # Targets may not exist (raw mesh inference)
        if hasattr(batch, "y") and batch.y is not None:
            targets = batch.y.to(predictions.device)
            if self.transform is not None:
                targ_phys = self.transform.inverse(targets.detach(), "y")
            else:
                targ_phys = targets.detach()
            result["targets"] = targ_phys.cpu()
        else:
            result["targets"] = None

        # Drag-head prediction (physical cd) when the regression branch is active.
        # Residual head: add the head correction to the physics-integrated
        # baseline.  Predictions are already gathered to the full mesh here, so
        # the integral runs on the full fields (sharded=False).
        if self._predict_drag and drag_head_pred is not None:
            cd_base_std = self._integrated_cd_std(predictions, batch, sharded=False).to(predictions.device).view(-1)
            cd_pred_std = cd_base_std + drag_head_pred.detach().view(-1)
            cd_head_phys = self._cd_to_physical(cd_pred_std).view(-1)
            result["drag_head"] = cd_head_phys.cpu()
        else:
            result["drag_head"] = None

        # Reference drag coefficient (physical units) when the sample carries one.
        if getattr(batch, "cd", None) is not None:
            cd_targ_phys = self._cd_to_physical(
                batch.cd.to(predictions.device).float().detach()
            ).view(-1)
            result["cd_target"] = cd_targ_phys.cpu()
        else:
            result["cd_target"] = None

        return result

    def on_test_epoch_start(self):
        for m in self.test_metrics.values():
            m.reset()
        self.test_drag_baseline_metrics.reset()
        self.test_drag_pred_metrics.reset()
        self._drag_seen = False
        self._test_drag_preds.clear()
        self._test_drag_targets.clear()
        self._test_drag_partial_pred.clear()
        self._test_drag_partial_targ.clear()
        self._test_drag_baseline_preds.clear()
        self._test_drag_pred_preds.clear()
        self._test_drag_label_phys.clear()
        self._test_drag_label_all.clear()

    def on_test_epoch_end(self):
        # Compute and log per-field metrics from TorchMetrics state
        # (TorchMetrics handles distributed reduction automatically)
        metrics_summary: dict = {}
        for name, collection in self.test_metrics.items():
            results = collection.compute()
            self.log_dict(results, prog_bar=False)
            metrics_summary.update({k: float(v) for k, v in results.items()})
            collection.reset()

        # ---- Drag metrics ----
        REFERENCE_AREA = 2.17
        eps = 1e-12

        if self._seq_parallel and self._test_drag_partial_pred:
            # Each rank has partial (unnormalized) drag integrals; sum across ranks.
            # All ranks see the same N_test samples (use_distributed_sampler=False),
            # so tensor lengths are equal — no padding needed.
            partial_pred = torch.tensor(self._test_drag_partial_pred, dtype=torch.float64, device=self.device)
            partial_targ = torch.tensor(self._test_drag_partial_targ, dtype=torch.float64, device=self.device)

            all_partial_pred = self.all_gather(partial_pred)   # [world_size, N_test]
            all_partial_targ = self.all_gather(partial_targ)

            # Sum partial integrals across ranks → total DFC per car
            total_dfc_pred = all_partial_pred.sum(dim=0)       # [N_test]
            total_dfc_targ = all_partial_targ.sum(dim=0)

            pred_cds = (total_dfc_pred / REFERENCE_AREA).cpu().numpy().astype(np.float64)
            targ_cds = (total_dfc_targ / REFERENCE_AREA).cpu().numpy().astype(np.float64)

        elif self._test_drag_preds:
            pred_cds = np.asarray(self._test_drag_preds, dtype=np.float64)
            targ_cds = np.asarray(self._test_drag_targets, dtype=np.float64)
        else:
            # No drag data this epoch — still persist the per-field metrics.
            if self.trainer.is_global_zero:
                self._save_test_metrics(metrics_summary)
            return

        rel_l2_drag = float(
            np.linalg.norm(pred_cds - targ_cds) / (np.linalg.norm(targ_cds) + eps)
        )
        ss_res = np.sum((pred_cds - targ_cds) ** 2)
        ss_tot = np.sum((targ_cds - np.mean(targ_cds)) ** 2)
        r2_drag = float(1.0 - (ss_res / (ss_tot + eps)))

        self.log_dict(
            {
                "test/drag_integrated_rel_l2": rel_l2_drag,
                "test/drag_integrated_r2": r2_drag,
            },
            prog_bar=True,
        )
        metrics_summary["test/drag_integrated_rel_l2"] = rel_l2_drag
        metrics_summary["test/drag_integrated_r2"] = r2_drag

        if self.trainer.is_global_zero:
            print("\nDrag prediction (integrated from surface fields):")
            print(f"  L2 relative error drag = {rel_l2_drag:.4f}")
            print(f"  R2 drag                = {r2_drag:.4f}")

            # Per-sample drag values: integrated-from-predicted-fields,
            # integrated-from-ground-truth-fields, and the reference Cd label
            # (from whichever label accumulator is populated for the mode).
            label_vals = np.asarray(
                self._test_drag_label_all or self._test_drag_label_phys, dtype=np.float64
            )
            have_labels = label_vals.size == pred_cds.size
            print("\nPer-sample drag (index | integrated pred | integrated target | label):")
            for i in range(pred_cds.size):
                lab = f"{label_vals[i]:.6f}" if have_labels else "n/a"
                print(f"  [{i:2d}]  pred={pred_cds[i]:.6f}   target={targ_cds[i]:.6f}   label={lab}")

            output_dir = Path(
                self.cfg.evaluation.get("output_dir", "outputs/evaluation")
            )
            plot_drag_scatter(
                pred_cds,
                targ_cds,
                out_path=output_dir / "drag_integrated_scatter.png",
                title="Drag coefficient (integrated from fields): predicted vs target",
            )

            # Integrated-from-predicted-fields drag vs the reference Cd LABEL.
            # Emitted only when predict_drag is OFF; with the head on, the
            # drag-head branch already produces the equivalent baseline-vs-label
            # plot (drag_baseline_scatter.png), so we skip it here to avoid a
            # duplicate.
            labels = np.asarray(self._test_drag_label_all, dtype=np.float64)
            if not self._predict_drag and labels.size == pred_cds.size and labels.size > 0:
                rel_l2_lab = float(
                    np.linalg.norm(pred_cds - labels) / (np.linalg.norm(labels) + eps)
                )
                ss_res_lab = np.sum((pred_cds - labels) ** 2)
                ss_tot_lab = np.sum((labels - np.mean(labels)) ** 2)
                r2_lab = float(1.0 - (ss_res_lab / (ss_tot_lab + eps)))
                metrics_summary["test/drag_integrated_vs_label_rel_l2"] = rel_l2_lab
                metrics_summary["test/drag_integrated_vs_label_r2"] = r2_lab
                print("\nDrag (integrated from predicted fields) vs reference Cd label:")
                print(f"  L2 relative error drag = {rel_l2_lab:.4f}")
                print(f"  R2 drag                = {r2_lab:.4f}")
                plot_drag_scatter(
                    pred_cds,
                    labels,
                    out_path=output_dir / "drag_integrated_vs_label_scatter.png",
                    title="Drag coefficient (integrated from predicted fields) vs reference Cd label",
                )

        # ---- Residual drag-head metrics (vs the reference CFD Cd label) ----
        # Report the physics-integrated baseline and the residual-corrected
        # prediction side by side so the head's contribution is measurable.
        # TorchMetrics aggregates over the whole epoch and reduces across ranks.
        if self._predict_drag and getattr(self, "_drag_seen", False):
            base_results = self.test_drag_baseline_metrics.compute()
            pred_results = self.test_drag_pred_metrics.compute()
            self.log_dict(base_results, prog_bar=False)
            self.log_dict(pred_results, prog_bar=True)
            metrics_summary.update({k: float(v) for k, v in base_results.items()})
            metrics_summary.update({k: float(v) for k, v in pred_results.items()})

            if self.trainer.is_global_zero:
                print("\nDrag prediction vs reference Cd  (physics-integrated baseline):")
                print(f"  RMSE                   = {float(base_results['test/drag_baseline_rmse']):.6f}")
                print(f"  MAE                    = {float(base_results['test/drag_baseline_mae']):.6f}")
                print(f"  L2 relative error drag = {float(base_results['test/drag_baseline_rel_l2']):.4f}")
                print(f"  R2 drag                = {float(base_results['test/drag_baseline_r2']):.4f}")

                print("\nDrag prediction vs reference Cd  (baseline + residual head):")
                print(f"  RMSE                   = {float(pred_results['test/drag_pred_rmse']):.6f}")
                print(f"  MAE                    = {float(pred_results['test/drag_pred_mae']):.6f}")
                print(f"  L2 relative error drag = {float(pred_results['test/drag_pred_rel_l2']):.4f}")
                print(f"  R2 drag                = {float(pred_results['test/drag_pred_r2']):.4f}")

                output_dir = Path(
                    self.cfg.evaluation.get("output_dir", "outputs/evaluation")
                )
                label = np.asarray(self._test_drag_label_phys, dtype=np.float64)
                if self._test_drag_baseline_preds:
                    plot_drag_scatter(
                        np.asarray(self._test_drag_baseline_preds, dtype=np.float64),
                        label,
                        out_path=output_dir / "drag_baseline_scatter.png",
                        title="Drag coefficient (physics-integrated baseline) vs reference Cd",
                    )
                if self._test_drag_pred_preds:
                    plot_drag_scatter(
                        np.asarray(self._test_drag_pred_preds, dtype=np.float64),
                        label,
                        out_path=output_dir / "drag_pred_scatter.png",
                        title="Drag coefficient (baseline + residual head) vs reference Cd",
                    )

            self.test_drag_baseline_metrics.reset()
            self.test_drag_pred_metrics.reset()

        # Persist all accumulated test metrics alongside the drag plots.
        if self.trainer.is_global_zero:
            self._save_test_metrics(metrics_summary)

    def _save_test_metrics(self, metrics_summary: dict):
        """Write the collected test metrics to the plots' output directory."""
        if not metrics_summary:
            return
        output_dir = Path(
            self.cfg.evaluation.get("output_dir", "outputs/evaluation")
        )
        out_path = save_metrics(metrics_summary, output_dir / "test_metrics.json")
        print(f"\n📄 Test metrics saved to: {out_path}")

    # ------------------------------------------------------------------
    # Checkpoint: persist standardization stats
    # ------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint):
        checkpoint["standardization_stats"] = self._stats

    def on_load_checkpoint(self, checkpoint):
        self._stats = checkpoint.get("standardization_stats", None)

    def load_pretrained(self, ckpt_path):
        """Initialize ``self.model`` from a checkpoint without requiring an exact match.

        Loads only the inner ``model.*`` weights (``strict=False``), so a fresh
        drag head that is absent from a field-only checkpoint keeps its random
        init and is reported back as a missing key.  The checkpoint's
        standardization stats are reused when present so the fine-tuned model can
        still inverse-transform at test/inference time.

        Returns:
            (missing, unexpected): lists of state-dict keys, for the caller to log.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)

        # Keep only the inner network weights, stripping the Lightning "model." prefix.
        model_state = {
            k[len("model."):]: v for k, v in state.items() if k.startswith("model.")
        }
        if not model_state:
            raise RuntimeError(
                f"No 'model.*' weights found in {ckpt_path}; cannot initialize from it."
            )

        # Warm-start a fresh head_cp/head_wss split from a legacy checkpoint's unified
        # mlp2 weights (only possible when the heads are plain Linear, i.e. head_hidden_dim=0).
        last_idx = len(self.model.blocks) - 1
        last_block = self.model.blocks[last_idx]
        w_key, b_key = f"blocks.{last_idx}.mlp2.weight", f"blocks.{last_idx}.mlp2.bias"
        if (
            getattr(last_block, "split_heads", False)
            and w_key in model_state
            and f"blocks.{last_idx}.head_cp.weight" not in model_state
        ):
            if isinstance(last_block.head_cp, nn.Linear):
                cp_dim = last_block.head_cp.out_features
                model_state[f"blocks.{last_idx}.head_cp.weight"] = model_state[w_key][:cp_dim]
                model_state[f"blocks.{last_idx}.head_cp.bias"] = model_state[b_key][:cp_dim]
                model_state[f"blocks.{last_idx}.head_wss.weight"] = model_state[w_key][cp_dim:]
                model_state[f"blocks.{last_idx}.head_wss.bias"] = model_state[b_key][cp_dim:]
                rank_zero_info(f"  [load_pretrained] split legacy '{w_key}' into head_cp/head_wss")
            else:
                rank_zero_info(f"  [load_pretrained] head_hidden_dim>0: head_cp/head_wss cannot inherit '{w_key}', using random init")
            del model_state[w_key], model_state[b_key]

        # Warm-start blocks_cp/blocks_wss from a legacy single-trunk checkpoint: both
        # branches start as identical copies of the pretrained trunk-tail block(s)
        # and diverge during finetuning via their own field-specific gradients.
        # Only the final branch block's mlp2 needs channel-slicing (its output dim
        # depends on out_dim); ln_1/Attn/ln_2/mlp[/ln_3] copy straight across.
        branch_blocks = getattr(self.model, "branch_blocks", 0)
        if branch_blocks > 0 and "blocks_cp.0.ln_1.weight" not in model_state:
            total_layers = len(self.model.blocks) + branch_blocks
            first_branch_idx = total_layers - branch_blocks
            cp_dim = self.model.blocks_cp[-1].mlp2.out_features
            for branch_name in ("blocks_cp", "blocks_wss"):
                for j in range(branch_blocks):
                    src_prefix = f"blocks.{first_branch_idx + j}."
                    dst_prefix = f"{branch_name}.{j}."
                    is_last = j == branch_blocks - 1
                    sub_prefixes = ["ln_1.", "Attn.", "ln_2.", "mlp."] + (["ln_3."] if is_last else [])
                    for sub in sub_prefixes:
                        for k in list(model_state.keys()):
                            if k.startswith(src_prefix + sub):
                                model_state[dst_prefix + k[len(src_prefix):]] = model_state[k].clone()
                    if is_last:
                        w_key, b_key = src_prefix + "mlp2.weight", src_prefix + "mlp2.bias"
                        if w_key in model_state:
                            sl = slice(None, cp_dim) if branch_name == "blocks_cp" else slice(cp_dim, None)
                            model_state[dst_prefix + "mlp2.weight"] = model_state[w_key][sl].clone()
                            model_state[dst_prefix + "mlp2.bias"] = model_state[b_key][sl].clone()
            # Drop the now-remapped trunk-tail keys; self.model.blocks no longer has them.
            for j in range(branch_blocks):
                for k in list(model_state.keys()):
                    if k.startswith(f"blocks.{first_branch_idx + j}."):
                        del model_state[k]
            rank_zero_info(
                f"  [load_pretrained] duplicated legacy blocks[{first_branch_idx}:{total_layers}] "
                f"into blocks_cp/blocks_wss ({branch_blocks} blocks each)"
            )

        missing, unexpected = self.model.load_state_dict(model_state, strict=False)

        if ckpt.get("standardization_stats") is not None:
            self._stats = ckpt["standardization_stats"]

        return list(missing), list(unexpected)


    # ------------------------------------------------------------------
    # Optimizer + Scheduler
    # ------------------------------------------------------------------

    def _split_param_groups(self):
        """Partition model parameters into (backbone, last_mlp, drag_head).

        backbone  = ``preprocess`` + ``placeholder`` + every transformer block
                    NOT included in the trailing "unfrozen" span (see below).
        last_mlp  = the trailing span of transformer blocks that adapt during
                    domain transfer. Controlled by ``optimizer.n_unfrozen_blocks``
                    (falls back to ``optimizer.unfreeze_last_attn``: 1 if true,
                    else 0):
                      * 0 (legacy default) : only the LAST block's field-decoding
                        sub-network -- ``ln_2``+``mlp`` (FFN) + ``ln_3``+``mlp2``
                        (final projection, or ``head_cp``/``head_wss`` when
                        ``model.split_heads=true``). Its own ``ln_1``/``Attn`` stays frozen.
                      * N >= 1 : the last N blocks are trained IN FULL (each
                        block's ``ln_1``+``Attn``+``ln_2``+``mlp``, plus the true
                        last block's ``ln_3``+``mlp2``). N=1 matches the old
                        ``unfreeze_last_attn=true`` (whole last block trainable).
                    When ``model.branch_blocks>0``, ``blocks_cp``/``blocks_wss``
                    (the duplicated per-field branches) are ALWAYS included here
                    regardless of N; N then controls how many additional trailing
                    *shared-trunk* blocks (``self.model.blocks``) also unfreeze.
        drag_head = only the ``drag_head`` MLP (empty when predict_drag=False).

        This split matches the fine-tuning regimes:
          * drag-only     : freeze ``backbone`` + ``last_mlp``, train ``drag_head`` only.
          * backbone-only : freeze ``backbone``, train ``last_mlp`` (+ ``drag_head`` if present).
          * both          : tiny LR for ``backbone``+``last_mlp``, normal LR for ``drag_head``.
          * field-only    : ``drag_head`` is absent, nothing frozen — ``backbone`` trains at
                            ``field_lr`` (meant to be tiny, a "soft" full unfreeze) and
                            ``last_mlp`` trains at its own (typically larger) ``last_mlp_lr``.

        Returns three lists of ``(name, param)`` tuples.
        """
        n_layers = len(self.model.blocks)  # shared-trunk length (== full depth when branch_blocks=0)
        last_idx = n_layers - 1
        branch_blocks = getattr(self.model, "branch_blocks", 0)

        n_unfrozen_blocks = self.cfg.optimizer.get("n_unfrozen_blocks", None)
        if n_unfrozen_blocks is None:
            n_unfrozen_blocks = 1 if self.cfg.optimizer.get("unfreeze_last_attn", False) else 0
        n_unfrozen_blocks = max(0, min(int(n_unfrozen_blocks), n_layers))
        self._n_unfrozen_blocks = n_unfrozen_blocks  # stashed for optimizer log line

        if branch_blocks > 0:
            # The duplicated branches are always trainable; N additionally
            # unfreezes the last N shared-trunk blocks feeding into them.
            last_mlp_prefixes = ("blocks_cp.", "blocks_wss.")
            if n_unfrozen_blocks > 0:
                first_unfrozen_idx = n_layers - n_unfrozen_blocks
                last_mlp_prefixes = last_mlp_prefixes + tuple(
                    f"blocks.{i}." for i in range(first_unfrozen_idx, n_layers)
                )
        elif n_unfrozen_blocks > 0:
            first_unfrozen_idx = n_layers - n_unfrozen_blocks
            last_mlp_prefixes = tuple(
                f"blocks.{i}." for i in range(first_unfrozen_idx, n_layers)
            )
        else:
            # Legacy default: only the last block's decode sub-network (no Attn).
            last_mlp_prefixes = (
                f"blocks.{last_idx}.ln_2.",
                f"blocks.{last_idx}.mlp.",
                f"blocks.{last_idx}.ln_3.",
                f"blocks.{last_idx}.mlp2.",
                f"blocks.{last_idx}.head_cp.",
                f"blocks.{last_idx}.head_wss.",
            )

        backbone, last_mlp, drag_head = [], [], []
        for name, param in self.model.named_parameters():
            if name.startswith("drag_head."):
                drag_head.append((name, param))
            elif name.startswith(last_mlp_prefixes):
                last_mlp.append((name, param))
            else:
                backbone.append((name, param))
        return backbone, last_mlp, drag_head

    def configure_optimizers(self):
        cfg = self.cfg
        opt_cfg = cfg.optimizer

        base_lr = opt_cfg.lr
        freeze_field_model = opt_cfg.get("freeze_field_model", False)
        freeze_backbone = opt_cfg.get("freeze_backbone", False)
        if freeze_field_model and freeze_backbone:
            raise ValueError(
                "optimizer.freeze_field_model and optimizer.freeze_backbone are "
                "mutually exclusive (freeze_field_model freezes the whole field "
                "model incl. last_mlp; freeze_backbone keeps last_mlp trainable)."
            )
        field_lr = opt_cfg.get("field_lr", None)
        field_lr = base_lr if field_lr is None else field_lr
        head_lr = opt_cfg.get("head_lr", None)
        head_lr = base_lr if head_lr is None else head_lr
        last_mlp_lr = opt_cfg.get("last_mlp_lr", None)
        last_mlp_lr = base_lr if last_mlp_lr is None else last_mlp_lr

        backbone_params, last_mlp_params, drag_params = self._split_param_groups()
        field_params = backbone_params + last_mlp_params

        if freeze_backbone:
            # Backbone-frozen phase: freeze everything except the last block's
            # decoding sub-network (+ drag_head, if present).
            for _, param in backbone_params:
                param.requires_grad_(False)
            param_groups = [
                {"params": [p for _, p in last_mlp_params], "lr": last_mlp_lr},
            ]
            if drag_params:
                param_groups.append(
                    {"params": [p for _, p in drag_params], "lr": head_lr}
                )
            tail_desc = (
                f"last {self._n_unfrozen_blocks} block(s) IN FULL"
                if self._n_unfrozen_blocks > 0
                else "last block's FFN (last_mlp) only"
            )
            rank_zero_info(
                f"  [optimizer] backbone FROZEN; training {tail_desc} "
                f"(last_mlp_lr={last_mlp_lr})"
            )
        elif freeze_field_model:
            # Drag-only phase: freeze the whole field model, train drag_head only.
            for _, param in field_params:
                param.requires_grad_(False)
            if not drag_params:
                raise RuntimeError(
                    "freeze_field_model=true requires model.predict_drag=true "
                    "(no drag_head to train)."
                )
            param_groups = [
                {"params": [p for _, p in drag_params], "lr": head_lr},
            ]
            rank_zero_info(
                f"  [optimizer] field model FROZEN; training drag_head only "
                f"(head_lr={head_lr})"
            )
        elif drag_params:
            # Both phase: tiny LR for the field model, normal LR for drag_head.
            param_groups = [
                {"params": [p for _, p in field_params], "lr": field_lr},
                {"params": [p for _, p in drag_params], "lr": head_lr},
            ]
            rank_zero_info(
                f"  [optimizer] field_model_lr={field_lr}, drag_head_lr={head_lr}"
            )
        else:
            # Field-only phase: no drag_head, nothing frozen. backbone gets field_lr
            # (meant to be tiny for a "soft" full unfreeze); last_mlp/last_block gets
            # its own (typically larger) last_mlp_lr -- discriminative-LR full finetune.
            param_groups = [
                {"params": [p for _, p in backbone_params], "lr": field_lr},
                {"params": [p for _, p in last_mlp_params], "lr": last_mlp_lr},
            ]
            rank_zero_info(
                f"  [optimizer] full unfreeze; backbone_lr={field_lr}, last_mlp_lr={last_mlp_lr}"
            )

        optimizer = get_optimizer(
            param_groups,
            optimizer_name=opt_cfg.name,
            lr=base_lr,
            weight_decay=opt_cfg.weight_decay,
        )

        scheduler_kwargs = dict(cfg.scheduler.params)

        if cfg.scheduler.name == "onecycle":
            if self._steps_per_epoch is None:
                raise RuntimeError(
                    "Set module._steps_per_epoch before fitting when using OneCycleLR."
                )
            scheduler_kwargs["steps_per_epoch"] = self._steps_per_epoch
            # OneCycleLR needs a per-group max_lr when there are multiple groups.
            if len(param_groups) > 1:
                scheduler_kwargs["max_lr"] = [g["lr"] for g in param_groups]

        elif cfg.scheduler.name == "cosine":
            scheduler_kwargs["T_max"] = cfg.training.epochs

        scheduler = get_scheduler(
            optimizer=optimizer,
            scheduler_name=cfg.scheduler.name,
            **scheduler_kwargs,
        )

        # OneCycleLR steps every batch; all others step every epoch
        interval = "step" if cfg.scheduler.name == "onecycle" else "epoch"

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": interval,
                "frequency": 1,
            },
        }
