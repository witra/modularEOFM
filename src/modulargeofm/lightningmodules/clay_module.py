import lightning as L
import torch
import wandb
from modulargeofm.backbones.models.clay_models import ClayMLPSegmentor
from modulargeofm.utils.losses import CombinedSegLoss
from modulargeofm.utils.metrics import SegmentationMetrics
from modulargeofm.utils.viz import create_validation_figure
from typing import Optional
import matplotlib.pyplot as plt


class ClayMLPSegmentorModule(L.LightningModule):
    def __init__(self,
                 encoder_config,
                 decoder_config,
                 num_classes,
                 other_config=None,
                 yhat_post_fn=None,
                 use_uncertainty_weighting=True,
                 log_val_images: Optional[dict] = None, # assume the same idxs for all epochs for now, can be extended to epoch-specific idxs if needed
                 ):
        super().__init__()
        self.num_classes = num_classes
        self.model = ClayMLPSegmentor(
            encoder_config,
            decoder_config,
            num_classes,
            other_config=other_config)
        self.loss_fn = CombinedSegLoss(num_classes=num_classes,
                                       use_uncertainty_weighting=use_uncertainty_weighting,
                                       bce_ce_loss_weight=other_config['bce_ce_loss_weight'],
                                    #    ce_weight=0.2,
                                       tversky_alpha=0.2,
                                        tversky_beta=0.8,
                                    #    boundary_weight=0.5,
                                       )
        self.val_metrics_fn = SegmentationMetrics(num_classes=num_classes, tversky_alpha=0.7, tversky_beta=0.3)
        self.test_metrics_fn = SegmentationMetrics(num_classes=num_classes, tversky_alpha=0.7, tversky_beta=0.3)
        self.yhat_post_fn = yhat_post_fn
        self.use_uw = use_uncertainty_weighting
        self.log_val_images = log_val_images
        if self.log_val_images:
            self.val_viz_idxs = log_val_images.get("val_viz_idxs", [])
            self.batch_size = log_val_images.get("batch_size", None)
            self.channel_idxs = log_val_images.get("channel_idxs", [0,]) # default to the first channel if not specified
            
            # collect the first batch of the validation epoch for visualization
            self.batch_idxs = []
            self.idxs = []
            for idx in self.val_viz_idxs:
                batch_idx = idx // self.batch_size
                idx = idx % self.batch_size
                self.batch_idxs.append(batch_idx)
                self.idxs.append(idx)


    def forward(self, data_dict):
        return self.model(data_dict)

    def training_step(self, batch):
        return self.shared_step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        self.val_batchidx = batch_idx
        return self.shared_step(batch, 'val')

    def test_step(self, batch):
        return self.shared_step(batch, 'test')

    def on_fit_start(self):
        self.to(dtype=torch.float32)

    def predict_step(self, batch):
        coords = batch['y']
        batch.pop('y')
        pred_logits = self.model(batch)
        # pred_logits = pred_logits.detach().cpu()
        if self.num_classes <= 2:
            prob = torch.sigmoid(pred_logits)
            pred = torch.where(prob>0.5, 1, 0)
        else:
            prob = torch.softmax(pred_logits, dim=1)
            pred = torch.argmax(prob, dim=1)

        return {'coords': coords, 'pred': pred, 'prob': prob}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
        self.parameters(),
        lr=1e-4,
        weight_decay=1e-4
        )
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     optimizer,
        #     T_0=100,
        #     T_mult=1,
        #     eta_min=1e-4 * 100,
        #     last_epoch=-1,
        # )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=1,
                    eta_min=1e-9
                    )
    
        return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step"
                    }
                }

    def shared_step(self, batch, mode):
        y_hat = batch["y"] # torch.stack(batch["y"], dim=0).to(self.device)
        batch['waves'] = batch['waves'][0] if batch['waves'].ndim > 1 else batch['waves']
        batch['gsd'] = batch['gsd'][0] if batch['gsd'].numel() > 1 else batch['gsd']
        # batch.pop('y')
        if self.yhat_post_fn: # adjust y_hat size according to task type e.g., binary segmentation
            y_hat = self.yhat_post_fn(y_hat)
        mask_x = torch.isfinite(batch['pixels']).all(dim=1).unsqueeze(1) # (B, 1, H, W)
        mask_yhat = torch.isfinite(y_hat) # (B, 1, H, W), not one-hot code yet
        mask = mask_x & mask_yhat
        pred_logits = self.model(batch)
        loss = self.loss_fn(pred_logits, y_hat, mask=mask, eps=1e-6)
        total_loss, ce_loss, tversky_loss, boundary_loss = loss["loss"], loss["ce"], loss["tversky"], 0 # loss["boundary"]  loss["tversky"]
            
        # Log and check for NaNs
        if torch.isnan(total_loss):
            raise ValueError(f"NaN loss detected!, {total_loss}")
        # update metrics and show the selected validation images, gt_masks, and pred_masks in the first few epochs for debugging
        if mode == 'val':
            self.val_metrics_fn.update(pred_logits, y_hat, mask=mask)
            if self.val_batchidx in self.batch_idxs: #self.log_val_images: #
                sel_idxs = [i for i, x, in enumerate(self.batch_idxs) if x == self.val_batchidx]
                sel_idxs = [self.idxs[i] for i in sel_idxs]
                images = batch['pixels'][sel_idxs, :, :, :][:, self.channel_idxs, :, : ].permute(0, 2, 3, 1)
                y_hats =  batch['y'][sel_idxs, :, :]
                if self.num_classes <= 2:
                    prob = torch.sigmoid(pred_logits) # [B, 1, H, W]
                    prob = prob[:, 0, :, :] # [B, H, W]
                    pred = torch.where(prob>0.5, 1, 0)
                    pred = pred.squeeze(1) # [B, H, W]
                else:
                    prob = torch.softmax(pred_logits, dim=1) # [B, C, H, W]
                    pred = torch.argmax(prob, dim=1) # [B, H, W]
                    prob = torch.max(prob, dim=1).values # [B, H, W]
                #     print('prob shape after softmax:', prob.shape)
                # print('shapes before visualization:')
                # print(images.shape, y_hats.shape, pred.shape, prob.shape)
                val_idx = [self.val_batchidx * self.batch_size + i for i in sel_idxs ]
                fig = create_validation_figure(images, y_hats, pred, num_classes=self.num_classes, probs=prob, names=val_idx)
                fig_wandb = wandb.Image(fig)
                self.logger.experiment.log({
                    f"val_predictions_epoch{self.current_epoch}": fig_wandb,
                    "epoch": self.current_epoch
                })
                plt.close(fig)
        if mode == 'test':
            self.test_metrics_fn.update(pred_logits, y_hat, mask=mask)

        self.log(name=f"{mode}_losstotal",
                batch_size=len(batch['pixels']),
                value=total_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=True)
        self.log(name=f"{mode}_lossce",
                batch_size=len(batch['pixels']),
                value=ce_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=True)
        self.log(name=f"{mode}_losstversky",
                batch_size=len(batch['pixels']),
                value=tversky_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=True)
        # self.log(name=f"{mode}_lossboundary",
        #         batch_size=len(batch['pixels']),
        #         value=boundary_loss,
        #         on_step=True,
        #         on_epoch=True,
        #         prog_bar=True,
        #         logger=True,
        #         sync_dist=True)
        return total_loss
    
    def on_validation_epoch_end(self):
        metrics = self.val_metrics_fn.compute()
        self.log("val_metric_tversky", metrics["tversky_index"], prog_bar=True)
        self.log("val_metric_dice", metrics["dice_coefficient"], prog_bar=True)
        self.log("val_metric_biou", metrics["boundary_iou"], prog_bar=True)
        self.val_metrics_fn.reset()
        
    def on_test_epoch_end(self):
        metrics = self.val_metrics_fn.compute()
        self.log("test_metric_tversky", metrics["tversky_index"])
        self.log("test_metric_dice", metrics["dice_coefficient"])
        self.log("test_metric_biou", metrics["boundary_iou"])
        self.val_metrics_fn.reset()